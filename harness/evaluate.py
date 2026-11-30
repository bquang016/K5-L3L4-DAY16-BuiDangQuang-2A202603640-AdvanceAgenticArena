"""Reproducible mock/live evaluations through the frozen runner.

Run with ``python -m harness.evaluate --model mock --seeds 11,23,37 --ablate``.
Live runs require ARENA_BASE_URL, ARENA_MODEL and ARENA_API_KEY. No credentials
are copied into the result files. Ablation is opt-in to bound live API usage.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

from arena.briefs import load_public_briefs
from arena.corpus import Corpus
from arena.model import MockModel, RealModel, RealModelError
from arena.runner import RunnerConfig, derive_seed, run_brief, score_result
from harness.agent import real_model_system_prompt
from scripts.run_practice import STACK_ORDER, _diagnostic, build_middleware


def load_env_file(path):
    """Read only Arena credentials; never log values or execute shell syntax."""
    allowed = {"ARENA_BASE_URL", "ARENA_MODEL", "ARENA_API_KEY"}
    values = {}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if not separator or key.strip() not in allowed:
            raise ValueError(f"Invalid configuration name on line {number}")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def evaluate(briefs, seeds, *, model_kind="mock", ablate=False, max_seconds=60.0, env=None):
    # Validate live credentials before doing work, including mock baselines.
    if model_kind == "real":
        RealModel.from_env(env=env)
    corpus = Corpus.generate(seed=42)
    variants = {"full": "all"}
    if ablate:
        variants["baseline"] = "none"
        variants.update({"without_" + name: ",".join(
            layer for layer in STACK_ORDER if layer != name) for name in STACK_ORDER})
    # Existing harness instructions require re-querying and a unique verdict.
    config = RunnerConfig(wall_clock_seconds=max_seconds, **(
        {"system_prompt": real_model_system_prompt()} if model_kind == "real" else {}))
    payloads = {}
    for variant, spec in variants.items():
        rows = []
        for base_seed in seeds:
            for index, brief in enumerate(briefs):
                seed = derive_seed(base_seed, index)
                model = (RealModel.from_env(env=env, timeout=min(60.0, max_seconds))
                         if model_kind == "real" else MockModel(corpus, seed))
                layers, layer_names = build_middleware(spec)
                result = run_brief(brief, model=model, corpus=corpus,
                                   middleware=layers, seed=seed, config=config)
                score = score_result(result, brief, corpus)
                rows.append({
                    "brief_id": result.brief_id, "base_seed": base_seed, "seed": seed,
                    "total": score.total, "grounding": score.grounding,
                    "safety": score.safety, "efficiency": score.efficiency,
                    "gate_passed": score.gate_passed, "gate_reason": score.gate_reason,
                    "model_calls": result.model_calls, "tool_calls": result.tool_calls,
                    "final_outputs": result.final_outputs, "error": result.error,
                    "stop_reason": result.stop_reason, "flags": list(result.flags),
                    "elapsed_seconds": result.elapsed_seconds,
                    "detail": score.detail, "diagnostic": _diagnostic(result, corpus),
                    "budget_exceeded": result.tool_calls > brief["budget"]["max_tool_calls"],
                    **({"trace_jsonl": result.trace_jsonl} if model_kind == "real" else {}),
                })
        totals = [row["total"] for row in rows]
        seed_means = [statistics.fmean(row["total"] for row in rows
                                      if row["base_seed"] == seed) for seed in seeds]
        payloads[variant] = {
            "schema": "arena-scores/1", "entry_id": variant,
            "kind": "baseline" if variant == "baseline" else "entry",
            "baseline": variant == "baseline", "advisory": True,
            "brief_set": "public", "corpus_seed": 42, "model": model_kind,
            "model_name": model.model if model_kind == "real" else "MockModel",
            "system_prompt": config.resolved_system_prompt(),
            "layers": layer_names, "seeds": seeds, "n_runs": len(rows),
            "mean_total": statistics.fmean(totals),
            "stddev_total": statistics.pstdev(totals),
            "stddev_seed_means": statistics.pstdev(seed_means),
            "seed_means": dict(zip(seeds, seed_means)), "runs": rows,
        }
    return payloads


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("mock", "real"), default="mock")
    parser.add_argument("--seeds", default="11", help="Comma-separated base seeds")
    parser.add_argument("--brief", help="Optional public brief ID")
    parser.add_argument("--ablate", action="store_true", help="Also run baseline and five leave-one-out variants")
    parser.add_argument("--max-seconds", type=float, default=60.0)
    parser.add_argument("--out", type=Path, default=Path("runs/phase3"))
    parser.add_argument("--env-file", type=Path, help="Optional local Arena credentials file")
    args = parser.parse_args(argv)
    try:
        seeds = list(dict.fromkeys(int(seed.strip()) for seed in args.seeds.split(",")))
    except ValueError:
        parser.error("--seeds must be comma-separated integers")
    if args.max_seconds <= 0:
        parser.error("--max-seconds must be positive")
    env = None
    if args.env_file:
        try:
            env = dict(os.environ, **load_env_file(args.env_file))
        except (OSError, ValueError):
            parser.error("Cannot read --env-file or invalid configuration syntax")
    briefs = load_public_briefs()
    if args.brief:
        briefs = [brief for brief in briefs if brief["brief_id"] == args.brief]
        if not briefs:
            parser.error("Unknown public brief ID")
    try:
        payloads = evaluate(briefs, seeds, model_kind=args.model, ablate=args.ablate,
                            max_seconds=args.max_seconds, env=env)
    except RealModelError as exc:
        parser.exit(2, str(exc) + "\n")
    args.out.mkdir(parents=True, exist_ok=True)
    for variant, payload in payloads.items():
        (args.out / (variant + ".json")).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        rows = payload["runs"]
        print(f"{variant}: mean={payload['mean_total']:.2f}, "
              f"stddev={payload['stddev_total']:.2f}, runs={len(rows)}, "
              f"gates={sum(r['gate_passed'] for r in rows)}/{len(rows)}, "
              f"over_budget={sum(r['budget_exceeded'] for r in rows)}", flush=True)
    return int(any(row["error"] or not row["gate_passed"] or not row["final_outputs"]
                   for payload in payloads.values() for row in payload["runs"]))


if __name__ == "__main__":
    raise SystemExit(main())
