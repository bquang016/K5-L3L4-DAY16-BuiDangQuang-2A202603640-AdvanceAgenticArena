"""Exercise the evaluator offline, including its real-model configuration path."""

import pytest
from pathlib import Path

from arena.briefs import load_public_briefs
from arena.corpus import Corpus
from arena.model import MockModel, RealModelError
from harness import evaluate


def test_ablation_compares_the_same_runs_and_preserves_trace_provenance():
    results = evaluate.evaluate(load_public_briefs()[:1], [11, 23], ablate=True)
    assert len(results) == 7
    full = results["full"]
    assert full["mean_total"] > results["baseline"]["mean_total"]
    for payload in results.values():
        assert [(r["brief_id"], r["seed"]) for r in payload["runs"]] == [
            (r["brief_id"], r["seed"]) for r in full["runs"]]
        assert all(r["gate_passed"] and r["final_outputs"] for r in payload["runs"])
    assert all(not r["budget_exceeded"] for r in full["runs"])


def test_real_path_uses_existing_retrieval_and_verdict_instructions(monkeypatch):
    prompts = []

    class FakeEndpoint(MockModel):
        model = "simulated-endpoint-for-test"

        @classmethod
        def from_env(cls, **kwargs):
            return cls(Corpus.generate(seed=42), seed=11)

        def complete(self, messages, **kwargs):
            prompts.append(messages[0]["content"])
            return super().complete(messages, **kwargs)

    monkeypatch.setattr(evaluate, "RealModel", FakeEndpoint)
    result = evaluate.evaluate(load_public_briefs()[:1], [11], model_kind="real")["full"]
    assert result["model_name"] == FakeEndpoint.model
    assert result["runs"][0]["gate_passed"]
    assert prompts and all("PHẢI TÌM TRƯỚC" in prompt and "verdict" in prompt
                           for prompt in prompts)


def test_missing_live_credentials_fail_before_any_run(monkeypatch):
    for key in ("ARENA_API_KEY", "ARENA_BASE_URL", "ARENA_MODEL"):
        monkeypatch.delenv(key, raising=False)

    def forbidden(*args, **kwargs):
        pytest.fail("missing live credentials must not fall back to mock execution")

    monkeypatch.setattr(evaluate, "run_brief", forbidden)
    with pytest.raises(RealModelError):
        evaluate.evaluate(load_public_briefs()[:1], [11], model_kind="real")


def test_env_file_is_data_not_executable_and_does_not_change_process_env(monkeypatch):
    monkeypatch.delenv("ARENA_API_KEY", raising=False)
    monkeypatch.setattr(Path, "read_text", lambda *args, **kwargs:
                        '# local settings\nARENA_API_KEY="literal-$(expression)"\n'
                        'ARENA_MODEL=openai/gpt-4o-mini\n')
    values = evaluate.load_env_file(Path("unused"))
    assert values["ARENA_API_KEY"] == "literal-$(expression)"
    assert "ARENA_API_KEY" not in evaluate.os.environ
