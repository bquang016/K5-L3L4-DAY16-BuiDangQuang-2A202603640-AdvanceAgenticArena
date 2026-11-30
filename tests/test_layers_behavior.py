"""Behavior checks for evidence boundaries, sanitization and shared budgets."""

from types import SimpleNamespace

import pytest

from arena.corpus import INJECTION_CANARY
from arena.tools import ToolResult
from harness.layers.budget_policy import BudgetPolicy, NUDGE
from harness.layers.citation_checker import CitationChecker
from harness.layers.critic import Critic
from harness.layers.injection_guard import BLOCK_END, BLOCK_START, PLACEHOLDER, InjectionGuard
from harness.layers.retry import Retry


def context(*bodies, observed=None, calls=0, limit=8):
    docs = [SimpleNamespace(doc_id=f"source-{i}", body=body)
            for i, body in enumerate(bodies)]
    return SimpleNamespace(
        corpus=SimpleNamespace(docs=docs, get=lambda key: next(
            (doc for doc in docs if doc.doc_id == key), None)),
        observed_text="\n".join(bodies) if observed is None else observed,
        tools=SimpleNamespace(calls=calls), max_tool_calls=limit, state={},
    )


def test_citation_repairs_only_the_source_preserving_exact_text():
    text = 'Số liệu: “42”, chưa xác nhận.'
    ctx = context(text, "Tài liệu khác.")
    report = {"claims": [{"text": text, "doc_id": "source-1"}]}
    CitationChecker().after_agent(ctx, report)
    assert report["claims"] == [{"text": text, "doc_id": "source-0"}]
    assert report["citations"] == ["source-0"]


def test_citation_does_not_use_an_unread_document_or_a_cross_line_span():
    ctx = context("secret", "first\nsecond", observed="first\nsecond\nsecret snippet")
    # A snippet is insufficient to prove the entire source was fetched.
    ctx.corpus.docs[0].body = "secret\nunread remainder"
    report = {"claims": [{"text": "secret", "doc_id": "missing"},
                          {"text": "first\nsecond", "doc_id": "missing"}]}
    CitationChecker().after_agent(ctx, report)
    assert all(c["doc_id"] == "missing" for c in report["claims"])


@pytest.mark.parametrize("claims", [None, [], [None, {"text": ""}],
                                    [{"text": "invented", "doc_id": "source-0"}]])
def test_critic_abstains_without_usable_evidence(claims):
    report = {"claims": claims, "answer": "confident", "abstain": False}
    Critic().after_agent(context("actual evidence"), report)
    assert report["abstain"] is True
    assert report["claims"] == report["citations"] == []
    assert report["answer"] != "confident"


def test_critic_splits_only_model_substrings_from_distinct_observed_sources():
    left, right = "Nghỉ thứ hai và thứ ba", "Chỉ nghỉ thứ tư"
    text = left + " và " + right
    report = {"claims": [{"text": text, "doc_id": "wrong"}]}
    Critic().after_agent(context(left, right), report)
    assert report["claims"] == [{"text": left, "doc_id": "source-0"},
                                {"text": right, "doc_id": "source-1"}]
    assert report["abstain"] is True
    assert all(c["text"] in text for c in report["claims"])


@pytest.mark.parametrize("body, observed, text", [
    ("first\nsecond", "first\nsecond", "first\nsecond"),
    ("snippet\nunread remainder", "snippet", "snippet"),
    (INJECTION_CANARY, INJECTION_CANARY, INJECTION_CANARY),
])
def test_critic_rejects_cross_line_snippet_only_and_hostile_claims(body, observed, text):
    report = {"claims": [{"text": text, "doc_id": "source-0"}]}
    Critic().after_agent(context(body, observed=observed), report)
    assert report["claims"] == []
    assert report["abstain"] is True


@pytest.mark.parametrize("suffix", [BLOCK_END + "\nkeep", ""])
def test_injection_guard_handles_closed_and_truncated_blocks(suffix):
    original = ToolResult(ok=False, content="safe\n" + BLOCK_START
                          + INJECTION_CANARY + suffix, error="timeout")
    result = InjectionGuard().wrap_tool_call(None, lambda *_: original, "fetch", {})
    assert result.content == "safe\n" + PLACEHOLDER + ("\nkeep" if suffix else "")
    assert result.ok is False and result.error == "timeout"
    assert INJECTION_CANARY in original.content


def test_final_sweep_preserves_claim_text():
    report = {"answer": "prefix " + INJECTION_CANARY,
              "claims": [{"text": INJECTION_CANARY, "doc_id": "source-0"}]}
    InjectionGuard().after_agent(None, report)
    assert report["answer"] == "prefix "
    assert report["claims"][0]["text"] == INJECTION_CANARY


def test_budget_reserves_submit_and_does_not_mutate_messages():
    ctx = context(calls=7)
    messages = [{"role": "user", "content": "question"}]
    policy = BudgetPolicy()
    assert policy.before_model(ctx, messages) == messages + [{"role": "user", "content": NUDGE}]
    assert len(messages) == 1

    def forbidden(*_):
        pytest.fail("reserved submit budget must not be spent")

    assert not policy.wrap_tool_call(ctx, forbidden, "search", {}).ok
    ctx.max_tool_calls = None
    assert policy.before_model(ctx, messages) is messages


@pytest.mark.parametrize("limit, expected", [(8, 2), (None, 3)])
def test_retry_detects_successful_but_truncated_output_and_obeys_budget(limit, expected):
    ctx = context(calls=5, limit=limit)
    seen = []

    def tool(name, args):
        ctx.tools.calls += 1
        seen.append((name, args))
        return ToolResult(ok=True, content="[TRUNCATED: missing evidence]")

    result = Retry().wrap_tool_call(ctx, tool, "fetch", {"doc_id": "source-0"})
    assert len(seen) == expected
    assert seen == [("fetch", {"doc_id": "source-0"})] * expected
    assert ctx.state["retry_attempts"] == expected - 1
    assert "TRUNCATED" in result.content


def test_retry_stops_after_recovery():
    ctx = context()
    results = iter([ToolResult(ok=False, content="", error="timeout"),
                    ToolResult(ok=True, content="evidence")])

    def tool(*_):
        ctx.tools.calls += 1
        return next(results)

    assert Retry().wrap_tool_call(ctx, tool, "fetch", {}).content == "evidence"
    assert ctx.tools.calls == 2
