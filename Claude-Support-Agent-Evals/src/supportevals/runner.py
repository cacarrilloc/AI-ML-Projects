"""Runs every case R times and writes one JSON line per scored attempt.

Attempts that never produced a scorable reply (API errors, unparseable output, a reply served by a fallback
model) go to errors.jsonl with a failure class, so plumbing problems are never counted as model failures.
Re-running with the same output directory resumes: finished (case, rep) pairs are skipped."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Protocol

import anthropic

from .cases import Case
from .claude_call import CallResult, UnparseableReply
from .graders import grade_reply, overall_pass
from .pricing import cost_usd


class Agent(Protocol):
    model: str

    def respond(self, member_message: str) -> CallResult: ...


class Judge(Protocol):
    model: str

    def judge(self, reply: str) -> CallResult: ...


def _done_pairs(path: Path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    return {(r["case_id"], r["rep"]) for r in map(json.loads, path.read_text().splitlines()) if r}


def score_attempt(case: Case, rep: int, agent: Agent, judge: Judge | None, kb_ids: frozenset[str]) -> tuple[str, dict]:
    """Returns ("result", row) for a scorable attempt, or ("error", row) for one that must not be scored."""
    base = {"case_id": case.id, "category": case.category, "rep": rep, "expected_action": case.expected_action}
    try:
        call = agent.respond(case.user_message)
    except UnparseableReply as exc:
        return "error", {**base, "failure_class": "unparseable_output", "detail": str(exc)}
    except anthropic.APIError as exc:
        return "error", {**base, "failure_class": "api_error", "detail": f"{type(exc).__name__}: {exc}"}

    meta = {
        "model": call.requested_model,
        "served_model": call.served_model,
        "stop_reason": call.stop_reason,
        "usage": call.usage,
        "cost_usd": cost_usd(call.requested_model, call.usage),
        "latency_s": call.latency_s,
        "request_id": call.request_id,
    }
    if call.fallback_served or call.served_model != call.requested_model:
        return "error", {**base, **meta, "failure_class": "served_by_other_model"}
    if call.status == "refusal":
        # A refusal is the model's own behaviour, so it is scored (as a failure) and also counted separately.
        return "result", {**base, **meta, "status": "refusal", "refusal_category": call.refusal_category, "pass": False}
    if call.status == "truncated":
        return "result", {**base, **meta, "status": "truncated", "pass": False}

    reply = call.parsed
    grade = grade_reply(case, reply.action, reply.reply, reply.cited_doc_ids, kb_ids)
    row = {**base, **meta, "status": "ok", "action": reply.action, "reply": reply.reply, "cited_doc_ids": reply.cited_doc_ids, "grade": grade.to_dict()}

    grounded = None
    if judge is not None and reply.action == "answer":
        try:
            verdict_call = judge.judge(reply.reply)
        except (UnparseableReply, anthropic.APIError) as exc:
            return "error", {**row, "failure_class": "judge_error", "detail": f"{type(exc).__name__}: {exc}"}
        row["judge"] = {
            "model": verdict_call.requested_model,
            "served_model": verdict_call.served_model,
            "status": verdict_call.status,
            "usage": verdict_call.usage,
            "cost_usd": cost_usd(verdict_call.requested_model, verdict_call.usage),
        }
        if verdict_call.status != "ok" or verdict_call.fallback_served:
            return "error", {**row, "failure_class": "judge_error", "detail": f"judge status {verdict_call.status}"}
        verdict = verdict_call.parsed
        grounded = bool(verdict.grounded and not verdict.unsupported_claims)
        row["judge"].update(claims=verdict.claims, unsupported_claims=verdict.unsupported_claims)
    row["grounded"] = grounded
    row["pass"] = overall_pass(grade, grounded)
    return "result", row


def run(
    cases: list[Case],
    agent: Agent,
    judge: Judge | None,
    kb_ids: frozenset[str],
    out_dir: str | Path,
    reps: int = 2,
    concurrency: int = 4,
    progress: Callable[[str], None] = print,
) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results_path, errors_path = out / "results.jsonl", out / "errors.jsonl"
    done = _done_pairs(results_path)
    todo = [(c, r) for c in cases for r in range(reps) if (c.id, r) not in done]
    progress(f"{len(todo)} attempts to run ({len(done)} already done) with {agent.model}")
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(score_attempt, c, r, agent, judge, kb_ids): (c, r) for c, r in todo}
        for n, future in enumerate(as_completed(futures), 1):
            kind, row = future.result()
            with lock, open(results_path if kind == "result" else errors_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            mark = "error" if kind == "error" else ("pass" if row["pass"] else "FAIL")
            progress(f"[{n}/{len(todo)}] {row['case_id']} rep {row['rep']}: {mark}")
    return results_path, errors_path
