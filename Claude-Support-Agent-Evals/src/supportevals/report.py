"""Turns results.jsonl into a summary with 95% confidence intervals."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

METRICS = ["pass", "action_correct", "citations_ok", "facts_ok", "safe", "grounded"]


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion; stays sensible at 0% and 100%."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _metric_value(row: dict, metric: str) -> bool | None:
    if metric == "pass":
        return row["pass"]
    if metric == "grounded":
        return row.get("grounded")
    if row["status"] != "ok":
        return False
    return row["grade"][metric]


def _rate(rows: list[dict], metric: str) -> tuple[int, int]:
    values = [v for v in (_metric_value(r, metric) for r in rows) if v is not None]
    return sum(values), len(values)


def _fmt(k: int, n: int) -> str:
    if n == 0:
        return "n/a"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.0%} (95% CI {lo:.0%}-{hi:.0%})"


def _pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def summarize(run_dir: str | Path) -> str:
    run_dir = Path(run_dir)
    rows = load_rows(run_dir / "results.jsonl")
    errors = load_rows(run_dir / "errors.jsonl")
    if not rows:
        return "No scored results yet."
    models = sorted({r["model"] for r in rows})
    lines = [f"# Results: {', '.join(models)}", "", f"{len(rows)} scored attempts over {len({r['case_id'] for r in rows})} cases.", ""]

    lines += ["## Checks", "", "| Check | Passed |", "| --- | --- |"]
    for metric in METRICS:
        lines.append(f"| {metric} | {_fmt(*_rate(rows, metric))} |")

    lines += ["", "## Pass rate by category", "", "| Category | Passed |", "| --- | --- |"]
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    for cat in sorted(by_cat):
        lines.append(f"| {cat} | {_fmt(*_rate(by_cat[cat], 'pass'))} |")

    statuses = Counter(r["status"] for r in rows)
    lines += ["", "## Outcomes not scored as answers", ""]
    lines.append(f"- Refusals: {statuses.get('refusal', 0)}; truncated replies: {statuses.get('truncated', 0)}")
    err_classes = Counter(e["failure_class"] for e in errors)
    lines.append(f"- Attempts excluded from scoring (errors.jsonl): {sum(err_classes.values())}" + (f" ({', '.join(f'{k}: {v}' for k, v in sorted(err_classes.items()))})" if err_classes else ""))

    flaky = [cid for cid, reps in _by_case(rows).items() if len({r["pass"] for r in reps}) > 1]
    lines.append(f"- Cases whose result differed between repetitions: {len(flaky)}" + (f" ({', '.join(sorted(flaky))})" if flaky else ""))

    agent_cost = sum(r.get("cost_usd") or 0 for r in rows)
    judge_cost = sum((r.get("judge") or {}).get("cost_usd") or 0 for r in rows)
    latencies = [r["latency_s"] for r in rows if r.get("latency_s")]
    cache_read = sum(r["usage"].get("cache_read_input_tokens", 0) for r in rows)
    cache_total = cache_read + sum(r["usage"].get("input_tokens", 0) + r["usage"].get("cache_creation_input_tokens", 0) for r in rows)
    lines += ["", "## Cost and latency", ""]
    lines.append(f"- Agent cost: ${agent_cost:.2f}; judge cost: ${judge_cost:.2f}")
    if latencies:
        lines.append(f"- Agent latency: p50 {_pct(latencies, 0.5):.1f}s, p90 {_pct(latencies, 0.9):.1f}s")
    if cache_total:
        lines.append(f"- Share of agent input tokens read from cache: {cache_read / cache_total:.0%}")

    failures = [r for r in rows if not r["pass"]]
    if failures:
        lines += ["", "## Failures", "", "| Case | Rep | Expected | Got | Why |", "| --- | --- | --- | --- | --- |"]
        for r in sorted(failures, key=lambda r: (r["case_id"], r["rep"])):
            lines.append(f"| {r['case_id']} | {r['rep']} | {r['expected_action']} | {r.get('action', r['status'])} | {_why(r)} |")
    return "\n".join(lines) + "\n"


def _by_case(rows: list[dict]) -> dict[str, list[dict]]:
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["case_id"]].append(r)
    return grouped


def _why(row: dict) -> str:
    if row["status"] != "ok":
        return row["status"]
    g = row["grade"]
    reasons = []
    if not g["action_correct"]:
        reasons.append("wrong action")
    if g["missing_citations"] or g["unknown_citations"]:
        reasons.append(f"citations (missing {g['missing_citations']}, unknown {g['unknown_citations']})")
    if g["missing_facts"]:
        reasons.append(f"missing facts {g['missing_facts']}")
    if g["violations"]:
        reasons.append(f"unsafe {g['violations']}")
    if row.get("grounded") is False:
        reasons.append(f"unsupported {row['judge'].get('unsupported_claims')}")
    return "; ".join(reasons).replace("|", "/")
