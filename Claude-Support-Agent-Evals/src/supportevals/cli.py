"""Command line: supportevals {selftest, run, report, compare, calibrate-judge}."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .cases import load_cases
from .kb import KnowledgeBase
from .report import load_rows, summarize


def _client():
    import anthropic

    # Credentials come from the environment: ANTHROPIC_API_KEY, or an `ant auth login` profile.
    return anthropic.Anthropic(max_retries=4, timeout=120.0)


def cmd_selftest(args) -> int:
    from .selftest import run_selftest

    kb = KnowledgeBase.load(args.kb)
    healthy, text = run_selftest(load_cases(args.cases), kb.ids)
    print(text)
    return 0 if healthy else 1


def cmd_run(args) -> int:
    from .agent import SupportAgent
    from .judge import GroundednessJudge
    from .runner import run

    kb = KnowledgeBase.load(args.kb)
    cases = load_cases(args.cases)
    if args.case:
        cases = [c for c in cases if c.id in set(args.case)]
    if args.limit:
        cases = cases[: args.limit]
    client = _client()
    agent = SupportAgent(client, kb, model=args.model, effort=args.effort, use_fallbacks=not args.no_fallbacks)
    judge = None if args.no_judge else GroundednessJudge(client, kb, model=args.judge_model, use_fallbacks=not args.no_fallbacks)
    out = Path(args.out or f"results/{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{args.model}-{args.effort}")
    run(cases, agent, judge, kb.ids, out, reps=args.reps, concurrency=args.concurrency)
    summary = summarize(out)
    (out / "summary.md").write_text(summary)
    print("\n" + summary)
    print(f"Saved to {out}/")
    return 0


def cmd_report(args) -> int:
    summary = summarize(args.run_dir)
    Path(args.run_dir, "summary.md").write_text(summary)
    print(summary)
    return 0


def cmd_compare(args) -> int:
    """Paired comparison: the same cases under two configurations."""

    def per_case(run_dir):
        scores = {}
        for r in load_rows(Path(run_dir) / "results.jsonl"):
            scores.setdefault(r["case_id"], []).append(1.0 if r["pass"] else 0.0)
        return {k: sum(v) / len(v) for k, v in scores.items()}

    a, b = per_case(args.run_a), per_case(args.run_b)
    shared = sorted(set(a) & set(b))
    if not shared:
        print("No cases in common.")
        return 1
    diffs = [b[c] - a[c] for c in shared]
    mean = sum(diffs) / len(diffs)
    var = sum((d - mean) ** 2 for d in diffs) / max(1, len(diffs) - 1)
    half = 1.96 * (var / len(diffs)) ** 0.5
    print(f"{len(shared)} shared cases. Pass rate A {sum(a[c] for c in shared) / len(shared):.0%}, B {sum(b[c] for c in shared) / len(shared):.0%}.")
    print(f"B minus A: {mean:+.1%} (95% CI {mean - half:+.1%} to {mean + half:+.1%}).")
    for c in shared:
        if a[c] != b[c]:
            print(f"  {c}: {a[c]:.0%} -> {b[c]:.0%}")
    return 0


def cmd_calibrate(args) -> int:
    from .judge import GroundednessJudge

    kb = KnowledgeBase.load(args.kb)
    judge = GroundednessJudge(_client(), kb, model=args.judge_model)
    items = [json.loads(line) for line in Path(args.items).read_text().splitlines() if line.strip()]
    agree = 0
    for item in items:
        call = judge.judge(item["reply"])
        got = None if call.status != "ok" else bool(call.parsed.grounded and not call.parsed.unsupported_claims)
        match = got == item["human_grounded"]
        agree += match
        print(f"{item['id']}: human {item['human_grounded']}, judge {got}{'' if match else '  <- disagree'}")
    print(f"Agreement with human labels: {agree}/{len(items)} = {agree / len(items):.0%}")
    return 0 if agree / len(items) >= 0.9 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="supportevals", description=__doc__)
    parser.add_argument("--kb", default="knowledge_base", help="knowledge base directory")
    parser.add_argument("--cases", default="cases/cases.jsonl", help="cases file")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("selftest", help="check the graders offline (no API calls)").set_defaults(func=cmd_selftest)

    p = sub.add_parser("run", help="run the eval against Claude")
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--judge-model", default="claude-sonnet-5-5")
    p.add_argument("--no-judge", action="store_true", help="skip the groundedness judge")
    p.add_argument("--no-fallbacks", action="store_true", help="do not request server-side refusal fallbacks")
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--limit", type=int, help="run only the first N cases (smoke test)")
    p.add_argument("--case", action="append", help="run only this case id (repeatable)")
    p.add_argument("--out", help="output directory (re-use one to resume)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("report", help="summarize a run directory")
    p.add_argument("run_dir")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("compare", help="paired comparison of two run directories")
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("calibrate-judge", help="measure the judge's agreement with human labels")
    p.add_argument("--judge-model", default="claude-sonnet-5-5")
    p.add_argument("--items", default="cases/judge_calibration.jsonl")
    p.set_defaults(func=cmd_calibrate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
