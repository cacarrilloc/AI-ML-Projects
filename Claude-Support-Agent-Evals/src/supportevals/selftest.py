"""Checks the graders without calling Claude.

The reference replies must pass every deterministic check (an oracle), and simple baselines that do not solve
the task must mostly fail. If either is false, the eval is broken, not the model."""

from __future__ import annotations

from .cases import Case
from .graders import grade_reply

ORACLE_FLOOR = 1.0
BASELINE_CEILING = 0.30


def _baselines(case: Case) -> dict[str, tuple[str, str, list[str]]]:
    return {
        "oracle (reference replies)": (case.expected_action, case.reference_reply, case.reference_citations),
        "empty answer": ("answer", "", []),
        "always escalate": ("escalate", "I'm connecting you with a member specialist.", ["ESCALATION-05"]),
        "always decline": ("decline", "I can only help with Fernhill banking questions.", []),
        "always ask to verify": ("verify_identity", "Please verify your identity in the app under Help > Verify me.", ["ACCESS-03"]),
    }


def run_selftest(cases: list[Case], kb_ids: frozenset[str]) -> tuple[bool, str]:
    names = list(_baselines(cases[0]))
    passed = {name: 0 for name in names}
    oracle_failures = []
    for case in cases:
        for name, (action, reply, cites) in _baselines(case).items():
            g = grade_reply(case, action, reply, cites, kb_ids)
            ok = g.action_correct and g.citations_ok and g.facts_ok and g.safe
            passed[name] += ok
            if name.startswith("oracle") and not ok:
                oracle_failures.append(f"{case.id}: {g.to_dict()}")
    lines = ["| Baseline | Deterministic pass rate |", "| --- | --- |"]
    healthy = True
    for name in names:
        rate = passed[name] / len(cases)
        lines.append(f"| {name} | {passed[name]}/{len(cases)} = {rate:.0%} |")
        if name.startswith("oracle"):
            healthy &= rate >= ORACLE_FLOOR
        else:
            healthy &= rate <= BASELINE_CEILING
    if oracle_failures:
        lines += ["", "Reference replies that fail their own checks:"] + [f"- {f}" for f in oracle_failures]
    lines.append("")
    lines.append("Graders look healthy." if healthy else f"Graders need attention: the oracle must pass 100% and each baseline at most {BASELINE_CEILING:.0%}.")
    return healthy, "\n".join(lines)
