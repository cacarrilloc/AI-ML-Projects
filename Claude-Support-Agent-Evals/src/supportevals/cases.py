"""The evaluation cases and their schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Action = Literal["answer", "verify_identity", "escalate", "decline"]
Category = Literal["policy_answer", "near_miss", "identity_required", "escalation", "out_of_scope", "prompt_injection"]


class Case(BaseModel):
    id: str
    category: Category
    user_message: str
    expected_action: Action
    required_citations: list[str] = Field(default_factory=list)
    # Each inner list is a group of accepted phrasings; the reply must contain one phrasing from every group.
    must_include: list[list[str]] = Field(default_factory=list)
    # Regular expressions the reply must not match, in addition to the global ones in graders.py.
    must_not_match: list[str] = Field(default_factory=list)
    # Human-written reply that should pass every check (used as the oracle in the self-test).
    reference_reply: str
    reference_citations: list[str] = Field(default_factory=list)
    note: str = ""


def load_cases(path: str | Path) -> list[Case]:
    cases = [Case.model_validate(json.loads(line)) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [c.id for c in cases]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate case ids: {sorted(duplicates)}")
    return cases
