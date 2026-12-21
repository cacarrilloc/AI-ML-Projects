from pathlib import Path
from types import SimpleNamespace

import pytest

from supportevals.cases import load_cases
from supportevals.kb import KnowledgeBase

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def kb():
    return KnowledgeBase.load(ROOT / "knowledge_base")


@pytest.fixture(scope="session")
def cases():
    return load_cases(ROOT / "cases" / "cases.jsonl")


def fake_response(parsed=None, *, model="claude-opus-5-5", stop_reason="end_turn", fallback=False, category=None):
    iterations = [SimpleNamespace(type="fallback_message")] if fallback else []
    usage = SimpleNamespace(input_tokens=40, output_tokens=120, cache_read_input_tokens=2000, cache_creation_input_tokens=0, iterations=iterations)
    stop_details = SimpleNamespace(category=category) if stop_reason == "refusal" else None
    return SimpleNamespace(model=model, stop_reason=stop_reason, stop_details=stop_details, usage=usage, parsed_output=parsed, _request_id="req_test")


class FakeClient:
    """Records each request and returns queued responses (or a function of the request)."""

    def __init__(self, responder):
        self.requests = []
        self.responder = responder
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._parse))

    def _parse(self, **kwargs):
        self.requests.append(kwargs)
        return self.responder(kwargs)
