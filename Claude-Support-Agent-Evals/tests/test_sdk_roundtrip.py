"""Runs the real Anthropic SDK against a mock HTTP transport: checks the request body we send and that the
structured reply is parsed, without network access or an API key."""

import json

import anthropic
import httpx2

from supportevals.agent import AgentReply, SupportAgent


def test_real_sdk_request_and_parse(kb):
    seen = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        reply = {"action": "answer", "reply": "An outgoing international wire costs $40.", "cited_doc_ids": ["FEES-01"]}
        return httpx2.Response(200, json={
            "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": json.dumps(reply)}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 30, "output_tokens": 50, "cache_read_input_tokens": 1800, "cache_creation_input_tokens": 0},
        })

    client = anthropic.Anthropic(api_key="test-key", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)), max_retries=0)
    result = SupportAgent(client, kb).respond("What does an international wire cost?")

    body = seen["body"]
    assert seen["url"].split("?")[0].endswith("/v1/messages")
    assert "server-side-fallback-2026-07-01" in seen["headers"]["anthropic-beta"]
    assert body["model"] == "claude-opus-5-5" and body["fallbacks"] == "default"
    assert body["output_config"]["effort"] == "medium"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["system"][1]["cache_control"] == {"type": "ephemeral"}
    assert "temperature" not in body

    assert result.status == "ok" and isinstance(result.parsed, AgentReply)
    assert result.parsed.cited_doc_ids == ["FEES-01"]
    assert result.served_model == "claude-opus-5-5" and not result.fallback_served
    assert result.usage["cache_read_input_tokens"] == 1800
