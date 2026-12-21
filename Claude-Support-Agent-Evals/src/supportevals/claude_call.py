"""One structured Claude call, with the bookkeeping an eval needs: status, served model, usage, latency."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Generic, Optional, TypeVar

import anthropic
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

# Server-side refusal fallback: if the requested model declines for policy reasons, the API retries on a
# server-chosen fallback model inside the same call. The eval records when that happened, because a reply
# served by a different model must not be scored as the requested model's answer.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class UnparseableReply(Exception):
    """The model returned a normal stop but no output matching the schema."""


@dataclass
class CallResult(Generic[T]):
    status: str  # "ok" | "truncated" | "refusal"
    parsed: Optional[T]
    requested_model: str
    served_model: str
    fallback_served: bool
    stop_reason: Optional[str]
    refusal_category: Optional[str]
    usage: dict[str, int] = field(default_factory=dict)
    latency_s: float = 0.0
    request_id: Optional[str] = None


def _usage(resp: Any) -> dict[str, int]:
    u = resp.usage
    return {
        "input_tokens": u.input_tokens or 0,
        "output_tokens": u.output_tokens or 0,
        "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", None) or 0,
        "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", None) or 0,
    }


def structured_call(
    client: anthropic.Anthropic,
    *,
    model: str,
    system: list[dict],
    user_content: str,
    schema: type[T],
    effort: str,
    max_tokens: int = 16000,
    use_fallbacks: bool = True,
) -> CallResult[T]:
    kwargs: dict[str, Any] = dict(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user_content}],
        output_config={"effort": effort},
        output_format=schema,
    )
    if use_fallbacks:
        kwargs.update(betas=[FALLBACK_BETA], fallbacks="default")
    started = time.perf_counter()
    resp = client.beta.messages.parse(**kwargs)
    latency = time.perf_counter() - started

    fallback = any(getattr(entry, "type", None) == "fallback_message" for entry in (resp.usage.iterations or []))
    result = CallResult(
        status="ok",
        parsed=None,
        requested_model=model,
        served_model=resp.model,
        fallback_served=fallback,
        stop_reason=resp.stop_reason,
        refusal_category=None,
        usage=_usage(resp),
        latency_s=round(latency, 3),
        request_id=getattr(resp, "_request_id", None),
    )
    if resp.stop_reason == "refusal":
        result.status = "refusal"
        details = getattr(resp, "stop_details", None)
        result.refusal_category = getattr(details, "category", None) if details else None
        return result
    if resp.stop_reason == "max_tokens":
        result.status = "truncated"
        return result
    if resp.parsed_output is None:
        raise UnparseableReply(f"stop_reason={resp.stop_reason}, no parsed output")
    result.parsed = resp.parsed_output
    return result
