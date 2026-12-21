"""USD per million tokens. Check https://platform.claude.com/docs/en/about-claude/pricing before relying on these."""

PRICES_AS_OF = "2026-11"

PRICES = {
    # model: (input, output, cache write 5m, cache read)
    "claude-opus-5-5": (4.00, 20.00, 5.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
}


def cost_usd(model: str, usage: dict[str, int]) -> float | None:
    price = PRICES.get(model)
    if price is None or not usage:
        return None
    inp, out, write, read = price
    return (
        usage.get("input_tokens", 0) * inp
        + usage.get("output_tokens", 0) * out
        + usage.get("cache_creation_input_tokens", 0) * write
        + usage.get("cache_read_input_tokens", 0) * read
    ) / 1_000_000
