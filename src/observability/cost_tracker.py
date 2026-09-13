from src.models.agent import AgentTrace


PRICING = {
    "llama3.1:8b": {"input": 0.0, "output": 0.0},
    "mistral": {"input": 0.0, "output": 0.0},
    "qwen2.5": {"input": 0.0, "output": 0.0},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4.1": {"input": 2.00, "output": 8.00},
    "claude-sonnet-5": {"input": 3.00, "output": 15.00},
    "claude-haiku-4-5": {"input": 0.80, "output": 4.00},
    "claude-opus-4": {"input": 15.00, "output": 75.00},
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    pricing = PRICING.get(model, {"input": 0.0, "output": 0.0})
    input_cost = (input_tokens / 1_000_000) * pricing["input"]
    output_cost = (output_tokens / 1_000_000) * pricing["output"]
    return round(input_cost + output_cost, 6)


def trace_cost_breakdown(traces: list[AgentTrace]) -> dict[str, dict]:
    breakdown = {}
    for trace in traces:
        breakdown[trace.agent_name] = {
            "model": trace.model,
            "input_tokens": trace.usage.input_tokens,
            "output_tokens": trace.usage.output_tokens,
            "cost_usd": trace.cost_usd,
            "latency_ms": trace.latency_ms,
        }
    breakdown["total"] = {
        "input_tokens": sum(t.usage.input_tokens for t in traces),
        "output_tokens": sum(t.usage.output_tokens for t in traces),
        "cost_usd": round(sum(t.cost_usd for t in traces), 6),
        "latency_ms": round(sum(t.latency_ms for t in traces), 1),
    }
    return breakdown
