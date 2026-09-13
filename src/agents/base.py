import asyncio
import json
import time
from abc import ABC, abstractmethod
from typing import Any, TypeVar, get_args, get_origin

from pydantic import BaseModel, ValidationError

from src.llm.client import LLMClient
from src.models.agent import AgentResult, AgentTrace, LLMMessage, LLMResponse, TokenUsage

T = TypeVar("T", bound=BaseModel)

COST_PER_MILLION = {
    "llama3.1:8b": {"input": 0.0, "output": 0.0},
    "mistral": {"input": 0.0, "output": 0.0},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "claude-sonnet-5": {"input": 3.00, "output": 15.00},
    "claude-haiku-4-5": {"input": 0.80, "output": 4.00},
}


def _estimate_cost(model: str, usage: TokenUsage) -> float:
    pricing = COST_PER_MILLION.get(model, {"input": 0.0, "output": 0.0})
    input_cost = (usage.input_tokens / 1_000_000) * pricing["input"]
    output_cost = (usage.output_tokens / 1_000_000) * pricing["output"]
    return round(input_cost + output_cost, 6)


class BaseAgent(ABC):
    def __init__(
        self,
        llm: LLMClient,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ):
        self.llm = llm
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.temperature = temperature
        self.max_tokens = max_tokens

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    @abstractmethod
    def system_prompt(self) -> str:
        ...

    @property
    @abstractmethod
    def output_type(self) -> type[BaseModel]:
        ...

    @abstractmethod
    def build_prompt(self, input_data: Any) -> str:
        ...

    @property
    def tools(self) -> list[dict[str, Any]] | None:
        return None

    def _build_output_instructions(self) -> str:
        schema = self.output_type.model_json_schema()
        return (
            f"\n\nYou MUST respond with valid JSON matching this schema:\n"
            f"```json\n{json.dumps(schema, indent=2)}\n```\n"
            f"Respond with ONLY the JSON object, no other text."
        )

    def _build_messages(self, input_data: Any) -> list[LLMMessage]:
        system = self.system_prompt + self._build_output_instructions()
        user_content = self.build_prompt(input_data)
        return [
            LLMMessage(role="system", content=system),
            LLMMessage(role="user", content=user_content),
        ]

    def _parse_output(self, response: LLMResponse) -> BaseModel:
        text = response.content.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            lines = lines[1:] if lines[0].startswith("```") else lines
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines)
        data = json.loads(text)
        return self.output_type.model_validate(data)

    async def execute(self, input_data: Any) -> AgentResult:
        messages = self._build_messages(input_data)
        model = self.llm.model_name()

        last_error = None
        retries = 0

        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                response = await self.llm.complete(
                    messages=messages,
                    tools=self.tools,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                latency_ms = (time.perf_counter() - start) * 1000
                output = self._parse_output(response)
                cost = _estimate_cost(model, response.usage)

                confidence = self._extract_confidence(output)

                return AgentResult(
                    output=output,
                    confidence=confidence,
                    trace=AgentTrace(
                        agent_name=self.name,
                        model=model,
                        latency_ms=round(latency_ms, 1),
                        usage=response.usage,
                        cost_usd=cost,
                        retries=retries,
                    ),
                )

            except (json.JSONDecodeError, ValidationError) as e:
                latency_ms = (time.perf_counter() - start) * 1000
                last_error = str(e)
                retries += 1
                if attempt < self.max_retries:
                    delay = self.retry_base_delay * (2 ** attempt)
                    await asyncio.sleep(delay)
                continue

            except Exception as e:
                latency_ms = (time.perf_counter() - start) * 1000
                last_error = str(e)
                retries += 1
                if attempt < self.max_retries:
                    delay = self.retry_base_delay * (2 ** attempt)
                    await asyncio.sleep(delay)
                continue

        return AgentResult(
            output=self.output_type.model_construct(),
            confidence=0.0,
            trace=AgentTrace(
                agent_name=self.name,
                model=model,
                latency_ms=round(latency_ms, 1),
                usage=TokenUsage(),
                cost_usd=0.0,
                retries=retries,
                error=last_error,
            ),
        )

    def _extract_confidence(self, output: BaseModel) -> float:
        if hasattr(output, "confidence"):
            return output.confidence
        return 0.5
