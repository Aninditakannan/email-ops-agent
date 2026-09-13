from abc import ABC, abstractmethod
from typing import Any

from src.models.agent import LLMMessage, LLMResponse


class LLMClient(ABC):
    """Abstract LLM client. All providers implement this interface."""

    @abstractmethod
    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        ...

    @abstractmethod
    def model_name(self) -> str:
        ...
