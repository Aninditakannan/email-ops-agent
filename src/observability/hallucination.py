import json
from typing import Any

from src.llm.client import LLMClient
from src.models.agent import LLMMessage


class HallucinationDetector:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def check(
        self,
        response_text: str,
        grounding_sources: dict[str, Any],
    ) -> dict[str, Any]:
        sources_text = json.dumps(grounding_sources, indent=2, default=str)

        messages = [
            LLMMessage(
                role="system",
                content=(
                    "You are a hallucination detection agent. Your job is to verify that a "
                    "customer support response is fully grounded in the provided source data.\n\n"
                    "Check for:\n"
                    "1. Fabricated details — names, IDs, amounts, dates not in the sources\n"
                    "2. Unsupported claims — statements not backed by the data\n"
                    "3. Contradictions — response says something different from the sources\n"
                    "4. Invented policies — rules or procedures not in the knowledge base\n\n"
                    "Respond with valid JSON:\n"
                    "```json\n"
                    '{\n  "is_grounded": true/false,\n'
                    '  "confidence": 0.0-1.0,\n'
                    '  "issues": ["list of specific issues found"],\n'
                    '  "verdict": "one sentence summary"\n'
                    "}\n```\n"
                    "Respond with ONLY the JSON object."
                ),
            ),
            LLMMessage(
                role="user",
                content=(
                    f"RESPONSE TO CHECK:\n{response_text}\n\n"
                    f"GROUNDING SOURCES:\n{sources_text}"
                ),
            ),
        ]

        try:
            result = await self.llm.complete(messages=messages)
            text = result.content.strip()
            if text.startswith("```"):
                lines = text.split("\n")
                lines = lines[1:] if lines[0].startswith("```") else lines
                if lines and lines[-1].strip() == "```":
                    lines = lines[:-1]
                text = "\n".join(lines)
            return json.loads(text)
        except Exception as e:
            return {
                "is_grounded": None,
                "confidence": 0.0,
                "issues": [f"Hallucination check failed: {str(e)}"],
                "verdict": "Unable to verify — manual review recommended",
            }
