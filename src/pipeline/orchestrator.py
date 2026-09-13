import logging
import time
import uuid
from typing import Any

from src.agents.classifier import ClassifierAgent
from src.agents.extractor import ExtractionInput, ExtractorAgent
from src.agents.responder import ResponderAgent, ResponderInput
from src.agents.router import RouterAgent, RouterInput
from src.llm.client import LLMClient
from src.models.agent import AgentTrace
from src.models.case import CaseStatus
from src.models.email import InboundEmail
from src.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class PipelineResult:
    def __init__(self):
        self.pipeline_id: str = f"run-{uuid.uuid4().hex[:8]}"
        self.email_id: str = ""
        self.classification: Any = None
        self.entities: Any = None
        self.action_plan: Any = None
        self.tool_results: dict[str, Any] = {}
        self.response: Any = None
        self.traces: list[AgentTrace] = []
        self.overall_confidence: float = 0.0
        self.total_cost_usd: float = 0.0
        self.total_latency_ms: float = 0.0
        self.status: str = "pending"
        self.escalation_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline_id": self.pipeline_id,
            "email_id": self.email_id,
            "classification": self.classification.model_dump() if self.classification else None,
            "entities": self.entities.model_dump() if self.entities else None,
            "action_plan": self.action_plan.model_dump() if self.action_plan else None,
            "tool_results": self.tool_results,
            "response": self.response.model_dump() if self.response else None,
            "traces": [t.model_dump() for t in self.traces],
            "overall_confidence": self.overall_confidence,
            "total_cost_usd": self.total_cost_usd,
            "total_latency_ms": round(self.total_latency_ms, 1),
            "status": self.status,
            "escalation_reason": self.escalation_reason,
        }


class PipelineOrchestrator:
    def __init__(
        self,
        llm: LLMClient,
        tool_registry: ToolRegistry,
        confidence_threshold: float = 0.7,
        max_retries: int = 3,
    ):
        self.llm = llm
        self.tool_registry = tool_registry
        self.confidence_threshold = confidence_threshold

        agent_kwargs = {"llm": llm, "max_retries": max_retries}
        self.classifier = ClassifierAgent(**agent_kwargs)
        self.extractor = ExtractorAgent(**agent_kwargs)
        self.router = RouterAgent(**agent_kwargs)
        self.responder = ResponderAgent(**agent_kwargs)

    async def process_email(self, email: InboundEmail) -> PipelineResult:
        result = PipelineResult()
        result.email_id = email.id
        pipeline_start = time.perf_counter()

        try:
            # Step 1: Classify
            logger.info(f"[{result.pipeline_id}] Classifying email {email.id}")
            classify_result = await self.classifier.execute(email)
            result.classification = classify_result.output
            result.traces.append(classify_result.trace)

            if classify_result.trace.error:
                result.status = "error"
                result.escalation_reason = f"Classification failed: {classify_result.trace.error}"
                return self._finalize(result, pipeline_start)

            # Step 2: Extract entities
            logger.info(f"[{result.pipeline_id}] Extracting entities")
            extract_input = ExtractionInput(email=email, classification=classify_result.output)
            extract_result = await self.extractor.execute(extract_input)
            result.entities = extract_result.output
            result.traces.append(extract_result.trace)

            # Step 3: Route and decide
            logger.info(f"[{result.pipeline_id}] Routing")
            router_input = RouterInput(
                classification=classify_result.output,
                entities=extract_result.output,
            )
            router_result = await self.router.execute(router_input)
            result.action_plan = router_result.output
            result.traces.append(router_result.trace)

            if router_result.output.should_escalate:
                result.status = "escalated"
                result.escalation_reason = router_result.output.escalation_reason
                return self._finalize(result, pipeline_start)

            # Step 4: Execute tools
            logger.info(f"[{result.pipeline_id}] Executing tools")
            result.tool_results = await self._execute_tools(
                email, router_result.output.actions, extract_result.output
            )

            # Step 5: Generate response
            logger.info(f"[{result.pipeline_id}] Generating response")
            responder_input = ResponderInput(
                email=email,
                classification=classify_result.output,
                entities=extract_result.output,
                action_plan=router_result.output,
                tool_results=result.tool_results,
            )
            response_result = await self.responder.execute(responder_input)
            result.response = response_result.output
            result.traces.append(response_result.trace)

            # Step 6: Confidence check
            confidences = [
                classify_result.confidence,
                extract_result.confidence,
                router_result.confidence,
                response_result.confidence,
            ]
            result.overall_confidence = min(confidences)

            if result.overall_confidence >= self.confidence_threshold:
                result.status = "auto_responded"
            else:
                result.status = "awaiting_review"
                result.escalation_reason = (
                    f"Low confidence ({result.overall_confidence:.2f} < "
                    f"{self.confidence_threshold:.2f})"
                )

        except Exception as e:
            logger.exception(f"[{result.pipeline_id}] Pipeline error")
            result.status = "error"
            result.escalation_reason = str(e)

        return self._finalize(result, pipeline_start)

    async def _execute_tools(
        self, email: InboundEmail, actions: list[str], entities: Any
    ) -> dict[str, Any]:
        results = {}

        for action in actions:
            if not self.tool_registry.has_tool(action):
                results[action] = {"skipped": True, "reason": f"Unknown tool: {action}"}
                continue

            arguments = self._build_tool_arguments(action, email, entities)
            tool_result = await self.tool_registry.call(action, arguments)
            results[action] = tool_result

        return results

    def _build_tool_arguments(
        self, action: str, email: InboundEmail, entities: Any
    ) -> dict[str, Any]:
        if action == "lookup_customer":
            return {
                "email": entities.customer_email or email.sender,
                "name": entities.customer_name or "",
            }
        elif action == "lookup_order":
            return {"order_id": entities.order_id or ""}
        elif action == "search_knowledge_base":
            return {"query": entities.product or email.subject}
        elif action == "create_case":
            return {
                "email_id": email.id,
                "category": "general",
                "urgency": "medium",
                "summary": email.subject,
            }
        elif action == "update_case":
            return {"case_id": "", "status": CaseStatus.IN_PROGRESS.value}
        elif action == "get_case":
            return {"case_id": ""}
        return {}

    def _finalize(self, result: PipelineResult, pipeline_start: float) -> PipelineResult:
        result.total_latency_ms = (time.perf_counter() - pipeline_start) * 1000
        result.total_cost_usd = sum(t.cost_usd for t in result.traces)
        logger.info(
            f"[{result.pipeline_id}] Complete — status={result.status} "
            f"confidence={result.overall_confidence:.2f} "
            f"cost=${result.total_cost_usd:.4f} "
            f"latency={result.total_latency_ms:.0f}ms"
        )
        return result
