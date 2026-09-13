import logging

from fastapi import FastAPI

from src.api.routes import init_routes, router
from src.config import get_settings
from src.human_in_the_loop.review import ReviewQueue
from src.llm.factory import create_llm_client
from src.observability.tracing import TraceStore
from src.pipeline.orchestrator import PipelineOrchestrator
from src.tools.setup import create_default_registry

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper()),
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)

app = FastAPI(
    title="AI Email Operations Platform",
    description="Multi-agent email processing pipeline with observability and human-in-the-loop",
    version="0.1.0",
)

llm_client = create_llm_client(settings)
tool_registry = create_default_registry()
trace_store = TraceStore()
review_queue = ReviewQueue()

orchestrator = PipelineOrchestrator(
    llm=llm_client,
    tool_registry=tool_registry,
    confidence_threshold=settings.confidence_threshold,
    max_retries=settings.max_retries,
)

init_routes(orchestrator, trace_store, review_queue)
app.include_router(router)
