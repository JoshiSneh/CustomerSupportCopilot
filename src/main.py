"""
Main FastAPI application entry point.

This module initializes the Customer Support Copilot application with:
- Database setup
- Vector store loading
- Agent initialization
- API route registration
"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from src.api import router, register_health_endpoints
from src.core import settings, SupportDatabase
from src.services import (
    build_support_agent,
    SupportRequestService,
    VectorStoreService,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def application_lifespan(app: FastAPI):
    """
    Manage application lifecycle.

    Initializes all services on startup and cleans up on shutdown.

    Args:
        app: FastAPI application instance

    Yields:
        Control back to FastAPI during application runtime
    """
    settings.local_data_dir.mkdir(parents=True, exist_ok=True)

    database = SupportDatabase(settings.application_db_path)
    database.initialize_schema()

    checkpoint_context = None
    checkpoint_open = False

    try:
        logger.info("Loading vector store from %s", settings.vector_store_dir)
        vector_store = VectorStoreService(
            settings.vector_store_dir,
            settings.aws_region,
            settings.bedrock_embed_model_id
        )

        checkpoint_context = AsyncSqliteSaver.from_conn_string(
            str(settings.checkpoint_db_path)
        )
        checkpointer = await checkpoint_context.__aenter__()
        checkpoint_open = True
        await checkpointer.setup()

        logger.info("Building support agent")
        agent = build_support_agent(settings, database, vector_store, checkpointer)

        support_service = SupportRequestService(
            settings,
            database,
            vector_store,
            agent
        )

        app.state.container = SimpleNamespace(
            database=database,
            vector_store=vector_store,
            checkpointer=checkpointer,
            support_service=support_service,
        )
        app.state.startup_error = None

        logger.info("Application ready with %d indexed documents", vector_store.count)

    except Exception as exc:
        logger.exception("Application initialization failed")
        app.state.container = None
        app.state.startup_error = str(exc)

    try:
        yield
    finally:
        if checkpoint_context is not None and checkpoint_open:
            await checkpoint_context.__aexit__(None, None, None)
            logger.info("Checkpointer connection closed")


app = FastAPI(
    title=settings.app_name,
    description=(
        "AI-powered customer support copilot with RAG over product manuals "
        "and historical tickets. The HTML frontend calls this API; all model "
        "and embedding provider access stays in the backend."
    ),
    version="1.0.0",
    lifespan=application_lifespan,
)

app.include_router(router)
register_health_endpoints(app)

UI_DIRECTORY = Path(__file__).resolve().parents[1] / "ui"
app.mount("/ui", StaticFiles(directory=UI_DIRECTORY), name="ui-assets")


@app.get("/", include_in_schema=False)
def serve_chat_ui():
    """Serve the browser-based chat interface."""
    return FileResponse(UI_DIRECTORY / "index.html")

logger.info("FastAPI application configured")
