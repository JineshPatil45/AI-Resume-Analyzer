"""FastAPI application entry point."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.database.connection import (
    create_db_engine,
    create_session_factory,
    init_db,
)
from app.routes.analysis_routes import router as analysis_router
from app.routes.health_routes import router as health_router
from app.routes.history_routes import router as history_router
from app.routes.resume_routes import router as resume_router
from app.utils.error_handlers import register_exception_handlers


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app_settings = settings or get_settings()
    engine = create_db_engine(app_settings.database_url)
    session_factory = create_session_factory(engine)
    init_db(engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            engine.dispose()

    application = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description=(
            "Backend API for parsing resumes, extracting and matching skills via NLP, "
            "evaluating candidate-job fit with Google Gemini, and computing transparent scores."
        ),
        debug=app_settings.debug,
        lifespan=lifespan,
    )
    application.state.db_engine = engine
    application.state.db_session_factory = session_factory

    application.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(application)
    application.include_router(health_router)
    application.include_router(resume_router)
    application.include_router(analysis_router)
    application.include_router(history_router)
    return application


app = create_app()
