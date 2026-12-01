"""Root status route."""

from fastapi import APIRouter, Depends

from app.config import Settings, get_settings
from app.schemas.health_schema import AppStatusResponse

router = APIRouter(tags=["Health"])


@router.get("/", response_model=AppStatusResponse, summary="Application status")
def read_root(settings: Settings = Depends(get_settings)) -> AppStatusResponse:
    """Return basic application status and metadata."""
    return AppStatusResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
    )
