"""Schemas for root and health check endpoints."""

from pydantic import BaseModel


class AppStatusResponse(BaseModel):
    """Response model for application status and health checks."""

    status: str
    app_name: str
    version: str
    environment: str
