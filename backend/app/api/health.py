from collections.abc import Callable
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Response, status
from pydantic import BaseModel

from app.db.session import ping_database

router = APIRouter(tags=["health"])

DatabasePing = Callable[[], bool]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    database: Literal["ok", "unavailable"]


def get_database_ping() -> DatabasePing:
    return ping_database


@router.get("/health", response_model=HealthResponse)
def health(
    response: Response, ping: Annotated[DatabasePing, Depends(get_database_ping)]
) -> HealthResponse:
    if ping():
        return HealthResponse(status="ok", database="ok")
    response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(status="degraded", database="unavailable")
