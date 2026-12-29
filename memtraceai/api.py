import os
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from . import __version__
from .llm import ModelCallError
from .models import (
    AddTurnsRequest,
    HealthResponse,
    RecallRequest,
    RecallResponse,
    WriteResult,
)
from .service import MemoryService


@lru_cache
def get_service() -> MemoryService:
    return MemoryService()


def create_app() -> FastAPI:
    app = FastAPI(title="MemTrace", version=__version__)

    @app.exception_handler(ModelCallError)
    async def model_error(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @app.exception_handler(ValueError)
    async def value_error(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.post("/memories/turns", response_model=WriteResult)
    def add_turns(
        request: AddTurnsRequest,
        service: Annotated[MemoryService, Depends(get_service)],
    ) -> WriteResult:
        return service.add_turns(request.agent_id, request.turns)

    @app.post("/memories/recall", response_model=RecallResponse)
    def recall(
        request: RecallRequest,
        service: Annotated[MemoryService, Depends(get_service)],
    ) -> RecallResponse:
        return service.recall(
            agent_id=request.agent_id,
            query=request.query,
            top_k=request.top_k,
            max_tokens=request.max_tokens,
            use_semantic=request.use_semantic,
            use_importance=request.use_importance,
            use_decay=request.use_decay,
        )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="up",
            env=os.getenv("APP_ENV", "dev"),
            version=__version__,
        )

    return app


app = create_app()
