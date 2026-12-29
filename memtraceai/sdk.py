from collections.abc import Iterable, Mapping

from .config import Settings
from .models import (
    AddTurnsRequest,
    RecallRequest,
    RecallResponse,
    Turn,
    WriteResult,
)
from .service import MemoryService


class MemoryClient:
    def __init__(
        self,
        settings: Settings | None = None,
        service: MemoryService | None = None,
    ) -> None:
        self._service = service or MemoryService(settings=settings)

    def add_turns(
        self,
        agent_id: str,
        turns: Iterable[Turn | Mapping[str, str]],
    ) -> WriteResult:
        request = AddTurnsRequest.model_validate(
            {"agent_id": agent_id, "turns": list(turns)}
        )
        return self._service.add_turns(request.agent_id, request.turns)

    def recall(
        self,
        agent_id: str,
        query: str,
        top_k: int = 10,
        max_tokens: int = 2000,
        use_semantic: bool = True,
        use_importance: bool = True,
        use_decay: bool = True,
    ) -> RecallResponse:
        request = RecallRequest.model_validate(
            {
                "agent_id": agent_id,
                "query": query,
                "top_k": top_k,
                "max_tokens": max_tokens,
                "use_semantic": use_semantic,
                "use_importance": use_importance,
                "use_decay": use_decay,
            }
        )
        return self._service.recall(
            agent_id=request.agent_id,
            query=request.query,
            top_k=request.top_k,
            max_tokens=request.max_tokens,
            use_semantic=request.use_semantic,
            use_importance=request.use_importance,
            use_decay=request.use_decay,
        )

    def close(self) -> None:
        self._service.store.close()
