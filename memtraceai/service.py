import sqlite3
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np

from .config import Settings
from .extractor import MemoryExtractor
from .llm import LLMProvider, ModelCallError, OpenAILLM, Vector
from .models import MemoryHit, MemoryKind, RecallResponse, Turn, WriteResult
from .scoring import (
    cosine_similarities,
    cosine_similarity,
    fit_token_budget,
    memory_score,
)
from .store import MemoryRecord, SQLiteStore


class MemoryService:
    def __init__(
        self,
        settings: Settings | None = None,
        llm: LLMProvider | None = None,
        store: SQLiteStore | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.store = store or SQLiteStore(self.settings.database_path)
        self.llm = llm or OpenAILLM(self.settings)
        self.extractor = MemoryExtractor(self.llm)
        self._record_cache: dict[str, list[MemoryRecord]] = {}
        self._vector_cache: dict[str, tuple[tuple[int, ...], np.ndarray]] = {}

    def add_turns(self, agent_id: str, turns: Sequence[Turn]) -> WriteResult:
        if not turns:
            return WriteResult()
        candidates = self.extractor.extract(list(turns))
        result = WriteResult()
        now = datetime.now(timezone.utc)

        with self.store.transaction() as conn:
            for candidate in candidates:
                try:
                    embedding = self.llm.embed(candidate.content)
                except ModelCallError:
                    self.store.insert(
                        conn,
                        agent_id,
                        candidate,
                        embedding=None,
                        conflict_flag=False,
                        pending_embedding=True,
                        now=now,
                    )
                    result.created += 1
                    continue

                best, similarity = self._nearest(agent_id, embedding, conn)
                if best is not None and similarity >= self.settings.dedup_threshold:
                    self.store.reinforce(conn, best.id, now)
                    result.deduped += 1
                    continue

                conflicted = similarity >= self.settings.conflict_threshold
                self.store.insert(
                    conn,
                    agent_id,
                    candidate,
                    embedding=embedding,
                    conflict_flag=conflicted,
                    pending_embedding=False,
                    now=now,
                )
                result.created += 1
                if conflicted:
                    result.conflicted += 1
        self._record_cache.pop(agent_id, None)
        self._vector_cache.pop(agent_id, None)
        return result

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
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")
        if max_tokens <= 0:
            raise ValueError("max_tokens 必须大于 0")
        records = self._active_records(agent_id)
        if not records:
            return RecallResponse()

        query_embedding = self.llm.embed(query)
        vectors = self._normalized_vectors(agent_id, records)
        similarities = cosine_similarities(
            query_embedding,
            vectors,
            vectors_normalized=True,
        )
        now = datetime.now(timezone.utc)
        scored = [
            (
                memory_score(
                    cosine=float(similarity),
                    importance=record.importance,
                    reference_time=record.last_access_at or record.created_at,
                    now=now,
                    half_life_days=self.settings.decay_half_life_days,
                    use_semantic=use_semantic,
                    use_importance=use_importance,
                    use_decay=use_decay,
                ),
                record,
            )
            for record, similarity in zip(records, similarities, strict=True)
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        ranked = scored[:top_k]
        count, total_tokens = fit_token_budget(
            [record.content for _, record in ranked],
            max_tokens,
        )
        selected = ranked[:count]
        selected_ids = [record.id for _, record in selected]
        self.store.reinforce_many(selected_ids, now)
        self._refresh_cached_records(agent_id, selected_ids, now)
        return RecallResponse(
            memories=[self._to_hit(score, record) for score, record in selected],
            total_tokens=total_tokens,
            count=count,
        )

    def _active_records(self, agent_id: str) -> list[MemoryRecord]:
        if agent_id not in self._record_cache:
            self._record_cache[agent_id] = self.store.list_active(agent_id)
        return self._record_cache[agent_id]

    def _normalized_vectors(
        self,
        agent_id: str,
        records: list[MemoryRecord],
    ) -> np.ndarray:
        record_ids = tuple(record.id for record in records)
        cached = self._vector_cache.get(agent_id)
        if cached is not None and cached[0] == record_ids:
            return cached[1]
        matrix = np.stack([record.embedding for record in records])
        norms = np.linalg.norm(matrix, axis=1)
        normalized = np.divide(
            matrix,
            norms[:, None],
            out=np.zeros_like(matrix),
            where=norms[:, None] != 0,
        )
        self._vector_cache[agent_id] = (record_ids, normalized)
        return normalized

    def _refresh_cached_records(
        self,
        agent_id: str,
        memory_ids: list[int],
        now: datetime,
    ) -> None:
        records = self._record_cache.get(agent_id)
        if records is None:
            return
        selected = set(memory_ids)
        for index, record in enumerate(records):
            if record.id in selected:
                records[index] = replace(record, last_access_at=now)

    def _nearest(
        self,
        agent_id: str,
        embedding: Vector,
        conn: sqlite3.Connection,
    ) -> tuple[MemoryRecord | None, float]:
        best: MemoryRecord | None = None
        highest = 0.0
        for record in self.store.list_active(agent_id, conn=conn):
            similarity = cosine_similarity(embedding, record.embedding)
            if similarity > highest:
                best = record
                highest = similarity
        return best, highest

    @staticmethod
    def _to_hit(score: float, record: MemoryRecord) -> MemoryHit:
        return MemoryHit(
            id=record.id,
            content=record.content,
            kind=MemoryKind(record.kind),
            score=score,
            importance=record.importance,
            created_at=record.created_at,
        )
