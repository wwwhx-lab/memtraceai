import json
from collections.abc import Callable

import numpy as np
import pytest

from memtraceai.config import Settings
from memtraceai.llm import ModelCallError
from memtraceai.service import MemoryService


class FakeLLM:
    def __init__(self, chat_responses=None, vectors=None) -> None:
        self.chat_responses = list(chat_responses or [])
        self.vectors = vectors or {}
        self.fail_embeddings = set()
        self.chat_calls = 0
        self.embed_calls = []

    def chat(self, prompt: str) -> str:
        self.chat_calls += 1
        if not self.chat_responses:
            return json.dumps({"memories": []})
        response = self.chat_responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def embed(self, text: str):
        self.embed_calls.append(text)
        if text in self.fail_embeddings:
            raise ModelCallError(f"向量生成失败：{text}")
        return np.asarray(self.vectors.get(text, [1.0, 0.0]), dtype=np.float32)


def memory_json(
    content: str,
    kind: str = "FACT",
    importance: float = 8,
    entities=None,
) -> str:
    return json.dumps(
        {
            "memories": [
                {
                    "kind": kind,
                    "content": content,
                    "importance": importance,
                    "entities": entities or [],
                }
            ]
        },
        ensure_ascii=False,
    )


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(database_path=tmp_path / "memtrace.db")


@pytest.fixture
def service_factory(settings) -> Callable[[FakeLLM], MemoryService]:
    services = []

    def factory(llm: FakeLLM) -> MemoryService:
        service = MemoryService(settings=settings, llm=llm)
        services.append(service)
        return service

    yield factory
    for service in services:
        service.store.close()
