from collections.abc import Callable
from typing import Protocol, TypeVar

import numpy as np
from numpy.typing import NDArray
from openai import OpenAI

from .config import Settings

Vector = NDArray[np.float32]
T = TypeVar("T")


class ModelCallError(RuntimeError):
    pass


class LLMProvider(Protocol):
    def chat(self, prompt: str) -> str: ...

    def embed(self, text: str) -> Vector: ...


class OpenAILLM:
    def __init__(self, settings: Settings) -> None:
        self._retries = settings.model_retries
        self._chat_model = settings.chat_model
        self._embed_model = settings.embed_model
        self._chat_client = OpenAI(
            base_url=settings.chat_base_url or settings.base_url,
            api_key=settings.chat_api_key or settings.api_key,
            timeout=settings.model_timeout,
            max_retries=0,
        )
        self._embed_client = OpenAI(
            base_url=settings.embed_base_url or settings.base_url,
            api_key=settings.embed_api_key or settings.api_key,
            timeout=settings.model_timeout,
            max_retries=0,
        )

    def chat(self, prompt: str) -> str:
        return self._retry("对话模型", lambda: self._chat_once(prompt))

    def embed(self, text: str) -> Vector:
        return self._retry("向量模型", lambda: self._embed_once(text))

    def _chat_once(self, prompt: str) -> str:
        response = self._chat_client.chat.completions.create(
            model=self._chat_model,
            messages=[
                {
                    "role": "system",
                    "content": "你是一个严格输出 JSON 的记忆抽取器。",
                },
                {"role": "user", "content": prompt},
            ],
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("对话模型返回了空内容")
        return content

    def _embed_once(self, text: str) -> Vector:
        response = self._embed_client.embeddings.create(
            model=self._embed_model,
            input=text,
        )
        vector = np.asarray(response.data[0].embedding, dtype=np.float32)
        if vector.size == 0 or not np.isfinite(vector).all():
            raise ValueError("向量模型返回了无效向量")
        return vector

    def _retry(self, label: str, operation: Callable[[], T]) -> T:
        for attempt in range(self._retries + 1):
            try:
                return operation()
            except Exception as exc:
                if attempt == self._retries:
                    message = f"{label}调用失败（已重试 {self._retries} 次）：{exc}"
                    raise ModelCallError(message) from exc
        raise AssertionError("unreachable")
