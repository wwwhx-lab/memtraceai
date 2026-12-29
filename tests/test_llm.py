from types import SimpleNamespace

import numpy as np
import pytest

from memtraceai.config import Settings
from memtraceai.llm import ModelCallError, OpenAILLM


def make_llm(create) -> OpenAILLM:
    llm = OpenAILLM.__new__(OpenAILLM)
    llm._retries = 2
    llm._chat_model = "test-chat"
    llm._embed_model = "test-embed"
    completions = SimpleNamespace(create=create)
    llm._chat_client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    llm._embed_client = SimpleNamespace()
    return llm


def successful_response(**kwargs):
    message = SimpleNamespace(content='{"memories": []}')
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_chat_retries_twice_then_succeeds() -> None:
    calls = 0

    def create(**kwargs):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise TimeoutError("timeout")
        return successful_response()

    assert make_llm(create).chat("prompt") == '{"memories": []}'
    assert calls == 3


def test_chat_raises_after_two_retries() -> None:
    calls = 0

    def create(**kwargs):
        nonlocal calls
        calls += 1
        raise TimeoutError("timeout")

    with pytest.raises(ModelCallError, match="已重试 2 次"):
        make_llm(create).chat("prompt")
    assert calls == 3


def test_chat_does_not_force_provider_specific_temperature() -> None:
    captured = {}

    def create(**kwargs):
        captured.update(kwargs)
        return successful_response()

    make_llm(create).chat("prompt")
    assert "temperature" not in captured


def test_embedding_retries_twice_then_succeeds() -> None:
    calls = 0

    def create(**kwargs):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise TimeoutError("timeout")
        return SimpleNamespace(data=[SimpleNamespace(embedding=[1.0, 0.0])])

    llm = make_llm(successful_response)
    llm._embed_client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    vector = llm.embed("text")
    assert calls == 3
    assert np.array_equal(vector, np.asarray([1, 0], dtype=np.float32))


def test_chat_and_embedding_can_use_independent_providers(monkeypatch) -> None:
    calls = []

    def fake_client(**kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr("memtraceai.llm.OpenAI", fake_client)
    settings = Settings(
        _env_file=None,
        base_url="http://shared.local/v1",
        api_key="shared-key",
        chat_base_url="http://chat.local/v1",
        chat_api_key="chat-key",
        embed_base_url="http://embed.local/v1",
        embed_api_key="embed-key",
    )
    OpenAILLM(settings)
    assert len(calls) == 2
    assert calls[0]["base_url"] == "http://chat.local/v1"
    assert calls[0]["api_key"] == "chat-key"
    assert calls[1]["base_url"] == "http://embed.local/v1"
    assert calls[1]["api_key"] == "embed-key"
