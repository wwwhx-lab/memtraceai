from fastapi.testclient import TestClient

from memtraceai.api import create_app, get_service
from memtraceai.llm import ModelCallError
from memtraceai.models import RecallResponse, WriteResult
from memtraceai.sdk import MemoryClient
from tests.conftest import FakeLLM, memory_json


def make_http_client(service) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_service] = lambda: service
    return TestClient(app)


def test_health(monkeypatch) -> None:
    monkeypatch.setenv("APP_ENV", "test")
    response = make_http_client(None).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "up", "env": "test", "version": "0.1.0"}


def test_sdk_and_http_share_response_models(service_factory) -> None:
    llm = FakeLLM(
        [
            memory_json("用户在北京做医疗软件"),
            memory_json("用户喜欢无糖美式", "PREFERENCE"),
        ],
        vectors={
            "用户在北京做医疗软件": [1, 0],
            "用户喜欢无糖美式": [0, 1],
            "用户做什么工作": [1, 0],
        },
    )
    service = service_factory(llm)
    sdk = MemoryClient(service=service)
    http = make_http_client(service)

    written = sdk.add_turns(
        "demo",
        [{"role": "user", "content": "我在北京做医疗软件"}],
    )
    assert isinstance(written, WriteResult)
    response = http.post(
        "/memories/turns",
        json={
            "agent_id": "demo",
            "turns": [{"role": "user", "content": "我喜欢无糖美式"}],
        },
    )
    assert response.status_code == 200
    assert WriteResult.model_validate(response.json()).created == 1

    recalled = http.post(
        "/memories/recall",
        json={
            "agent_id": "demo",
            "query": "用户做什么工作",
            "top_k": 5,
            "use_semantic": False,
            "use_importance": False,
            "use_decay": False,
        },
    )
    assert recalled.status_code == 200
    parsed = RecallResponse.model_validate(recalled.json())
    assert parsed.count == 2
    assert parsed.total_tokens > 0
    assert [memory.score for memory in parsed.memories] == [1.0, 1.0]
    sdk_result = sdk.recall(
        "demo",
        "用户做什么工作",
        top_k=5,
        use_semantic=False,
        use_importance=False,
        use_decay=False,
    )
    assert isinstance(sdk_result, RecallResponse)
    assert [memory.score for memory in sdk_result.memories] == [1.0, 1.0]
    assert set(sdk_result.model_dump()) == set(recalled.json())


def test_http_empty_turns_and_validation(service_factory) -> None:
    http = make_http_client(service_factory(FakeLLM()))
    empty = http.post("/memories/turns", json={"agent_id": "demo", "turns": []})
    assert empty.status_code == 200
    assert empty.json() == {"created": 0, "deduped": 0, "conflicted": 0}
    invalid = http.post(
        "/memories/recall",
        json={"agent_id": "demo", "query": "问题", "top_k": 0},
    )
    assert invalid.status_code == 400
    missing = http.post("/memories/recall", json={"query": "问题"})
    assert missing.status_code == 422


def test_http_model_failure_returns_502(service_factory) -> None:
    llm = FakeLLM([ModelCallError("模型连续超时")])
    http = make_http_client(service_factory(llm))
    response = http.post(
        "/memories/turns",
        json={
            "agent_id": "demo",
            "turns": [{"role": "user", "content": "测试"}],
        },
    )
    assert response.status_code == 502
    assert "模型连续超时" in response.json()["detail"]
