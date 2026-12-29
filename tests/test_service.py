import json
import sqlite3

import pytest

from memtraceai.llm import ModelCallError
from memtraceai.models import Turn
from tests.conftest import FakeLLM, memory_json


def user_turn(content: str = "我在北京做医疗软件") -> list[Turn]:
    return [Turn(role="user", content=content)]


def fetch_all(settings, sql: str):
    with sqlite3.connect(settings.database_path) as conn:
        return conn.execute(sql).fetchall()


def test_empty_turns_do_not_call_model_or_write(service_factory) -> None:
    llm = FakeLLM()
    service = service_factory(llm)
    result = service.add_turns("demo", [])
    assert result.model_dump() == {"created": 0, "deduped": 0, "conflicted": 0}
    assert llm.chat_calls == 0


def test_empty_extraction_is_a_normal_empty_write(service_factory, settings) -> None:
    llm = FakeLLM(['{"memories": []}'])
    service = service_factory(llm)
    result = service.add_turns("demo", user_turn())
    assert result.model_dump() == {"created": 0, "deduped": 0, "conflicted": 0}
    assert llm.chat_calls == 1
    assert fetch_all(settings, "SELECT COUNT(*) FROM memories")[0][0] == 0


def test_write_memory_and_create_schema(service_factory, settings) -> None:
    llm = FakeLLM([memory_json("用户在北京做医疗软件", entities=["北京", "医疗软件"])])
    service = service_factory(llm)
    result = service.add_turns("demo", user_turn())
    assert result.created == 1
    rows = fetch_all(
        settings,
        "SELECT kind, content, importance, entities, status, reinforced_count "
        "FROM memories",
    )
    assert rows[0][:3] == ("FACT", "用户在北京做医疗软件", 8.0)
    assert json.loads(rows[0][3]) == ["北京", "医疗软件"]
    assert rows[0][4:] == ("active", 0)
    tables = {
        row[0]
        for row in fetch_all(settings, "SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert {"memories", "memory_versions", "spans"} <= tables


@pytest.mark.parametrize("kind", ["EVENT", "FACT", "PREFERENCE"])
def test_all_memory_kinds_are_stored(service_factory, settings, kind) -> None:
    llm = FakeLLM([memory_json("一条分类记忆", kind)])
    service = service_factory(llm)
    assert service.add_turns("demo", user_turn()).created == 1
    assert fetch_all(settings, "SELECT kind FROM memories")[0][0] == kind


def test_duplicate_reinforces_existing_memory(service_factory, settings) -> None:
    llm = FakeLLM([
        memory_json("用户住在北京"),
        memory_json("用户住在北京"),
    ])
    service = service_factory(llm)
    service.add_turns("demo", user_turn("我住在北京"))
    result = service.add_turns("demo", user_turn("我的北京住所不变"))
    assert result.deduped == 1
    assert result.created == 0
    rows = fetch_all(
        settings,
        "SELECT COUNT(*), reinforced_count, last_access_at FROM memories",
    )
    assert rows[0][0] == 1
    assert rows[0][1] == 1
    assert rows[0][2] is not None


def test_conflict_band_inserts_and_marks_without_decision(service_factory, settings) -> None:
    first = "用户在北京工作"
    second = "用户在上海工作"
    llm = FakeLLM(
        [memory_json(first), memory_json(second)],
        vectors={first: [1, 0], second: [0.8, 0.6]},
    )
    service = service_factory(llm)
    service.add_turns("demo", user_turn("我在北京工作"))
    result = service.add_turns("demo", user_turn("我在上海工作"))
    assert result.model_dump() == {"created": 1, "deduped": 0, "conflicted": 1}
    rows = fetch_all(
        settings,
        "SELECT content, conflict_flag, status FROM memories ORDER BY id",
    )
    assert rows == [(first, 0, "active"), (second, 1, "active")]


def test_same_batch_duplicate_uses_uncommitted_record(service_factory, settings) -> None:
    payload = json.dumps({
        "memories": [
            {"kind": "FACT", "content": "用户住在北京", "importance": 8},
            {"kind": "FACT", "content": "用户住在北京", "importance": 8},
        ]
    }, ensure_ascii=False)
    service = service_factory(FakeLLM([payload]))
    result = service.add_turns("demo", user_turn())
    assert result.model_dump() == {"created": 1, "deduped": 1, "conflicted": 0}
    assert fetch_all(settings, "SELECT COUNT(*) FROM memories")[0][0] == 1


def test_embedding_failure_degrades_to_pending(service_factory, settings) -> None:
    content = "这条记忆没有向量"
    llm = FakeLLM([memory_json(content)])
    llm.fail_embeddings.add(content)
    service = service_factory(llm)
    result = service.add_turns("demo", user_turn())
    assert result.created == 1
    row = fetch_all(
        settings,
        "SELECT embedding IS NULL, pending_embedding FROM memories",
    )[0]
    assert row == (1, 1)
    assert service.recall("demo", "这条记忆是什么").count == 0


def test_chat_failure_does_not_write(service_factory, settings) -> None:
    llm = FakeLLM([ModelCallError("模型连续超时")])
    service = service_factory(llm)
    with pytest.raises(ModelCallError):
        service.add_turns("demo", user_turn())
    assert fetch_all(settings, "SELECT COUNT(*) FROM memories")[0][0] == 0


def test_batch_rolls_back_when_later_insert_fails(
    service_factory,
    settings,
    monkeypatch,
) -> None:
    first = "第一条记忆"
    second = "第二条记忆"
    payload = json.dumps({
        "memories": [
            {"kind": "FACT", "content": first, "importance": 8},
            {"kind": "FACT", "content": second, "importance": 8},
        ]
    }, ensure_ascii=False)
    llm = FakeLLM(
        [payload],
        vectors={first: [1, 0], second: [0, 1], "query": [1, 0]},
    )
    service = service_factory(llm)
    original_insert = service.store.insert
    calls = 0

    def failing_insert(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("模拟数据库失败")
        return original_insert(*args, **kwargs)

    monkeypatch.setattr(service.store, "insert", failing_insert)
    with pytest.raises(RuntimeError, match="模拟数据库失败"):
        service.add_turns("demo", user_turn())
    assert fetch_all(settings, "SELECT COUNT(*) FROM memories")[0][0] == 0


def test_recall_sorts_limits_and_reinforces(service_factory, settings) -> None:
    contents = ["相关记忆", "次相关记忆", "无关记忆"]
    payload = json.dumps({
        "memories": [
            {"kind": "FACT", "content": content, "importance": 8}
            for content in contents
        ]
    }, ensure_ascii=False)
    llm = FakeLLM(
        [payload],
        vectors={
            "相关记忆": [1, 0, 0],
            "次相关记忆": [0.6, 0.8, 0],
            "无关记忆": [0, 1, 0],
            "问题": [1, 0, 0],
        },
    )
    service = service_factory(llm)
    service.add_turns("demo", user_turn())
    result = service.recall("demo", "问题", top_k=2)
    assert result.count == 2
    assert [memory.content for memory in result.memories] == contents[:2]
    assert result.memories[0].score > result.memories[1].score
    rows = fetch_all(
        settings,
        "SELECT content, reinforced_count, last_access_at IS NOT NULL "
        "FROM memories ORDER BY id",
    )
    assert [(row[0], row[1], row[2]) for row in rows] == [
        ("相关记忆", 1, 1),
        ("次相关记忆", 1, 1),
        ("无关记忆", 0, 0),
    ]


def test_recall_can_disable_all_score_factors(service_factory) -> None:
    payload = json.dumps({
        "memories": [
            {"kind": "FACT", "content": "甲", "importance": 1},
            {"kind": "FACT", "content": "乙", "importance": 10},
        ]
    }, ensure_ascii=False)
    llm = FakeLLM(
        [payload],
        vectors={"甲": [1, 0], "乙": [0, 1], "问题": [1, 0]},
    )
    service = service_factory(llm)
    service.add_turns("demo", user_turn())
    result = service.recall(
        "demo",
        "问题",
        use_semantic=False,
        use_importance=False,
        use_decay=False,
    )
    assert [memory.score for memory in result.memories] == [1.0, 1.0]


def test_token_budget_returns_complete_first_memory(service_factory) -> None:
    content = "这是一条长度明显超过二十个 token 的完整中文记忆内容"
    service = service_factory(FakeLLM([memory_json(content)]))
    service.add_turns("demo", user_turn())
    result = service.recall("demo", "记忆", max_tokens=1)
    assert result.count == 1
    assert result.memories[0].content == content
    assert result.total_tokens > 1


def test_agent_isolation_and_archived_exclusion(service_factory, settings) -> None:
    llm = FakeLLM([memory_json("用户在北京工作")])
    service = service_factory(llm)
    service.add_turns("agent-a", user_turn())
    assert service.recall("agent-b", "用户在哪儿").count == 0
    assert service.recall("agent-a", "用户在哪儿").count == 1
    with sqlite3.connect(settings.database_path) as conn:
        conn.execute("UPDATE memories SET status='archived'")
        conn.commit()
    fresh_service = service_factory(llm)
    assert fresh_service.recall("agent-a", "用户在哪儿").count == 0


def test_new_write_invalidates_cached_recall(service_factory) -> None:
    first = "用户在北京工作"
    second = "用户喜欢无糖美式"
    llm = FakeLLM(
        [memory_json(first), memory_json(second, "PREFERENCE")],
        vectors={first: [1, 0], second: [0, 1], "偏好": [0, 1]},
    )
    service = service_factory(llm)
    service.add_turns("demo", user_turn("我在北京工作"))
    assert service.recall("demo", "偏好").count == 1
    service.add_turns("demo", user_turn("我喜欢无糖美式"))
    result = service.recall("demo", "偏好")
    assert result.count == 2
    assert result.memories[0].content == second


def test_empty_database_returns_empty_without_embedding(service_factory) -> None:
    llm = FakeLLM()
    service = service_factory(llm)
    result = service.recall("nobody", "任何问题")
    assert result.model_dump() == {"memories": [], "total_tokens": 0, "count": 0}
    assert llm.embed_calls == []


@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"max_tokens": 0}])
def test_invalid_recall_limits(service_factory, kwargs) -> None:
    service = service_factory(FakeLLM())
    with pytest.raises(ValueError):
        service.recall("demo", "问题", **kwargs)
