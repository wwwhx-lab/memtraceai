import json

import pytest

from memtraceai.extractor import MemoryExtractor
from memtraceai.llm import ModelCallError
from memtraceai.models import MemoryKind, Turn
from tests.conftest import FakeLLM, memory_json


def test_extract_and_parse_json() -> None:
    llm = FakeLLM([memory_json("用户在北京工作", entities=["北京", "用户"])])
    memories = MemoryExtractor(llm).extract(
        [Turn(role="user", content="我在北京工作")]
    )
    assert len(memories) == 1
    assert memories[0].kind == MemoryKind.FACT
    assert memories[0].importance == 8
    assert memories[0].entities == ["北京", "用户"]
    assert "我在北京工作" in llm.chat_responses or llm.chat_calls == 1


def test_parse_code_fence_and_array() -> None:
    fenced = "```json\n" + memory_json("用户喜欢美式", "PREFERENCE") + "\n```"
    assert MemoryExtractor.parse(fenced)[0].kind == MemoryKind.PREFERENCE
    array = json.dumps(
        [{"kind": "EVENT", "content": "用户去了上海", "importance": 6}]
    )
    assert MemoryExtractor.parse(array)[0].kind == MemoryKind.EVENT


def test_parse_empty_result() -> None:
    assert MemoryExtractor.parse('{"memories": []}') == []


@pytest.mark.parametrize(
    "text",
    [
        "不是 JSON",
        "{}",
        '{"memories": [{"kind": "OTHER", "content": "x", "importance": 8}]}',
        '{"memories": [{"kind": "FACT", "content": "x", "importance": 11}]}',
    ],
)
def test_parse_invalid_result(text: str) -> None:
    with pytest.raises(ModelCallError):
        MemoryExtractor.parse(text)
