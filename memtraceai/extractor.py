import json
import re

from pydantic import ValidationError

from .llm import LLMProvider, ModelCallError
from .models import ExtractedMemory, Turn

_PROMPT = """请从对话中抽取值得长期保存的记忆，只输出 JSON，不要输出解释。
格式：{"memories": [{"kind": "FACT", "content": "...", "importance": 8, "entities": ["..."]}]}
kind 只能是 EVENT（发生过的事）、FACT（事实）、PREFERENCE（偏好）。
importance 是 1 到 10 的数字。content 用简洁中文写成一条独立完整的记忆。
没有值得保存的内容时返回 {"memories": []}。
对话如下：
"""


class MemoryExtractor:
    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    def extract(self, turns: list[Turn]) -> list[ExtractedMemory]:
        dialogue = json.dumps(
            [turn.model_dump() for turn in turns],
            ensure_ascii=False,
        )
        return self.parse(self._llm.chat(_PROMPT + dialogue))

    @staticmethod
    def parse(text: str) -> list[ExtractedMemory]:
        try:
            cleaned = text.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
                cleaned = re.sub(r"\s*```$", "", cleaned)
            payload = json.loads(cleaned)
            items = payload.get("memories") if isinstance(payload, dict) else payload
            if not isinstance(items, list):
                raise TypeError("memories 必须是数组")
            return [ExtractedMemory.model_validate(item) for item in items]
        except (json.JSONDecodeError, TypeError, ValidationError) as exc:
            raise ModelCallError("大模型返回的记忆格式不正确") from exc
