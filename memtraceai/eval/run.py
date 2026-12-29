import json
import tempfile
from pathlib import Path

from memtraceai import MemoryClient
from memtraceai.config import Settings

from .cases import CASES


def evaluate(client: MemoryClient) -> dict:
    agent_id = "zh-eval-v0.1"
    for case in CASES:
        if case["turns"]:
            client.add_turns(agent_id=agent_id, turns=case["turns"])

    positive_hits = 0
    negative_rejections = 0
    positive_total = 0
    negative_total = 0
    details = []
    for index, case in enumerate(CASES, start=1):
        expected = case["expected"]
        response = client.recall(agent_id=agent_id, query=case["query"], top_k=5)
        if expected:
            passed = any(
                all(keyword in memory.content for keyword in expected)
                for memory in response.memories
            )
            positive_total += 1
            positive_hits += int(passed)
        else:
            passed = not any(memory.score >= 0.30 for memory in response.memories)
            negative_total += 1
            negative_rejections += int(passed)
        details.append({
            "id": index,
            "kind": case["kind"],
            "query": case["query"],
            "passed": passed,
            "returned": [memory.content for memory in response.memories],
        })

    return {
        "version": "0.1.0",
        "positive_cases": positive_total,
        "recall@5": positive_hits / positive_total,
        "negative_cases": negative_total,
        "negative_rejection_rate": negative_rejections / negative_total,
        "details": details,
    }


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="memtraceai-eval-") as directory:
        settings = Settings(database_path=Path(directory) / "eval.db")
        client = MemoryClient(settings=settings)
        try:
            report = evaluate(client)
        finally:
            client.close()
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
