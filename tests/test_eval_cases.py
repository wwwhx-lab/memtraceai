from collections import Counter

from memtraceai.eval.cases import CASES


def test_chinese_eval_set_size_and_coverage() -> None:
    assert 20 <= len(CASES) <= 30
    positive = [case for case in CASES if case["expected"]]
    negative = [case for case in CASES if not case["expected"]]
    counts = Counter(case["kind"] for case in positive)
    assert len(positive) == 24
    assert len(negative) == 3
    assert counts == {"FACT": 8, "PREFERENCE": 8, "EVENT": 8}
    assert all(case["turns"] and case["query"] for case in positive)
    assert all(not case["turns"] and case["query"] for case in negative)
