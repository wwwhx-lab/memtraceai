from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from memtraceai.scoring import (
    cosine_similarities,
    cosine_similarity,
    estimate_tokens,
    fit_token_budget,
    memory_score,
)


def test_cosine_similarity() -> None:
    left = np.asarray([1, 0], dtype=np.float32)
    right = np.asarray([1, 0], dtype=np.float32)
    orthogonal = np.asarray([0, 1], dtype=np.float32)
    zero = np.asarray([0, 0], dtype=np.float32)
    assert cosine_similarity(left, right) == pytest.approx(1.0)
    assert cosine_similarity(left, orthogonal) == pytest.approx(0.0)
    assert cosine_similarity(left, zero) == 0.0
    assert cosine_similarity(left, np.asarray([1], dtype=np.float32)) == 0.0


def test_batch_cosine_matches_single_calculation() -> None:
    query = np.asarray([1, 0], dtype=np.float32)
    vectors = np.asarray([[1, 0], [0, 1], [0, 0]], dtype=np.float32)
    scores = cosine_similarities(query, vectors)
    assert scores == pytest.approx([1.0, 0.0, 0.0])
    normalized = cosine_similarities(query, vectors, vectors_normalized=True)
    assert normalized == pytest.approx([1.0, 0.0, 0.0])


def test_memory_score_formula_and_switches() -> None:
    now = datetime.now(timezone.utc)
    reference = now - timedelta(days=15)
    expected = 0.8 * (0.5 + 0.05 * 8) * 0.5 ** (15 / 30)
    score = memory_score(0.8, 8, reference, now)
    assert score == pytest.approx(expected)
    assert memory_score(0.8, 8, reference, now, use_semantic=False) == pytest.approx(
        (0.5 + 0.05 * 8) * 0.5 ** (15 / 30)
    )
    assert memory_score(0.8, 8, reference, now, use_importance=False) == pytest.approx(
        0.8 * 0.5 ** (15 / 30)
    )
    assert memory_score(0.8, 8, reference, now, use_decay=False) == pytest.approx(
        0.8 * (0.5 + 0.05 * 8)
    )
    assert memory_score(
        0.8,
        8,
        reference,
        now,
        use_semantic=False,
        use_importance=False,
        use_decay=False,
    ) == 1.0


def test_memory_score_half_life_and_future_time() -> None:
    now = datetime.now(timezone.utc)
    old = now - timedelta(days=30)
    future = now + timedelta(days=1)
    assert memory_score(1, 10, old, now, use_importance=False) == pytest.approx(0.5)
    assert memory_score(1, 10, future, now, use_importance=False) == 1.0


def test_token_estimation_and_budget() -> None:
    assert estimate_tokens("北京京") == 3
    assert estimate_tokens("abcd") == 1
    assert fit_token_budget([], 10) == (0, 0)
    assert fit_token_budget(["abcdefgh", "ijkl"], 3) == (2, 3)
    assert fit_token_budget(["abcdefgh", "ijkl"], 1) == (1, 2)


def test_first_memory_is_returned_even_over_budget() -> None:
    contents = ["一条明显超过预算的中文记忆", "第二条"]
    count, total = fit_token_budget(contents, 2)
    assert count == 1
    assert total == estimate_tokens(contents[0])
    assert total > 2
