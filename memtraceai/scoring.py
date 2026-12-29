import math
from datetime import datetime

import numpy as np

from .llm import Vector


def cosine_similarity(left: Vector, right: Vector) -> float:
    if left.shape != right.shape or left.size == 0:
        return 0.0
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0:
        return 0.0
    return float(np.dot(left, right) / denominator)


def cosine_similarities(
    query: Vector,
    vectors: np.ndarray,
    vectors_normalized: bool = False,
) -> np.ndarray:
    if vectors.ndim != 2 or vectors.shape[1] != query.shape[0]:
        return np.zeros(vectors.shape[0], dtype=np.float32)
    query_norm = np.linalg.norm(query)
    if query_norm == 0:
        return np.zeros(len(vectors), dtype=np.float32)
    if vectors_normalized:
        return (vectors @ query) / query_norm
    denominators = np.linalg.norm(vectors, axis=1) * query_norm
    dots = vectors @ query
    return np.divide(
        dots,
        denominators,
        out=np.zeros(len(vectors), dtype=np.float32),
        where=denominators != 0,
    )


def memory_score(
    cosine: float,
    importance: float,
    reference_time: datetime,
    now: datetime,
    half_life_days: float = 30.0,
    use_semantic: bool = True,
    use_importance: bool = True,
    use_decay: bool = True,
) -> float:
    semantic = cosine if use_semantic else 1.0
    importance_weight = 0.5 + 0.05 * importance if use_importance else 1.0
    age_days = max(0.0, (now - reference_time).total_seconds() / 86400)
    decay = 0.5 ** (age_days / half_life_days) if use_decay else 1.0
    return semantic * importance_weight * decay


def estimate_tokens(text: str) -> int:
    units = sum(1.0 if ord(char) > 127 else 0.25 for char in text)
    return max(1, math.ceil(units))


def fit_token_budget(contents: list[str], max_tokens: int) -> tuple[int, int]:
    total_tokens = 0
    count = 0
    for content in contents:
        tokens = estimate_tokens(content)
        if count > 0 and total_tokens + tokens > max_tokens:
            break
        total_tokens += tokens
        count += 1
    return count, total_tokens
