from __future__ import annotations
import math

import numpy as np
from scipy.stats import rankdata, spearmanr
from bbqldpc.groups import invariantFactors
from bbqldpc.types import BuiltBbCode


def safeSpearman(target: np.ndarray, prediction: np.ndarray) -> float | None:
    if len(target) < 3 or np.std(target) == 0 or np.std(prediction) == 0:
        return None
    return float(spearmanr(target, prediction).statistic)


def topRecall(target: np.ndarray, prediction: np.ndarray, fraction: float = 0.1) -> float | None:
    if len(target) < 10:
        return None
    count = max(1, math.ceil(fraction * len(target)))
    trueTop = set(np.argsort(target)[:count])
    predictedTop = set(np.argsort(prediction)[:count])
    return len(trueTop & predictedTop) / count


def withinGroupRankTarget(target: np.ndarray, groups: np.ndarray) -> np.ndarray:
    output = np.zeros(len(target), dtype=float)
    for group in sorted(set(groups.tolist())):
        indices = np.flatnonzero(groups == group)
        ranks = rankdata(target[indices], method="average") - 1.0
        output[indices] = 0.0 if len(indices) == 1 else ranks / (len(indices) - 1.0)
    return output


def pairDirectionAccuracy(target: np.ndarray, prediction: np.ndarray, pairs: list[tuple[int, int]], practicalMargin: float = 0.005) -> float | None:
    resolved = [(left, right) for left, right in pairs if abs(target[right] - target[left]) >= practicalMargin]
    if not resolved:
        return None
    scores = []
    for left, right in resolved:
        trueDirection = np.sign(target[right] - target[left])
        predictedDirection = np.sign(prediction[right] - prediction[left])
        scores.append(0.5 if predictedDirection == 0 else float(predictedDirection == trueDirection))
    return float(np.mean(scores))


def abstractGroupKey(code: BuiltBbCode) -> str:
    firstFactor, secondFactor = invariantFactors(code.spec.ell, code.spec.m)
    return f"z{firstFactor}xz{secondFactor}"


def shapeGroupKey(code: BuiltBbCode, includeK: bool = False) -> str:
    key = f"{code.spec.ell}x{code.spec.m}"
    return f"{key}|k{code.k}" if includeK else key


def abstractGroupKKey(code: BuiltBbCode) -> str:
    return f"{abstractGroupKey(code)}|k{code.k}"


def leaveOneGroupOut(groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, str]]:
    folds = []
    for heldGroup in sorted(set(groups.tolist())):
        testIndices = np.flatnonzero(groups == heldGroup)
        trainIndices = np.flatnonzero(groups != heldGroup)
        folds.append((trainIndices, testIndices, str(heldGroup)))
    return folds


def pairedGapPosterior(leftFailure: np.ndarray, rightFailure: np.ndarray, practicalMargin: float = 0.01, draws: int = 100000, seed: int = 20260814) -> dict[str, float | list[float]]:
    left = np.asarray(leftFailure, dtype=np.uint8).reshape(-1)
    right = np.asarray(rightFailure, dtype=np.uint8).reshape(-1)
    if left.shape != right.shape:
        raise ValueError("paired outcomes must have the same shape")
    counts = np.asarray([
        np.sum((left == 0) & (right == 0)),
        np.sum((left == 1) & (right == 0)),
        np.sum((left == 0) & (right == 1)),
        np.sum((left == 1) & (right == 1)),
    ], dtype=float)
    randomGenerator = np.random.Generator(np.random.PCG64(seed))
    posterior = randomGenerator.dirichlet(counts + 0.5, size=draws)
    gaps = posterior[:, 2] - posterior[:, 1]
    return {
        "meanGap": float(np.mean(gaps)),
        "ci95": [float(value) for value in np.quantile(gaps, [0.025, 0.975])],
        "probabilityMeaningfulEffect": float(np.mean(np.abs(gaps) >= practicalMargin)),
        "probabilityRightWorse": float(np.mean(gaps > 0.0)),
    }
