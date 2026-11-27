from __future__ import annotations
import math

from collections import Counter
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
        ranks = rankdata(target[groups == group], method="average") - 1.0
        output[indices] = 0.0 if len(indices) == 1 else ranks / (len(indices) - 1.0)
    return output

def withinGroupTopRelevance(rankings: np.ndarray, groups: np.ndarray, n: int = 3) -> np.ndarray:
    groupCounts = Counter(groups)
    relevance = (1 - rankings) * [groupCounts[g] for g in groups]
    relevance = n + relevance.clip(0, -n)
    return relevance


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


def meanWithinGroupSpearman(target: np.ndarray, prediction: np.ndarray, groups: np.ndarray) -> float:
    values = []
    targetValues = np.asarray(target, dtype=float)
    predictionValues = np.asarray(prediction, dtype=float)
    groupValues = np.asarray(groups)
    for group in dict.fromkeys(groupValues.tolist()):
        indices = np.flatnonzero(groupValues == group)
        score = safeSpearman(targetValues[indices], predictionValues[indices])
        if score is not None:
            values.append(score)
    return float(np.mean(values)) if values else float("nan")


def bestSelectionMetrics(target: np.ndarray, score: np.ndarray, groups: np.ndarray) -> dict[str, float | int]:
    targetValues = np.asarray(target, dtype=float)
    scoreValues = np.asarray(score, dtype=float)
    groupValues = np.asarray(groups)

    # MSE and R2
    mse = np.mean(np.square(targetValues - scoreValues))
    ssRes = np.sum(np.square(targetValues - scoreValues))
    ssTot = np.sum(np.square(targetValues - np.mean(targetValues)))
    r2 = 1 - ssRes / ssTot if ssTot > 0 else 'nan'

    hits = 0
    topThree = 0
    regrets: list[float] = []
    baseRegrets: list[float] = []
    baseHits: list[float] = []
    sureness: list[float] = []
    hits: list[bool] = []
    groupSizes: list[int] = []
    for group in dict.fromkeys(groupValues.tolist()):
        indices = np.flatnonzero(groupValues == group)
        groupSizes.append(len(indices))
        order = indices[np.argsort(scoreValues[indices], kind="stable")]
        best = float(targetValues[indices].min())
        bestIndices = set(indices[np.flatnonzero(targetValues[indices] == best)].tolist())
        hits.append(int(order[0]) in bestIndices)
        baseHits.append(int(sum(targetValues[indices] == best)))
        topThree += int(any(int(index) in bestIndices for index in order[:3]))
        regret = float(targetValues[order[0]] - best)
        regrets.append(regret)
        baseRegrets.append(float(np.mean(targetValues[indices] - best)))
        sureness.append(
            float(scoreValues[order[0]] - scoreValues[order[1]])
            if regret == 0 else regret
        )
    return {
        "baseHits": float(np.mean(baseHits)),
        "baseRegret": float(np.mean(baseRegrets)),
        "groups": len(regrets),
        "groupSize": np.mean(groupSizes).item(),
        "bestHits": sum(hits),
        "topThreeHits": topThree,
        "meanRegret": float(np.mean(regrets)) if regrets else float("nan"),
        "varRegret": float(np.var(regrets)) if regrets else float("nan"),
        "maximumRegret": float(np.max(regrets)) if regrets else float("nan"),
        "meanSureness": float(np.mean(sureness)) if sureness else float("nan"),
        "meanSurenessWhenCorrect": float(np.mean(np.array(sureness) - np.array(regrets))) if sureness and regrets else float("nan"),
        "varSurenessWhenCorrect": float(np.var(np.array(sureness) - np.array(regrets))) if sureness and regrets else float("nan"),
        "maxSureness": float(np.max(sureness)) if sureness else float("nan"),
        "minSureness": float(np.min(sureness)) if sureness else float("nan"),
        "regretAbove0.01": int(np.sum(np.asarray(regrets) > 0.01)),
        "MSE": mse,
        "R2": r2,
        "fullRegret": regrets,
        "fullSureness": sureness,
        "fullCorrectHit": hits,
    }
