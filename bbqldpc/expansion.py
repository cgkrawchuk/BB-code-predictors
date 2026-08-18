from __future__ import annotations

from collections.abc import Sequence
import numpy as np

from bbqldpc.types import BuiltBbCode


EXPANSION18_NAMES = tuple(
    f"{checkName}_{size}_{statistic}"
    for checkName in ("x", "z")
    for size in (2, 4, 8)
    for statistic in ("mean", "q10", "minimum")
)


def variableNeighbours(checkMatrix: np.ndarray) -> list[set[int]]:
    check = np.asarray(checkMatrix, dtype=np.uint8)
    neighbours = [set() for _ in range(check.shape[1])]
    for row in check:
        support = [int(index) for index in np.flatnonzero(row)]
        for left in support:
            neighbours[left].update(right for right in support if right != left)
    return neighbours


def deterministicConnectedSubsets(checkMatrix: np.ndarray, sizes: Sequence[int] = (2, 4, 8), samples: int = 48, seed: int = 20260814) -> dict[int, list[tuple[int, ...]]]:
    check = np.asarray(checkMatrix, dtype=np.uint8)
    neighbours = variableNeighbours(check)
    randomGenerator = np.random.Generator(np.random.PCG64(seed))
    output: dict[int, list[tuple[int, ...]]] = {int(size): [] for size in sizes}
    for size in sizes:
        seen: set[tuple[int, ...]] = set()
        anchors = [0, check.shape[1] // 2, *randomGenerator.integers(0, check.shape[1], size=max(samples * 3, 8)).tolist()]
        for anchor in anchors:
            chosen = {int(anchor)}
            frontier = set(neighbours[int(anchor)])
            while len(chosen) < size and frontier:
                ordered = sorted(frontier)
                vertex = ordered[int(randomGenerator.integers(0, len(ordered)))]
                chosen.add(vertex)
                frontier.update(neighbours[vertex])
                frontier.difference_update(chosen)
            if len(chosen) < size:
                remaining = [index for index in range(check.shape[1]) if index not in chosen]
                if len(remaining) < size - len(chosen):
                    continue
                chosen.update(map(int, randomGenerator.choice(remaining, size=size - len(chosen), replace=False)))
            support = tuple(sorted(chosen))
            if support not in seen:
                seen.add(support)
                output[int(size)].append(support)
            if len(output[int(size)]) >= samples:
                break
        if not output[int(size)]:
            output[int(size)] = [tuple(range(min(size, check.shape[1])))]
    return output


def expansionValues(checkMatrix: np.ndarray, supports: list[tuple[int, ...]]) -> np.ndarray:
    check = np.asarray(checkMatrix, dtype=np.uint8)
    meanDegree = max(float(np.mean(check.sum(axis=0))), 1.0)
    return np.asarray([
        float(np.any(check[:, support], axis=1).sum()) / max(meanDegree * len(support), 1.0)
        for support in supports
    ], dtype=float)


def extractExpansion18Features(code: BuiltBbCode, seed: int = 20260814) -> np.ndarray:
    features: list[float] = []
    for checkIndex, check in enumerate((code.hx, code.hz)):
        subsets = deterministicConnectedSubsets(check, seed=seed + 1009 * checkIndex)
        for size in (2, 4, 8):
            values = expansionValues(check, subsets[size])
            features.extend([float(values.mean()), float(np.quantile(values, 0.10)), float(values.min())])
    output = np.asarray(features, dtype=np.float32)
    if output.shape != (18,) or not np.isfinite(output).all():
        raise RuntimeError(f"bad expansion feature block: {output.shape}")
    return output
