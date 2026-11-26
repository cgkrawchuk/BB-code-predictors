from __future__ import annotations

import numpy as np

from bbqldpc.types import BuiltBbCode


def combinedKd2OverN(k: int | np.ndarray, distance: int | float | np.ndarray | None, n: int | np.ndarray) -> np.ndarray:
    if distance is None:
        return np.full(np.broadcast_shapes(np.shape(k), np.shape(n)), np.nan, dtype=float)
    return np.asarray(k, dtype=float) * np.square(np.asarray(distance, dtype=float)) / np.asarray(n, dtype=float)


def symmetricPairFeatures(leftFeatures: np.ndarray, rightFeatures: np.ndarray) -> np.ndarray:
    left = np.asarray(leftFeatures, dtype=float)
    right = np.asarray(rightFeatures, dtype=float)
    if left.shape != right.shape:
        raise ValueError("left and right feature arrays must have the same shape")
    return np.concatenate([np.abs(left - right), np.minimum(left, right), np.maximum(left, right)], axis=-1).astype(np.float32)


class ExactPairXgboostDiscriminator:
    def __init__(self, seed: int = 20260814) -> None:
        from xgboost import XGBClassifier
        self.model = XGBClassifier(
            objective="binary:logistic",
            n_estimators=250,
            max_depth=2,
            learning_rate=0.025,
            min_child_weight=4,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_lambda=15.0,
            reg_alpha=0.05,
            random_state=seed,
            n_jobs=1,
            tree_method="hist",
        )

    def fit(self, leftFeatures: np.ndarray, rightFeatures: np.ndarray, distinct: np.ndarray) -> "ExactPairXgboostDiscriminator":
        self.model.fit(symmetricPairFeatures(leftFeatures, rightFeatures), np.asarray(distinct, dtype=np.uint8))
        return self

    def predictProbability(self, leftFeatures: np.ndarray, rightFeatures: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_proba(symmetricPairFeatures(leftFeatures, rightFeatures))[:, 1], dtype=float)

    def predict(self, leftFeatures: np.ndarray, rightFeatures: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return self.predictProbability(leftFeatures, rightFeatures) >= threshold


def embeddingDistance(leftEmbedding: np.ndarray, rightEmbedding: np.ndarray) -> np.ndarray:
    left = np.asarray(leftEmbedding, dtype=float)
    right = np.asarray(rightEmbedding, dtype=float)
    if left.shape != right.shape:
        raise ValueError("left and right embeddings must have the same shape")
    dimensions = left.shape[-1] if left.ndim else 1
    return np.linalg.norm(left - right, axis=-1) / np.sqrt(max(dimensions, 1))


def chainEmbeddingDistance(leftCode: BuiltBbCode, rightCode: BuiltBbCode) -> float:
    from bbqldpc.chain import extractThreeViewChainFeatures
    return float(embeddingDistance(extractThreeViewChainFeatures(leftCode), extractThreeViewChainFeatures(rightCode)))


def overlapGraph(code: BuiltBbCode) -> tuple[np.ndarray, np.ndarray]:
    overlap = code.hx.astype(np.int16) @ code.hz.astype(np.int16).T
    checkCount = overlap.shape[0]
    adjacency = np.zeros((2 * checkCount, 2 * checkCount), dtype=np.int16)
    adjacency[:checkCount, checkCount:] = overlap
    adjacency[checkCount:, :checkCount] = overlap.T
    types = np.concatenate([np.zeros(checkCount, dtype=np.int8), np.ones(checkCount, dtype=np.int8)])
    return adjacency, types


def _histogramsMatch(colours: np.ndarray, graphSize: int) -> bool:
    length = int(colours.max()) + 1
    left = np.bincount(colours[:graphSize, :graphSize].ravel(), minlength=length)
    right = np.bincount(colours[graphSize:, graphSize:].ravel(), minlength=length)
    return bool(np.array_equal(left, right))


def xzOverlap2WlSeparates(leftCode: BuiltBbCode, rightCode: BuiltBbCode, rounds: int = 1) -> bool:
    leftAdjacency, leftTypes = overlapGraph(leftCode)
    rightAdjacency, rightTypes = overlapGraph(rightCode)
    if leftAdjacency.shape != rightAdjacency.shape:
        return True
    graphSize = leftAdjacency.shape[0]
    totalSize = 2 * graphSize
    adjacency = np.zeros((totalSize, totalSize), dtype=np.int16)
    adjacency[:graphSize, :graphSize] = leftAdjacency
    adjacency[graphSize:, graphSize:] = rightAdjacency
    types = np.concatenate([leftTypes, rightTypes])
    signatures = [
        (int(types[left]), int(types[right]), int(left == right), int(adjacency[left, right]))
        for left in range(totalSize)
        for right in range(totalSize)
    ]
    palette = {signature: index for index, signature in enumerate(sorted(set(signatures)))}
    colours = np.asarray([palette[signature] for signature in signatures], dtype=np.int32).reshape(totalSize, totalSize)
    if not _histogramsMatch(colours, graphSize):
        return True
    for _ in range(rounds):
        multiplier = int(colours.max()) + 1
        refined: list[tuple[int, ...]] = []
        for left in range(totalSize):
            first = colours[left, :].astype(np.int64)
            for right in range(totalSize):
                multiset = np.sort(first * multiplier + colours[:, right].astype(np.int64))
                refined.append((int(colours[left, right]), *map(int, multiset)))
        palette = {signature: index for index, signature in enumerate(sorted(set(refined)))}
        colours = np.asarray([palette[signature] for signature in refined], dtype=np.int32).reshape(totalSize, totalSize)
        if not _histogramsMatch(colours, graphSize):
            return True
    return False


# Make sure all graphs start from compatible colour assignments
# Each entry is the shared palette for that round
cachedPalettes = [
    {
        (tl, tr, eq, adj): tl + 2*tr + 4*eq + 8*adj
        for tl in [0, 1]
        for tr in [0, 1]
        for eq in [0, 1]
        # A hopefully very mild assumption that the adj matrix will have weight at most 10.
        # This should be bounded by check weight
        for adj in range(10)
    }
]

def individualHistogramsMatch(leftColours: np.ndarray, rightColours: np.ndarray) -> bool:
    length = int(max(leftColours.max(), rightColours.max())) + 1
    leftColours = leftColours.astype(int)
    rightColours = rightColours.astype(int)
    left = np.bincount(leftColours.ravel(), minlength=length)
    right = np.bincount(rightColours.ravel(), minlength=length)
    return bool(np.array_equal(left, right))


def getXzWl2Histogram(code: BuiltBbCode, rounds: int = 1) -> np.ndarray:
    adjacency, nodeTypes = overlapGraph(code)
    graphSize = adjacency.shape[0]

    signatures = [
        (int(nodeTypes[left]), int(nodeTypes[right]), int(left == right), int(adjacency[left, right]))
        for left in range(graphSize)
        for right in range(graphSize)
    ]    
    colours = np.asarray([cachedPalettes[0][signature] for signature in signatures], dtype=np.int32).reshape(graphSize, graphSize)

    for round in range(rounds):
        # TODO: this is dodgy for more than 1 round as round 1 length depends on all the codes in the batch
        multiplier = int(max(cachedPalettes[round].values())) + 1
        refined: list[tuple[int, ...]] = []
        for left in range(graphSize):
            first = colours[left, :].astype(np.int64)
            for right in range(graphSize):
                multiset = np.sort(first * multiplier + colours[:, right].astype(np.int64))
                refined.append((int(colours[left, right]), *map(int, multiset)))

        for signature in sorted(set(refined)):
            while len(cachedPalettes) <= round+1:
                cachedPalettes.append({})
            if signature not in cachedPalettes[round+1]:
                cachedPalettes[round+1][signature] = len(cachedPalettes[round+1])
        
        colours = np.asarray([cachedPalettes[round+1][signature] for signature in refined], dtype=np.int32).reshape(graphSize, graphSize)

    return colours.reshape(-1)
