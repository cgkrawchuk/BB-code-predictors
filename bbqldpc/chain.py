from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from bbqldpc.distance import quotientBasis
from bbqldpc.types import BuiltBbCode


CHAIN_SEED = 2026081807
CHAIN_CHANNELS = 16
CHAIN_ROUNDS = 4


@dataclass(frozen=True)
class ChainRelation:
    source: str
    destination: str
    matrix: sparse.csr_matrix
    degreeFeatures: np.ndarray


@dataclass(frozen=True)
class ChainView:
    name: str
    types: tuple[str, ...]
    sizes: dict[str, int]
    relations: tuple[ChainRelation, ...]


def _stableSeed(text: str) -> int:
    digest = hashlib.sha256(text.encode()).digest()
    return (int.from_bytes(digest[:8], "little") + CHAIN_SEED) % (2 ** 32 - 1)


def _normalise(matrix: np.ndarray) -> tuple[sparse.csr_matrix, np.ndarray]:
    values = sparse.csr_matrix(np.asarray(matrix, dtype=np.float32))
    destinationDegree = np.asarray(values.sum(axis=1)).ravel().astype(float)
    sourceDegree = np.asarray(values.sum(axis=0)).ravel().astype(float)
    left = np.zeros_like(destinationDegree)
    right = np.zeros_like(sourceDegree)
    left[destinationDegree > 0] = 1.0 / np.sqrt(destinationDegree[destinationDegree > 0])
    right[sourceDegree > 0] = 1.0 / np.sqrt(sourceDegree[sourceDegree > 0])
    normalised = sparse.diags(left) @ values @ sparse.diags(right)
    statistics = np.asarray([
        destinationDegree.mean() if destinationDegree.size else 0.0,
        destinationDegree.std() if destinationDegree.size else 0.0,
        destinationDegree.min() if destinationDegree.size else 0.0,
        destinationDegree.max() if destinationDegree.size else 0.0,
        sourceDegree.mean() if sourceDegree.size else 0.0,
        sourceDegree.std() if sourceDegree.size else 0.0,
        sourceDegree.min() if sourceDegree.size else 0.0,
        sourceDegree.max() if sourceDegree.size else 0.0,
        float(values.nnz),
    ], dtype=np.float32)
    return normalised.tocsr(), statistics


def _relation(source: str, destination: str, matrix: np.ndarray) -> ChainRelation:
    normalised, statistics = _normalise(matrix)
    return ChainRelation(source, destination, normalised, statistics)


def buildThreeChainViews(code: BuiltBbCode) -> tuple[ChainView, ChainView, ChainView]:
    _, logicalX = quotientBasis(code.hz, code.hx)
    _, logicalZ = quotientBasis(code.hx, code.hz)
    chain = ChainView(
        "chain", ("x", "q", "z"),
        {"x": code.hx.shape[0], "q": code.n, "z": code.hz.shape[0]},
        (_relation("q", "x", code.hx), _relation("x", "q", code.hx.T), _relation("q", "z", code.hz), _relation("z", "q", code.hz.T)),
    )
    homology = ChainView(
        "homology", ("x", "q", "lx"),
        {"x": code.hx.shape[0], "q": code.n, "lx": logicalX.shape[0]},
        (_relation("q", "x", code.hx), _relation("x", "q", code.hx.T), _relation("q", "lx", logicalX), _relation("lx", "q", logicalX.T)),
    )
    cohomology = ChainView(
        "cohomology", ("z", "q", "lz"),
        {"z": code.hz.shape[0], "q": code.n, "lz": logicalZ.shape[0]},
        (_relation("q", "z", code.hz), _relation("z", "q", code.hz.T), _relation("q", "lz", logicalZ), _relation("lz", "q", logicalZ.T)),
    )
    return chain, homology, cohomology


def _randomMatrix(randomGenerator: np.random.Generator, scale: float) -> np.ndarray:
    orthogonal, _ = np.linalg.qr(randomGenerator.normal(size=(CHAIN_CHANNELS, CHAIN_CHANNELS)))
    return (scale * orthogonal).astype(np.float32)


def _pool(values: np.ndarray) -> np.ndarray:
    if values.shape[0] == 0:
        return np.zeros(7 * CHAIN_CHANNELS, dtype=np.float32)
    return np.concatenate([
        values.mean(axis=0), values.std(axis=0), values.min(axis=0), values.max(axis=0),
        np.quantile(values, 0.25, axis=0), np.quantile(values, 0.50, axis=0), np.quantile(values, 0.75, axis=0),
    ]).astype(np.float32)


def extractChainViewFeatures(view: ChainView) -> np.ndarray:
    randomGenerator = np.random.Generator(np.random.PCG64(_stableSeed(view.name)))
    tokens = {name: randomGenerator.normal(size=CHAIN_CHANNELS).astype(np.float32) / math.sqrt(CHAIN_CHANNELS) for name in view.types}
    states = {name: np.repeat(tokens[name][None, :], view.sizes[name], axis=0) for name in view.types}
    selfMaps = [{name: _randomMatrix(randomGenerator, 0.55) for name in view.types} for _ in range(CHAIN_ROUNDS)]
    relationMaps = [{(relation.source, relation.destination): _randomMatrix(randomGenerator, 0.75) for relation in view.relations} for _ in range(CHAIN_ROUNDS)]
    features: list[np.ndarray] = []
    for name in view.types:
        size = float(view.sizes[name])
        features.append(np.asarray([math.log1p(size), math.sqrt(size), size], dtype=np.float32))
    features.extend(np.log1p(relation.degreeFeatures) for relation in view.relations)
    features.extend(_pool(states[name]) for name in view.types)
    for layer in range(CHAIN_ROUNDS):
        incoming = {name: states[name] @ selfMaps[layer][name] for name in view.types}
        counts = {name: 1 for name in view.types}
        for relation in view.relations:
            message = relation.matrix @ states[relation.source]
            incoming[relation.destination] += message @ relationMaps[layer][(relation.source, relation.destination)]
            counts[relation.destination] += 1
        states = {name: np.tanh(incoming[name] / math.sqrt(counts[name]) + 0.30 * states[name]).astype(np.float32) for name in view.types}
        features.extend(_pool(states[name]) for name in view.types)
    return np.concatenate(features).astype(np.float32)


def extractThreeViewChainFeatures(code: BuiltBbCode) -> np.ndarray:
    return np.concatenate([extractChainViewFeatures(view) for view in buildThreeChainViews(code)]).astype(np.float32)


class ThreeViewChainGpPredictor:
    def __init__(self, seed: int = CHAIN_SEED, components: int = 24) -> None:
        self.seed = int(seed)
        self.components = int(components)
        self.scaler: StandardScaler | None = None
        self.pca: PCA | None = None
        self.meanModel: Ridge | None = None
        self.gp: GaussianProcessRegressor | None = None

    def fit(self, featureMatrix: np.ndarray, target: np.ndarray) -> "ThreeViewChainGpPredictor":
        features = np.asarray(featureMatrix, dtype=float)
        logTarget = np.log(np.clip(np.asarray(target, dtype=float), 1e-12, None))
        self.scaler = StandardScaler().fit(features)
        standard = self.scaler.transform(features)
        components = min(self.components, len(features) - 1, standard.shape[1])
        self.pca = PCA(n_components=components, svd_solver="randomized", random_state=self.seed).fit(standard)
        compressed = self.pca.transform(standard)
        self.meanModel = Ridge(alpha=1.0).fit(compressed, logTarget)
        residual = logTarget - self.meanModel.predict(compressed)
        amplitude = max(float(np.var(residual)), 1e-4)
        kernel = ConstantKernel(amplitude, constant_value_bounds="fixed") * Matern(length_scale=1.0, length_scale_bounds="fixed", nu=2.5) + WhiteKernel(0.01, noise_level_bounds="fixed")
        self.gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=False, optimizer=None, random_state=self.seed).fit(compressed, residual)
        return self

    def predictLogMeanStd(self, featureMatrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.scaler is None or self.pca is None or self.meanModel is None or self.gp is None:
            raise RuntimeError("predictor has not been fitted")
        compressed = self.pca.transform(self.scaler.transform(np.asarray(featureMatrix, dtype=float)))
        residual, standardDeviation = self.gp.predict(compressed, return_std=True)
        return self.meanModel.predict(compressed) + residual, np.asarray(standardDeviation, dtype=float)

    def predict(self, featureMatrix: np.ndarray) -> np.ndarray:
        mean, _ = self.predictLogMeanStd(featureMatrix)
        return np.exp(mean)


def probabilityOfBest(logMean: np.ndarray, logStandardDeviation: np.ndarray, groups: np.ndarray, draws: int = 20000, seed: int = 20260814) -> np.ndarray:
    mean = np.asarray(logMean, dtype=float)
    standardDeviation = np.asarray(logStandardDeviation, dtype=float)
    groupValues = np.asarray(groups)
    if mean.shape != standardDeviation.shape or mean.shape != groupValues.shape:
        raise ValueError("mean, standard deviation and groups must have one entry per code")
    randomGenerator = np.random.Generator(np.random.PCG64(seed))
    output = np.zeros(len(mean), dtype=float)
    for group in dict.fromkeys(groupValues.tolist()):
        indices = np.flatnonzero(groupValues == group)
        samples = randomGenerator.normal(mean[indices], np.maximum(standardDeviation[indices], 1e-8), size=(draws, len(indices)))
        winners = np.argmin(samples, axis=1)
        output[indices] = np.bincount(winners, minlength=len(indices)) / draws
    return output
