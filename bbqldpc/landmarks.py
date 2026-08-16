from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import MiniBatchKMeans


@dataclass
class LandmarkTransform:
    mean: np.ndarray
    standardDeviation: np.ndarray
    centres: np.ndarray
    bandwidth: float

    @classmethod
    def fit(cls, tokenSets: list[np.ndarray], centreCount: int = 24, seed: int = 20260816) -> "LandmarkTransform":
        tokenPool = np.concatenate(tokenSets, axis=0).astype(float)
        mean = tokenPool.mean(axis=0)
        standardDeviation = tokenPool.std(axis=0)
        standardDeviation[standardDeviation < 1e-6] = 1.0
        normalised = (tokenPool - mean) / standardDeviation
        clusterer = MiniBatchKMeans(n_clusters=min(centreCount, len(normalised)), random_state=seed, batch_size=1024, n_init=10, max_iter=200).fit(normalised)
        centres = clusterer.cluster_centers_
        nearest = np.sqrt(np.min(((normalised[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2), axis=1))
        positiveNearest = nearest[nearest > 1e-8]
        bandwidth = float(np.median(positiveNearest)) if positiveNearest.size else 1.0
        if not np.isfinite(bandwidth) or bandwidth < 0.1:
            bandwidth = 1.0
        return cls(mean, standardDeviation, centres, bandwidth)

    def transform(self, tokenSets: list[np.ndarray]) -> np.ndarray:
        output = []
        for tokens in tokenSets:
            normalised = (tokens - self.mean) / self.standardDeviation
            squaredDistances = ((normalised[:, None, :] - self.centres[None, :, :]) ** 2).sum(axis=2)
            output.append(np.exp(-squaredDistances / (2 * self.bandwidth ** 2)).mean(axis=0))
        return np.asarray(output, dtype=np.float32)

    def save(self, path: str) -> None:
        np.savez_compressed(path, mean=self.mean, standardDeviation=self.standardDeviation, centres=self.centres, bandwidth=np.asarray([self.bandwidth]))

    @classmethod
    def load(cls, path: str) -> "LandmarkTransform":
        values = np.load(path)
        mean = values["mean"]
        standardDeviation = values["standardDeviation"] if "standardDeviation" in values else values["std"]
        centres = values["centres"] if "centres" in values else values["centers"]
        return cls(mean, standardDeviation, centres, float(values["bandwidth"][0]))
