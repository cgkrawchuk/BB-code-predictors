from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
import json
import hashlib

import numpy as np

Point = tuple[int, int]
Support = tuple[Point, ...]
Automorphism = tuple[Point, Point]


@dataclass(frozen=True)
class BbCodeSpec:
    ell: int
    m: int
    aSupport: Support
    bSupport: Support
    name: str | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return self.ell, self.m

    @property
    def n(self) -> int:
        return 2 * self.ell * self.m

    @classmethod
    def fromDict(cls, row: dict[str, Any]) -> "BbCodeSpec":
        shape = row.get("shape", [row.get("ell"), row.get("m")])
        return cls(int(shape[0]), int(shape[1]), tuple(tuple(map(int, point)) for point in row["a"]), tuple(tuple(map(int, point)) for point in row["b"]), row.get("name"))

    def toDict(self) -> dict[str, Any]:
        return {"shape": [self.ell, self.m], "a": [list(point) for point in self.aSupport], "b": [list(point) for point in self.bSupport], "name": self.name}


@dataclass
class BuiltBbCode:
    spec: BbCodeSpec
    hx: np.ndarray
    hz: np.ndarray
    k: int
    codeId: str
    canonicalPair: tuple[Support, Support]

    @property
    def n(self) -> int:
        return self.spec.n

    def toDict(self, includeMatrices: bool = False) -> dict[str, Any]:
        row = self.spec.toDict() | {"n": self.n, "k": self.k, "codeId": self.codeId, "canonicalPair": [[list(point) for point in support] for support in self.canonicalPair]}
        if includeMatrices:
            row["hx"] = self.hx.tolist()
            row["hz"] = self.hz.tolist()
        return row


@dataclass
class FeatureBundle:
    exactFeatures: np.ndarray
    crossSummaryFeatures: np.ndarray
    crossTokens: np.ndarray
    dpbrFeatures: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)
    dpbrFeatures: np.ndarray | None = None

    def fixedBlocks(self) -> dict[str, np.ndarray]:
        blocks = {"exact": self.exactFeatures, "crossSummary": self.crossSummaryFeatures}
        if self.dpbrFeatures is not None:
            blocks["dpbr"] = self.dpbrFeatures
        return blocks


@dataclass(frozen=True)
class DecoderConfig:
    physicalErrorRate: float = 0.07
    maxIterations: int = 50
    lsdOrder: int = 0
    trialsPerPolicy: int = 1024
    policyCount: int = 4
    seed: int = 20260814
    independentPolicyStreams: bool = True

    def digest(self, length:int = 20) -> str:
        payload = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()[:length]


@dataclass
class LerResult:
    failures: int
    trials: int
    ler: float
    fallbackCount: int
    failureAfterFallbackCount: int
    failureBpConvergedCount: int
    syndromeInconsistencies: int
    policyResults: list[dict[str, Any]]
    arrays: dict[str, np.ndarray] | None = None

    def toDict(self) -> dict[str, Any]:
        return {
            "failures": self.failures,
            "trials": self.trials,
            "ler": self.ler,
            "fallbackCount": self.fallbackCount,
            "failureAfterFallbackCount": self.failureAfterFallbackCount,
            "failureBpConvergedCount": self.failureBpConvergedCount,
            "syndromeInconsistencies": self.syndromeInconsistencies,
            "policyResults": self.policyResults,
            "arrays": {
                k: v.tolist()
                for k, v in self.arrays.items()
            },
        }


@dataclass(frozen=True)
class DatasetConfig:
    shapes: tuple[tuple[int, int], ...]
    candidatesPerShape: int
    supportWeight: int = 3
    allowedK: tuple[int, ...] = (4, 8, 12, 16)
    seed: int = 20260814
    includeLer: bool = False
    decoderConfig: DecoderConfig = DecoderConfig()
    wheelPath: Path | None = None
