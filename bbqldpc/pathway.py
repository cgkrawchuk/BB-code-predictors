from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import joblib
import numpy as np
from scipy.special import expit, logit
from bbqldpc.models import BasePredictor
from bbqldpc.types import LerResult


@dataclass(frozen=True)
class PathwayPriors:
    fallback: float
    failureAfterFallback: float
    failureBpConverged: float
    ler: float

    def toDict(self) -> dict[str, float]:
        return {
            "fallback": self.fallback,
            "failureAfterFallback": self.failureAfterFallback,
            "failureBpConverged": self.failureBpConverged,
            "ler": self.ler,
        }


@dataclass(frozen=True)
class PathwayCounts:
    budget: int
    fallback: int
    failureAfterFallback: int
    failureBpConverged: int

    @classmethod
    def fromLerResult(cls, result: LerResult, budget: int | None = None) -> "PathwayCounts":
        if budget is None or result.arrays is None:
            return cls(result.trials, result.fallbackCount, result.failureAfterFallbackCount, result.failureBpConvergedCount)
        if budget <= 0 or budget > result.arrays["failure"].size:
            raise ValueError("budget must lie inside the stored outcome array")
        fallback = result.arrays["fallbackAny"].reshape(-1)[:budget]
        post = result.arrays["failureAfterFallback"].reshape(-1)[:budget]
        bp = result.arrays["failureBpConverged"].reshape(-1)[:budget]
        return cls(int(budget), int(fallback.sum()), int(post.sum()), int(bp.sum()))

    def validate(self) -> None:
        if not 0 <= self.failureAfterFallback <= self.fallback <= self.budget:
            raise ValueError("fallback pathway counts are inconsistent")
        if not 0 <= self.failureBpConverged <= self.budget - self.fallback:
            raise ValueError("BP-converged pathway counts are inconsistent")

    def toDict(self) -> dict[str, int]:
        return {
            "budget": self.budget,
            "fallback": self.fallback,
            "failureAfterFallback": self.failureAfterFallback,
            "failureBpConverged": self.failureBpConverged,
        }


def posteriorMean(prior: float, trials: int, events: int, concentration: float = 64.0) -> float:
    if not 0.0 <= prior <= 1.0:
        raise ValueError("prior must be a probability")
    if trials < 0 or not 0 <= events <= trials:
        raise ValueError("events must lie between zero and trials")
    return float((events + concentration * prior + 0.5) / (trials + concentration + 1.0))


def predictLerFromPathways(fallback, failureAfterFallback, failureBpConverged) -> float:
    return fallback * failureAfterFallback + (1.0 - fallback) * failureBpConverged


def updatePathwayPriors(priors: PathwayPriors, counts: PathwayCounts, concentration: float = 64.0) -> dict[str, float]:
    counts.validate()
    fallback = posteriorMean(priors.fallback, counts.budget, counts.fallback, concentration)
    failureAfterFallback = posteriorMean(priors.failureAfterFallback, counts.fallback, counts.failureAfterFallback, concentration)
    bpTrials = counts.budget - counts.fallback
    failureBpConverged = posteriorMean(priors.failureBpConverged, bpTrials, counts.failureBpConverged, concentration)
    ler = predictLerFromPathways(fallback, failureAfterFallback, failureBpConverged)
    return {
        "fallback": fallback,
        "failureAfterFallback": failureAfterFallback,
        "failureBpConverged": failureBpConverged,
        "ler": float(ler),
    }


class DpbrPredictor:
    modelNames = ("fallback", "failureAfterFallback", "failureBpConverged", "ler")

    def __init__(self, models: dict[str, BasePredictor | Any], concentration: float = 64.0, trainFeatures: str = "exact") -> None:
        missing = [name for name in self.modelNames if name not in models]
        if missing:
            raise ValueError(f"missing DPBR pathway models: {missing}")
        self.models = models
        self.concentration = float(concentration)
        self.trainFeatures = trainFeatures


    @classmethod
    def loadWithCard(cls, modelDirectory: Path, concentration: float | None = None) -> tuple["DpbrPredictor", dict]:
        return cls._load(modelDirectory, concentration)

    @classmethod
    def load(cls, modelDirectory: Path, concentration: float | None = None) -> "DpbrPredictor":
        return cls._load(modelDirectory, concentration)[0]

    @classmethod
    def _load(cls, modelDirectory: Path, concentration: float | None = None) -> tuple["DpbrPredictor", dict]:
        modelDirectory = Path(modelDirectory)
        cardPath = modelDirectory / "MODEL_CARD.json"
        card: dict[str, Any] = {}
        if cardPath.exists():
            import json
            card = json.loads(cardPath.read_text())
        fileNames = {
            "fallback": "f_prior_xgb.joblib",
            "failureAfterFallback": "q_prior_xgb.joblib",
            "failureBpConverged": "b_prior_xgb.joblib",
            "ler": "ler_prior_xgb.joblib",
        }
        models = {name: joblib.load(modelDirectory / fileName) for name, fileName in fileNames.items()}
        defaultConcentration = float(card.get("recommended", {}).get("prior_concentration", 64.0))
        return cls(
            models,
            concentration=defaultConcentration if concentration is None else concentration,
            trainFeatures=card.get("trainFeatures", "exact"),
        ), card

    def predictPriors(self, featureMatrix: np.ndarray) -> list[PathwayPriors]:
        featureMatrix = np.asarray(featureMatrix, dtype=float)
        predictions = {name: expit(np.asarray(model.predict(featureMatrix), dtype=float)) for name, model in self.models.items()}
        return [
            PathwayPriors(
                float(predictions["fallback"][index]),
                float(predictions["failureAfterFallback"][index]),
                float(predictions["failureBpConverged"][index]),
                float(predictions["ler"][index]),
            )
            for index in range(len(featureMatrix))
        ]

    def predictLerFromPathways(self, priors: list[PathwayPriors]) -> np.ndarray:
        return np.array([
            predictLerFromPathways(prior.fallback, prior.failureAfterFallback, prior.failureBpConverged)
            for prior in priors
        ])

    def update(self, priors: list[PathwayPriors], counts: list[PathwayCounts]) -> np.ndarray:
        if len(priors) != len(counts):
            raise ValueError("one pathway-count record is required per code")
        return np.asarray([updatePathwayPriors(prior, count, self.concentration)["ler"] for prior, count in zip(priors, counts)], dtype=float)


def smoothedPathwayTargets(results: list[LerResult]) -> dict[str, np.ndarray]:
    fallback = []
    post = []
    bp = []
    ler = []
    for result in results:
        counts = PathwayCounts.fromLerResult(result)
        counts.validate()
        fallback.append((counts.fallback + 0.5) / (counts.budget + 1.0))
        post.append((counts.failureAfterFallback + 0.5) / (counts.fallback + 1.0))
        bpTrials = counts.budget - counts.fallback
        bp.append((counts.failureBpConverged + 0.5) / (bpTrials + 1.0))
        ler.append((result.failures + 0.5) / (result.trials + 1.0))
    return {
        "fallback": logit(np.clip(fallback, 1e-8, 1.0 - 1e-8)),
        "failureAfterFallback": logit(np.clip(post, 1e-8, 1.0 - 1e-8)),
        "failureBpConverged": logit(np.clip(bp, 1e-8, 1.0 - 1e-8)),
        "ler": logit(np.clip(ler, 1e-8, 1.0 - 1e-8)),
    }
