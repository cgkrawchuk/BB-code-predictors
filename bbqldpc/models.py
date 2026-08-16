from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
import joblib
import numpy as np
from scipy.stats import rankdata
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from bbqldpc.types import FeatureBundle


class BasePredictor(ABC):
    @abstractmethod
    def fit(self, featureMatrix: np.ndarray, target: np.ndarray, groups: np.ndarray | None = None) -> "BasePredictor":
        raise NotImplementedError

    @abstractmethod
    def predict(self, featureMatrix: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "BasePredictor":
        model = joblib.load(path)
        if not isinstance(model, BasePredictor):
            raise TypeError("saved object is not a predictor")
        return model


FeatureTransform = Callable[[list[FeatureBundle]], np.ndarray]


def fixedFeatureTransform(featureNames: tuple[str, ...] | list[str]) -> FeatureTransform:
    def transform(bundles: list[FeatureBundle]) -> np.ndarray:
        rows = []
        for bundle in bundles:
            blocks = bundle.fixedBlocks()
            rows.append(np.concatenate([blocks[name] for name in featureNames]))
        return np.stack(rows)
    return transform


class FeatureModel:
    def __init__(self, predictor: BasePredictor, featureTransform: FeatureTransform) -> None:
        self.predictor = predictor
        self.featureTransform = featureTransform

    def fit(self, bundles: list[FeatureBundle], target: np.ndarray, groups: np.ndarray | None = None) -> "FeatureModel":
        self.predictor.fit(self.featureTransform(bundles), target, groups)
        return self

    def predict(self, bundles: list[FeatureBundle]) -> np.ndarray:
        return self.predictor.predict(self.featureTransform(bundles))


def withinGroupRanks(scores: np.ndarray, groups: np.ndarray) -> np.ndarray:
    output = np.zeros(len(scores), dtype=float)
    for group in sorted(set(groups.tolist())):
        indices = np.flatnonzero(groups == group)
        ranks = rankdata(scores[indices], method="average") - 1.0
        output[indices] = 0.0 if len(indices) == 1 else ranks / (len(indices) - 1.0)
    return output


def blendRanks(scoreBlocks: list[np.ndarray], groups: np.ndarray, weights: list[float] | None = None) -> np.ndarray:
    if not scoreBlocks:
        raise ValueError("at least one score block is required")
    weights = weights or [1.0 / len(scoreBlocks)] * len(scoreBlocks)
    if len(weights) != len(scoreBlocks) or not np.isclose(sum(weights), 1.0):
        raise ValueError("rank blend weights must match the score blocks and sum to one")
    return sum(weight * withinGroupRanks(scores, groups) for weight, scores in zip(weights, scoreBlocks))


class XgboostRegressorPredictor(BasePredictor):
    def __init__(self, seed: int = 20260814, parameters: dict | None = None) -> None:
        defaults = {"objective": "reg:squarederror", "n_estimators": 300, "max_depth": 3, "learning_rate": 0.025, "min_child_weight": 5, "subsample": 0.85, "colsample_bytree": 0.75, "reg_lambda": 12.0, "reg_alpha": 0.02, "random_state": seed, "n_jobs": 4, "tree_method": "hist"}
        from xgboost import XGBRegressor
        self.model = XGBRegressor(**(defaults | (parameters or {})))

    def fit(self, featureMatrix: np.ndarray, target: np.ndarray, groups: np.ndarray | None = None) -> "XgboostRegressorPredictor":
        self.model.fit(featureMatrix, target)
        return self

    def predict(self, featureMatrix: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(featureMatrix), dtype=float)


class XgboostRankerPredictor(BasePredictor):
    def __init__(self, seed: int = 20260814, parameters: dict | None = None, targetLowerIsBetter: bool = True) -> None:
        defaults = {"objective": "rank:pairwise", "n_estimators": 300, "max_depth": 3, "learning_rate": 0.025, "min_child_weight": 5, "subsample": 0.85, "colsample_bytree": 0.75, "reg_lambda": 12.0, "reg_alpha": 0.02, "random_state": seed, "n_jobs": 4, "tree_method": "hist"}
        from xgboost import XGBRanker
        self.model = XGBRanker(**(defaults | (parameters or {})))
        self.targetLowerIsBetter = targetLowerIsBetter

    def fit(self, featureMatrix: np.ndarray, target: np.ndarray, groups: np.ndarray | None = None) -> "XgboostRankerPredictor":
        if groups is None:
            raise ValueError("ranker training needs group labels")
        groupMap = {group: index for index, group in enumerate(sorted(set(groups.tolist())))}
        queryIds = np.asarray([groupMap[group] for group in groups], dtype=np.uint32)
        order = np.argsort(queryIds, kind="stable")
        relevance = 1.0 - target if self.targetLowerIsBetter else target
        self.model.fit(featureMatrix[order], relevance[order], qid=queryIds[order])
        return self

    def predict(self, featureMatrix: np.ndarray) -> np.ndarray:
        rawPrediction = np.asarray(self.model.predict(featureMatrix), dtype=float)
        return -rawPrediction if self.targetLowerIsBetter else rawPrediction


class RidgePredictor(BasePredictor):
    def __init__(self, alpha: float = 20.0) -> None:
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, featureMatrix: np.ndarray, target: np.ndarray, groups: np.ndarray | None = None) -> "RidgePredictor":
        self.model.fit(featureMatrix, target)
        return self

    def predict(self, featureMatrix: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(featureMatrix), dtype=float)


class KernelRidgePredictor(BasePredictor):
    def __init__(self, alpha: float = 1.0, gamma: float | None = None) -> None:
        self.model = make_pipeline(StandardScaler(), KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma))

    def fit(self, featureMatrix: np.ndarray, target: np.ndarray, groups: np.ndarray | None = None) -> "KernelRidgePredictor":
        self.model.fit(featureMatrix, target)
        return self

    def predict(self, featureMatrix: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(featureMatrix), dtype=float)


class GaussianProcessPredictor(BasePredictor):
    def __init__(self, seed: int = 20260814) -> None:
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(1e-3)
        self.model = make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=seed))  # qldpc discovery reference: https://arxiv.org/abs/2601.18562

    def fit(self, featureMatrix: np.ndarray, target: np.ndarray, groups: np.ndarray | None = None) -> "GaussianProcessPredictor":
        self.model.fit(featureMatrix, target)
        return self

    def predict(self, featureMatrix: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(featureMatrix), dtype=float)


def buildPredictor(modelName: str, parameters: dict | None = None) -> BasePredictor:
    parameters = parameters or {}
    if modelName == "xgboostRegressor":
        return XgboostRegressorPredictor(parameters=parameters)
    if modelName == "xgboostRanker":
        return XgboostRankerPredictor(parameters=parameters)
    factories = {"ridge": RidgePredictor, "kernelRidge": KernelRidgePredictor, "gaussianProcess": GaussianProcessPredictor}
    if modelName not in factories:
        raise KeyError(f"unknown model {modelName}")
    return factories[modelName](**parameters)
