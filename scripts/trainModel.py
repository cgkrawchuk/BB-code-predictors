#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRanker, XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


EXACT_PARAMETERS = {
    "objective": "reg:squarederror", "n_estimators": 400, "max_depth": 2,
    "learning_rate": 0.025, "min_child_weight": 4, "subsample": 0.85,
    "colsample_bytree": 0.85, "reg_lambda": 15.0, "reg_alpha": 0.05,
    "tree_method": "hist", "n_jobs": 1,
}
SDMIX_PARAMETERS = {
    "objective": "reg:squarederror", "n_estimators": 260, "max_depth": 2,
    "learning_rate": 0.03, "min_child_weight": 5, "subsample": 0.88,
    "colsample_bytree": 0.82, "reg_lambda": 22.0, "reg_alpha": 0.08,
    "tree_method": "hist", "n_jobs": 1,
}
SDMIX_RANK_PARAMETERS = {
    "objective": "rank:ndcg", "n_estimators": 260, "max_depth": 2,
    "learning_rate": 0.03, "min_child_weight": 5, "subsample": 0.88,
    "colsample_bytree": 0.82, "reg_lambda": 22.0, "reg_alpha": 0.08,
    "tree_method": "hist", "n_jobs": 1, "lambdarank_pair_method": "topk",
    "lambdarank_num_pair_per_sample": 12, "ndcg_exp_gain": False,
}
TASK2_FOLDS = {
    "C": (("A", "B"), "192x1"),
    "D": (("A", "B", "C"), "6x34"),
    "E": (("A", "B", "C", "D"), "6x39"),
}


def xgboostRegressor(seed: int, parameters: dict = EXACT_PARAMETERS) -> XGBRegressor:
    return XGBRegressor(**parameters, random_state=int(seed))


def xgboostRanker(seed: int) -> XGBRanker:
    return XGBRanker(**SDMIX_RANK_PARAMETERS, random_state=int(seed))


def topThreeRelevance(target: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(target, dtype=float)
    groupValues = np.asarray(groups).astype(str)
    groupNames = list(dict.fromkeys(groupValues.tolist()))
    groupMap = {group: index for index, group in enumerate(groupNames)}
    queryIds = np.asarray([groupMap[group] for group in groupValues], dtype=np.uint32)
    relevance = np.zeros(len(values), dtype=float)
    for group in groupNames:
        indices = np.flatnonzero(groupValues == group)
        order = np.argsort(values[indices], kind="stable")
        count = min(3, len(order))
        relevance[indices[order[:count]]] = np.asarray((3.0, 2.0, 1.0))[:count]
    sortedIndices = np.argsort(queryIds, kind="stable")
    return relevance, queryIds, sortedIndices


def fitSdMix4(exact: np.ndarray, expansion: np.ndarray, target: np.ndarray, groups: np.ndarray, trainingScope: str) -> dict:
    values = np.asarray(target, dtype=float)
    exactValues = np.asarray(exact, dtype=np.float32)
    combined = np.hstack([exactValues, np.asarray(expansion, dtype=np.float32)])
    logTarget = np.log(np.clip(values, 1e-12, None))
    relevance, queryIds, order = topThreeRelevance(values, groups)
    exactModels = []
    expansionModels = []
    for seed in range(4):
        exactModel = xgboostRegressor(seed, SDMIX_PARAMETERS)
        exactModel.fit(exactValues, logTarget, verbose=False)
        exactModels.append(exactModel)
        expansionModel = xgboostRanker(seed)
        expansionModel.fit(combined[order], relevance[order], qid=queryIds[order], verbose=False)
        expansionModels.append(expansionModel)
    return {
        "schemaVersion": 1,
        "name": "Exact + Expansion SDMix4",
        "temperature": 0.15,
        "seeds": [0, 1, 2, 3],
        "inputDimensions": {"exact": 61, "expansion": 18},
        "exactModels": exactModels,
        "expansionModels": expansionModels,
        "trainingCodes": int(len(values)),
        "trainingGroups": int(len(set(np.asarray(groups).astype(str).tolist()))),
        "trainingScope": trainingScope,
    }


def fitTask2ChainGp(features: np.ndarray, target: np.ndarray, split: np.ndarray, groups: np.ndarray, fold: str, validationGroup: str, seed: int) -> dict:
    trainSplits = TASK2_FOLDS[fold][0]
    train = np.flatnonzero(np.isin(split, trainSplits) & (groups != validationGroup))
    validation = np.flatnonzero(np.isin(split, trainSplits) & (groups == validationGroup))
    fitIndices = np.flatnonzero(np.isin(split, trainSplits))
    values = np.asarray(features, dtype=np.float32)
    logTarget = np.log(np.clip(np.asarray(target, dtype=float), 1e-12, None))

    selectionScaler = StandardScaler().fit(values[train])
    selectionStandard = selectionScaler.transform(values)
    components = min(24, len(train) - 1, selectionStandard.shape[1])
    selectionPca = PCA(n_components=components, svd_solver="randomized", random_state=2026081807).fit(selectionStandard[train])
    selectionCompressed = selectionPca.transform(selectionStandard)
    selectionMean = Ridge(alpha=1.0).fit(selectionCompressed[train], logTarget[train])
    selectionResidual = logTarget[train] - selectionMean.predict(selectionCompressed[train])
    amplitude = max(float(np.var(selectionResidual)), 1e-4)
    candidates = []
    for lengthScale in (0.3, 1.0, 3.0, 10.0):
        for noise in (1e-3, 1e-2, 1e-1):
            kernel = ConstantKernel(amplitude, constant_value_bounds="fixed") * Matern(length_scale=lengthScale, length_scale_bounds="fixed", nu=2.5) + WhiteKernel(noise, noise_level_bounds="fixed")
            gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=False, optimizer=None, random_state=seed).fit(selectionCompressed[train], selectionResidual)
            residual, standardDeviation = gp.predict(selectionCompressed[validation], return_std=True)
            mean = selectionMean.predict(selectionCompressed[validation]) + residual
            standardDeviation = np.clip(standardDeviation, 1e-6, None)
            nll = float(np.mean(0.5 * np.log(2.0 * math.pi * standardDeviation ** 2) + 0.5 * ((logTarget[validation] - mean) / standardDeviation) ** 2))
            candidates.append({"lengthScale": lengthScale, "noise": noise, "validationNll": nll})
    selected = min(candidates, key=lambda row: row["validationNll"])

    scaler = StandardScaler().fit(values[fitIndices])
    standard = scaler.transform(values)
    components = min(24, len(fitIndices) - 1, standard.shape[1])
    pca = PCA(n_components=components, svd_solver="randomized", random_state=2026081807).fit(standard[fitIndices])
    compressed = pca.transform(standard)
    meanModel = Ridge(alpha=1.0).fit(compressed[fitIndices], logTarget[fitIndices])
    residual = logTarget[fitIndices] - meanModel.predict(compressed[fitIndices])
    amplitude = max(float(np.var(residual)), 1e-4)
    kernel = ConstantKernel(amplitude, constant_value_bounds="fixed") * Matern(length_scale=selected["lengthScale"], length_scale_bounds="fixed", nu=2.5) + WhiteKernel(selected["noise"], noise_level_bounds="fixed")
    gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=False, optimizer=None, random_state=seed).fit(compressed[fitIndices], residual)
    return {
        "scaler": scaler, "pca": pca, "linear_mean": meanModel, "gp": gp,
        "selected_hyperparameters": selected, "validation_candidates": candidates,
        "validation_group": validationGroup,
    }


def fitTask3ChainGp(features: np.ndarray, target: np.ndarray, groups: np.ndarray, seed: int = 20260818) -> dict:
    values = np.asarray(features, dtype=np.float32)
    logTarget = np.log(np.clip(np.asarray(target, dtype=float), 1e-12, None))
    groupValues = np.asarray(groups).astype(str)
    validationGroup = "192x1"
    train = np.flatnonzero(groupValues != validationGroup)
    validation = np.flatnonzero(groupValues == validationGroup)
    selectionScaler = StandardScaler().fit(values[train])
    selectionFeatures = selectionScaler.transform(values)
    selectionMean = Ridge(alpha=1.0).fit(selectionFeatures[train], logTarget[train])
    selectionResidual = logTarget[train] - selectionMean.predict(selectionFeatures[train])
    amplitude = max(float(np.var(selectionResidual)), 1e-4)
    candidates = []
    for lengthScale in (0.1, 0.3, 1.0, 3.0, 10.0):
        for noise in (1e-4, 1e-3, 1e-2, 1e-1):
            kernel = ConstantKernel(amplitude, constant_value_bounds="fixed") * Matern(length_scale=lengthScale, length_scale_bounds="fixed", nu=2.5) + WhiteKernel(noise, noise_level_bounds="fixed")
            gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=False, optimizer=None, random_state=seed).fit(selectionFeatures[train], selectionResidual)
            residual, standardDeviation = gp.predict(selectionFeatures[validation], return_std=True)
            mean = selectionMean.predict(selectionFeatures[validation]) + residual
            standardDeviation = np.clip(standardDeviation, 1e-6, None)
            nll = float(np.mean(0.5 * np.log(2.0 * math.pi * standardDeviation ** 2) + 0.5 * ((logTarget[validation] - mean) / standardDeviation) ** 2))
            candidates.append({"lengthScale": lengthScale, "noise": noise, "validationNll": nll})
    selected = min(candidates, key=lambda row: row["validationNll"])
    scaler = StandardScaler().fit(values)
    standard = scaler.transform(values)
    meanModel = Ridge(alpha=1.0).fit(standard, logTarget)
    residual = logTarget - meanModel.predict(standard)
    amplitude = max(float(np.var(residual)), 1e-4)
    kernel = ConstantKernel(amplitude, constant_value_bounds="fixed") * Matern(length_scale=selected["lengthScale"], length_scale_bounds="fixed", nu=2.5) + WhiteKernel(selected["noise"], noise_level_bounds="fixed")
    gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=False, optimizer=None, random_state=seed).fit(standard, residual)
    return {
        "scaler": scaler, "linear_mean": meanModel, "gp": gp,
        "selected_hyperparameters": selected, "validation_candidates": candidates,
        "validation_group": validationGroup,
    }


def trainTask2(datasetDirectory: Path, outputDirectory: Path, modelName: str, foldName: str) -> None:
    values = np.load(datasetDirectory / "data.npz", allow_pickle=False)
    folds = tuple(TASK2_FOLDS) if foldName == "all" else (foldName,)
    logTarget = np.log(np.clip(values["target"], 1e-12, None))
    for foldIndex, fold in enumerate(TASK2_FOLDS):
        if fold not in folds:
            continue
        trainSplits, validationGroup = TASK2_FOLDS[fold]
        train = np.flatnonzero(np.isin(values["split"], trainSplits))
        foldOutput = outputDirectory / f"fold{fold}"
        foldOutput.mkdir(parents=True, exist_ok=True)
        requested = ("exactXgboost", "pw2Xgboost", "chainGp") if modelName == "all" else (modelName,)
        if "exactXgboost" in requested:
            model = xgboostRegressor(20260818 + foldIndex)
            model.fit(values["exact"][train], logTarget[train], verbose=False)
            joblib.dump(model, foldOutput / "exactXgboost.joblib", compress=3)
        if "pw2Xgboost" in requested:
            model = xgboostRegressor(20260831 + foldIndex)
            model.fit(values["pw2"][train], logTarget[train], verbose=False)
            joblib.dump(model, foldOutput / "pw2Xgboost.joblib", compress=3)
        if "chainGp" in requested:
            state = fitTask2ChainGp(values["chain"], values["target"], values["split"], values["groups"].astype(str), fold, validationGroup, 2026081807 + foldIndex)
            joblib.dump(state, foldOutput / "chainGp.joblib", compress=3)
        card = {
            "schemaVersion": 1, "task": 2, "fold": fold,
            "trainSplits": list(trainSplits), "testSplit": fold,
            "validationGroup": validationGroup, "target": "log smoothed LER",
        }
        (foldOutput / "MODEL_CARD.json").write_text(json.dumps(card, indent=2, sort_keys=True) + "\n")
        print(foldOutput)


def trainTask3(datasetDirectory: Path, task2Directory: Path, outputDirectory: Path, modelName: str, scope: str) -> None:
    if scope == "prospective":
        if modelName not in ("all", "sdmix4"):
            raise ValueError("the prospective Task-3 scope only trains SDMix4")
        values = np.load(task2Directory / "data.npz", allow_pickle=False)
        bundle = fitSdMix4(values["exact"], values["expansion"], values["target"], values["groups"], "prospective operational reconstruction")
        outputDirectory.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, outputDirectory / "sdmix4.joblib", compress=3)
        card = {
            "schemaVersion": 1, "task": 3, "scope": "prospective operational reconstruction",
            "trainingData": str(task2Directory / "data.npz"),
            "trainingCodes": int(len(values["ids"])),
            "trainingGroups": int(len(set(values["groups"].astype(str).tolist()))),
            "seeds": [0, 1, 2, 3], "temperature": 0.15,
        }
        (outputDirectory / "MODEL_CARD.json").write_text(json.dumps(card, indent=2, sort_keys=True) + "\n")
        print(outputDirectory / "sdmix4.joblib")
        return

    values = np.load(datasetDirectory / "trainingData.npz", allow_pickle=False)
    outputDirectory.mkdir(parents=True, exist_ok=True)
    requested = ("exactXgboost", "chainGpProbabilityBest", "sdmix4") if modelName == "all" else (modelName,)
    logTarget = np.log(np.clip(values["target"], 1e-12, None))
    if "exactXgboost" in requested:
        model = xgboostRegressor(0, SDMIX_PARAMETERS)
        model.fit(values["exact"], logTarget, verbose=False)
        joblib.dump(model, outputDirectory / "exactXgboost.joblib", compress=3)
    if "chainGpProbabilityBest" in requested:
        state = fitTask3ChainGp(values["chain"], values["target"], values["groups"])
        joblib.dump(state, outputDirectory / "chainGpProbabilityBest.joblib", compress=3)
    if "sdmix4" in requested:
        bundle = fitSdMix4(values["exact"], values["expansion"], values["target"], values["groups"], "historical-only replay")
        joblib.dump(bundle, outputDirectory / "sdmix4.joblib", compress=3)
    card = {
        "schemaVersion": 1, "task": 3, "scope": "historical-only replay",
        "trainingData": str(datasetDirectory / "trainingData.npz"),
        "testData": str(datasetDirectory / "replayData.npz"),
    }
    (outputDirectory / "MODEL_CARD.json").write_text(json.dumps(card, indent=2, sort_keys=True) + "\n")
    print(outputDirectory)


def main() -> None:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("datasetDirectory", type=Path)
    parser.add_argument("--model", choices=("all", "exactXgboost", "pw2Xgboost", "chainGp", "chainGpProbabilityBest", "sdmix4"), default="all")
    parser.add_argument("--fold", choices=("C", "D", "E", "all"), default="all")
    parser.add_argument("--scope", choices=("replay", "prospective"), default="replay")
    parser.add_argument("--task2Dataset", type=Path, default=repository / "datasets" / "task2")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    manifest = json.loads((arguments.datasetDirectory / "dataset.json").read_text())
    if manifest.get("schemaVersion") != 2:
        raise ValueError("trainModel.py now expects one of the final schema-version-2 datasets")
    task = int(manifest["task"])
    if task == 2:
        if arguments.model in ("chainGpProbabilityBest", "sdmix4"):
            raise ValueError(f"{arguments.model} is not a Task-2 model")
        trainTask2(arguments.datasetDirectory, arguments.output, arguments.model, arguments.fold)
    elif task == 3:
        if arguments.model in ("pw2Xgboost", "chainGp"):
            raise ValueError(f"{arguments.model} is not a Task-3 model")
        trainTask3(arguments.datasetDirectory, arguments.task2Dataset, arguments.output, arguments.model, arguments.scope)
    else:
        raise ValueError("the selected Task-1 models are deterministic or use frozen pair-level comparisons, so they do not use trainModel.py")


if __name__ == "__main__":
    main()
