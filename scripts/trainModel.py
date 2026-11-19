#!/usr/bin/env python3
from __future__ import annotations

import faulthandler
faulthandler.enable()


import argparse
import json
import math
from datetime import datetime
from pathlib import Path
import sys

import joblib
import numpy as np

from scipy.special import logit
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRanker, XGBRegressor

from bbqldpc import BuiltBbCode
from bbqldpc.evaluation import meanWithinGroupSpearman, bestSelectionMetrics
from bbqldpc.bo4qecPort import fitChainEmbedding, fitChainGP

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

# 5 splits plus extra inter-group gen in f.
# Reserve e for testing
TASK2_FOLDS = {
    # name: (train, validation, test)
    # "B": (("a",), "b", ("e", "f")),
    # "C": (("a", "b"), "c", ("e", "f")),
    "D": (("a", "b", "c"), "d", ("e", "f")),
}
TASK3_FOLDS = {
    # name: (train, validation, test)
    "D": (("a", "b", "c"), "d", ("e", "f")),
}

SEED_BASE = 20276000


ALL_TASK2 = [
    "chainGp", "chainMLP", "ourChainGp", "ourChainGpPCA", "randGuess",
] + [
    f"{feature}Xgboost" for feature in ["exact", "pw2", "crossSummary", "chain"]
] + [
    f"{feature}Dpbr" for feature in ["exact", "pw2", "crossSummary"]
]
ALL_TASK3 = [
    "ourChainGpProbabilityBest", "ourChainGpProbabilityBestPCA",
] + [
    f"{feature}Xgboost" for feature in ["exact", "pw2", "crossSummary"]
] + [
    f"sdmix4-{feature}-{expansion}" for feature, expansion in [
        ("exact", "expansion18"),
        # ("pw2", "exact"),
        # ("exact", "crossSummary"),
    ]
] + [
    f"sdmix4Dpbr-{feature}" for feature in ["exact", "pw2", "crossSummary"]
]


def DPBRmodel(seed: int) -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror", n_estimators=300, max_depth=2,
        learning_rate=0.025, min_child_weight=6, subsample=0.9,
        colsample_bytree=0.75, reg_lambda=24.0, reg_alpha=0.1,
        random_state=seed, n_jobs=2, tree_method="hist",
    )


def fitDPBRModels(features: np.ndarray, dpbrFeaturePath: Path, train, valid, seed: int = SEED_BASE) -> dict[str, XGBRegressor]:
    dpbrFeatures = np.load(dpbrFeaturePath, allow_pickle=False)
    required = {"f", "q", "b", "ler"}
    if not required.issubset(dpbrFeatures.files):
        raise ValueError(f"{dpbrFeaturePath} must contain {sorted(required)}")

    fitted = {}
    for modelIndex, name in enumerate(("f", "q", "b", "ler")):
        predictor = DPBRmodel(seed + modelIndex)
        logitTarget = logit(np.clip(np.asarray(dpbrFeatures[name], dtype=float), 1e-8, 1.0 - 1e-8))
        predictor.fit(features[train], logitTarget[train], verbose=False)
        fitted[name] = predictor
    return fitted


def saveDPBRModels(models: dict[str, XGBRegressor], trainFeatures: str, dpbrFeaturePath: Path, outputDirectory: Path) -> None:
    outputDirectory.mkdir(parents=True, exist_ok=True)
    fileNames = {
        "f": "f_prior_xgb.joblib",
        "q": "q_prior_xgb.joblib",
        "b": "b_prior_xgb.joblib",
        "ler": "ler_prior_xgb.joblib",
    }
    for name, fileName in fileNames.items():
        joblib.dump(models[name], outputDirectory / fileName, compress=3)

    card = {
        "schemaVersion": 2,
        "modelVersion": "dpbr64",
        "name": "Decoder-Pathway Bayesian Ranker",
        # "scope": scope,
        # "training": {
        #     "codes": int(len(values["exact"])),
        #     "groups": int(len(set(values["groups"].astype(str).tolist()))) if "groups" in values.files else None,
        #     "featureDimension": int(values["exact"].shape[1]),
        #     "source": str(dpbrFeaturePath),
        # },
        "trainFeatures": trainFeatures,
        "dpbrFeatures": str(dpbrFeaturePath),
        "recommended": {"lowFidelityTrials": 64, "priorConcentration": 64},
        "pathway": {
            "f": "P(BP fallback)",
            "q": "P(logical failure given fallback)",
            "b": "P(logical failure given BP convergence)",
            "identity": "p_L=f*q+(1-f)*b",
        },
    }
    (outputDirectory / "MODEL_CARD.json").write_text(json.dumps(card, indent=2, sort_keys=True) + "\n")
    print(outputDirectory)


def xgboostRegressor(seed: int, parameters: dict = EXACT_PARAMETERS) -> XGBRegressor:
    return XGBRegressor(**parameters, random_state=int(seed))


def xgboostRanker(seed: int, parameters: dict = SDMIX_RANK_PARAMETERS) -> XGBRanker:
    return XGBRanker(**parameters, random_state=int(seed))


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


def fitSdMix4Xgboost(
        coreFeatures: np.ndarray,
        rankFeatures: np.ndarray,
        target: np.ndarray,
        relevance: np.ndarray,
        groups: np.ndarray,
        train: np.ndarray,
        valid: np.ndarray,
        featureNames: list[str],
) -> dict:
    target = np.asarray(target, dtype=float)
    coreFeatures = np.asarray(coreFeatures, dtype=np.float32)
    combined = np.hstack([coreFeatures, np.asarray(rankFeatures, dtype=np.float32)])
    logTarget = np.log(np.clip(target, 1e-12, None))
    coreModels = []
    rankModels = []
    for seed in range(4):
        coreModel = xgboostRegressor(seed, SDMIX_PARAMETERS)
        coreModel.fit(
            coreFeatures[train, :], logTarget[train],
            verbose=False
        )
        coreModels.append(coreModel)
        rankModel = xgboostRanker(seed, SDMIX_RANK_PARAMETERS)
        rankModel.fit(
            combined[train, :], relevance[train], qid=groups[train],
            verbose=False
        )
        rankModels.append(rankModel)
    return {
        "schemaVersion": 2,
        "modelType": "Xgboost",
        "name": f"SDMix4 {'-'.join(featureNames)} Xgboost",
        "features": {"core": featureNames[0], "rank": featureNames[1]},
        "temperature": 0.15,
        "seeds": [0, 1, 2, 3],
        "inputDimensions": {"core": coreFeatures.shape[1], "ranking": rankFeatures.shape[1]},
        "coreModels": coreModels,
        "rankModels": rankModels,
        "trainingCodes": int(len(target[train])),
        "trainingGroups": int(len(set(np.asarray(groups[train]).astype(str).tolist()))),
        "validCodes": int(len(target[valid])),
        "validGroups": int(len(set(np.asarray(groups[valid]).astype(str).tolist()))),
    }


def fitSdMix4Dpbr(
        features: np.ndarray,
        datasetDirectory: Path,
        dpbrFeaturePath: Path,
        target: np.ndarray,
        relevance: np.ndarray,
        groups: np.ndarray,
        train: np.ndarray,
        valid: np.ndarray,
        featureName: str,
) -> dict:
    target = np.asarray(target, dtype=float)
    features = np.asarray(features, dtype=np.float32)
    logTarget = np.log(np.clip(target, 1e-12, None))
    models = []
    for seed in range(4):
        model = fitDPBRModels(features, datasetDirectory / dpbrFeaturePath, train, valid, seed*10)
        models.append(model)

    return {
        "schemaVersion": 2,
        "modelType": "dpbr",
        "dpbrFeatures": str(dpbrFeaturePath),
        "name": f"SDMix4 {featureName} Dpbr",
        "features": {"core": featureName, "rank": None},
        "temperature": 0.15,
        "seeds": [0, 1, 2, 3],
        "inputDimensions": {"core": features.shape[1], "ranking": 0},
        "coreModels": models,
        "rankModels": [],
        "trainingCodes": int(len(target[train])),
        "trainingGroups": int(len(set(np.asarray(groups[train]).astype(str).tolist()))),
        "validCodes": int(len(target[valid])),
        "validGroups": int(len(set(np.asarray(groups[valid]).astype(str).tolist()))),
    }


def fitLegacyChainGp(features: np.ndarray, logTarget: np.ndarray, trainIndices: np.ndarray, validIndices: np.ndarray, seed: int, enable_pca: bool = False) -> dict:
    values = np.asarray(features, dtype=np.float32)
    selectionScaler = StandardScaler().fit(values[trainIndices])
    selectionStandard = selectionScaler.transform(values)
    if enable_pca:
        components = min(24, len(trainIndices) - 1, selectionStandard.shape[1])
        selectionPca = PCA(n_components=components, svd_solver="randomized", random_state=2026081807).fit(selectionStandard[trainIndices])
        selectionCompressed = selectionPca.transform(selectionStandard)
    else:
        selectionCompressed = selectionStandard
    selectionMean = Ridge(alpha=1.0).fit(selectionCompressed[trainIndices], logTarget[trainIndices])
    selectionResidual = logTarget[trainIndices] - selectionMean.predict(selectionCompressed[trainIndices])
    amplitude = max(float(np.var(selectionResidual)), 1e-4)
    candidates = []
    for lengthScale in (0.1, 0.3, 1.0, 3.0, 10.0):
        for noise in (1e-4, 1e-3, 1e-2, 1e-1):
            kernel = ConstantKernel(amplitude, constant_value_bounds="fixed") * Matern(length_scale=lengthScale, length_scale_bounds="fixed", nu=2.5) + WhiteKernel(noise, noise_level_bounds="fixed")
            gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=False, optimizer=None, random_state=seed).fit(selectionCompressed[trainIndices], selectionResidual)
            residual, standardDeviation = gp.predict(selectionCompressed[validIndices], return_std=True)
            mean = selectionMean.predict(selectionCompressed[validIndices]) + residual
            standardDeviation = np.clip(standardDeviation, 1e-6, None)
            nll = float(np.mean(0.5 * np.log(2.0 * math.pi * standardDeviation ** 2) + 0.5 * ((logTarget[validIndices] - mean) / standardDeviation) ** 2))
            candidates.append({"lengthScale": lengthScale, "noise": noise, "validationNll": nll})
    selected = min(candidates, key=lambda row: row["validationNll"])

    scaler = StandardScaler().fit(values[trainIndices])
    standard = scaler.transform(values)
    if enable_pca:
        components = min(24, len(trainIndices) - 1, standard.shape[1])
        pca = PCA(n_components=components, svd_solver="randomized", random_state=2026081807).fit(standard[trainIndices])
        compressed = pca.transform(standard)
    else:
        pca = None
        compressed = standard
    meanModel = Ridge(alpha=1.0).fit(compressed[trainIndices], logTarget[trainIndices])
    residual = logTarget[trainIndices] - meanModel.predict(compressed[trainIndices])
    amplitude = max(float(np.var(residual)), 1e-4)
    kernel = ConstantKernel(
        amplitude, constant_value_bounds="fixed"
    ) * Matern(
        length_scale=selected["lengthScale"], length_scale_bounds="fixed", nu=2.5
    ) + WhiteKernel(selected["noise"], noise_level_bounds="fixed")
    gp = GaussianProcessRegressor(
        kernel=kernel, alpha=1e-6, normalize_y=False, optimizer=None, random_state=seed
    ).fit(compressed[trainIndices], residual)
    return {
        "scaler": scaler, "pca": pca, "linear_mean": meanModel, "gp": gp,
        "selected_hyperparameters": selected, "validation_candidates": candidates,
    }



def trainTask2(datasetDirectory: Path, taskDirectory: Path, outputDirectory: Path, modelName: str, foldName: str, splitName: str, epochs: int = 200) -> None:
    manifest = json.load(open(taskDirectory / "dataset.json"))
    codes = json.load(open(datasetDirectory / manifest["codes"]))
    data = np.load(datasetDirectory / manifest["data"], allow_pickle=True)
    splits = np.load(taskDirectory / manifest["splits"], allow_pickle=True)

    groupNames = np.asarray([f'{c["shape"][0]}x{c["shape"][1]}' for c in codes["codes"]])

    if splitName not in splits:
        print(list(splits.keys()))
        raise ValueError(f"splitName {splitName} not found for task 2 dataset.")

    if foldName not in TASK2_FOLDS and foldName != 'all':
        raise ValueError(f"Fold {foldName} not found for task 2 dataset.")

    foldNames = [foldName] if foldName != 'all' else list(TASK2_FOLDS.keys())
    requested = (
        ALL_TASK2 if modelName == "all" else
        [m for m in ALL_TASK2 if not m in ["chainGp", "chainMLP"]]
        if modelName == "nonBo" else (modelName,)
    )

    target = splits[f"target_{splitName}"]
    logTarget = np.log(np.clip(target, 1e-12, None))
    for foldIndex, fold in enumerate(tuple(TASK2_FOLDS)):
        if fold not in foldNames:
            continue

        print("train fold", fold)
        trainSplits, validationSplit, testSplits = TASK2_FOLDS[fold]
        train = np.flatnonzero(np.isin(splits[splitName], trainSplits))
        valid = np.flatnonzero(splits[splitName] == validationSplit)

        foldOutput = outputDirectory / f"fold{fold}" / f"split{splitName}"
        foldOutput.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().timestamp()
        for mName in requested:
            if mName == "randGuess":
                # Guess the mean LER over the input dataset
                joblib.dump({
                    "mean": np.mean(logTarget[train]).item()
                }, foldOutput / "randGuess.joblib", compress=3)

            if mName in ["ourChainGp", "ourChainGpPCA"]:
                # Sometimes saving might not return a nested array
                modelData = data["chain"]
                if modelData.dtype == "object":
                    modelData = np.stack(modelData)

                state = fitLegacyChainGp(modelData, logTarget, train, valid, SEED_BASE + foldIndex, enable_pca=mName == "ourChainGpPCA")
                joblib.dump(state, foldOutput / f"{mName}.joblib", compress=3)
            if mName == "chainMLP":
                state = fitChainEmbedding(
                    taskDirectory / "chainConfig.json",
                    datasetDirectory / manifest["codes"],
                    taskDirectory,
                    logTarget,
                    train, valid,
                    SEED_BASE + foldIndex,
                    epochs=epochs,
                )
                joblib.dump(state, foldOutput / f"chainMLP_{timestamp}.joblib", compress=3)

            if mName == "chainGp":
                state = fitChainGP(
                    taskDirectory / "chainConfig.json",
                    datasetDirectory / manifest["codes"],
                    taskDirectory,
                    logTarget,
                    train, valid,
                    SEED_BASE + foldIndex,
                    epochs=epochs,
                )
                joblib.dump(state, foldOutput / f"chainGp.joblib", compress=3)

            if "dpbr" in mName.lower():
                data_key = mName.split('Dpbr')[0]

                featuresPath = manifest["dpbrFeatures"][splitName]
                models = fitDPBRModels(data[data_key], datasetDirectory / featuresPath, train, valid)
                saveDPBRModels(
                    models,
                    data_key,
                    featuresPath,
                    foldOutput / mName,
                )

            if "Xgboost" in mName:
                data_key = mName.split('Xgboost')[0]
                # Sometimes saving might not return a nested array
                modelData = data[data_key]
                if modelData.dtype == "object":
                    modelData = np.stack(modelData)

                # Try 5 indices and pick best according to validation set
                models = []
                for i in range(5):
                    model = xgboostRegressor(SEED_BASE + foldIndex + 20*i)
                    model.fit(
                        modelData[train], logTarget[train],
                        verbose=10
                    )
                    joblib.dump(model, foldOutput / f"{mName}{i}_{timestamp}.joblib", compress=3)
                    models.append(model)

                # MSE
                predictedValid = [
                    model.predict(modelData[valid])
                    for model in models
                ]
                mse = [
                    np.mean(np.square(pred - logTarget[valid]))
                    for pred in predictedValid
                ]
                # Spearman
                spearman = [
                    meanWithinGroupSpearman(target[valid], np.exp(pred), groupNames[valid])
                    for pred in predictedValid
                ]
                print("Best of 5", mName)
                print(list(zip(range(5), mse, spearman)))
                bestModel = models[np.argmin(spearman)]
                joblib.dump(bestModel, foldOutput / f"{mName}.joblib", compress=3)
            print("trained", mName)

        card = {
            "schemaVersion": 2,
            "task": 2,
            "fold": fold,
            "split": splitName,
            "trainSplits": list(trainSplits),
            "testSplits": list(testSplits),
            "validationSplit": validationSplit,
            "target": "log smoothed LER",
        }
        (foldOutput / "MODEL_CARD.json").write_text(json.dumps(card, indent=2, sort_keys=True) + "\n")
        print(foldOutput)


def trainTask3(datasetDirectory: Path, taskDirectory: Path, outputDirectory: Path, modelName: str, foldName: str, splitName: str) -> None:
    manifest = json.load(open(taskDirectory / "dataset.json"))
    data = np.load(datasetDirectory / manifest["data"], allow_pickle=True)
    splits = np.load(taskDirectory / manifest["splits"], allow_pickle=True)

    if splitName not in splits:
        print(list(splits.keys()))
        raise ValueError(f"splitName {splitName} not found for task 3 dataset.")

    if foldName not in TASK2_FOLDS and foldName != 'all':
        raise ValueError(f"Fold {foldName} not found for task 3 dataset.")

    foldNames = [foldName] if foldName != 'all' else list(TASK3_FOLDS.keys())
    requested = ALL_TASK3 if modelName == "all" else (modelName,)

    print(list(splits.keys()))
    target = splits[f"target_{splitName}"]
    ranking = splits[f"ranking_{splitName}"]
    relevance = splits[f"relevance_{splitName}"]
    logTarget = np.log(np.clip(target, 1e-12, None))
    for foldIndex, fold in enumerate(tuple(TASK3_FOLDS)):
        if fold not in foldNames:
            continue

        print("train fold", fold)
        trainSplits, validationSplit, testSplits = TASK2_FOLDS[fold]
        train = np.flatnonzero(np.isin(splits[splitName], trainSplits))
        valid = np.flatnonzero(splits[splitName] == validationSplit)

        foldOutput = outputDirectory / f"fold{fold}" / f"split{splitName}"
        foldOutput.mkdir(parents=True, exist_ok=True)

        for mName in requested:
            model = None
            if "Xgboost" in mName:
                data_key = mName.split('Xgboost')[0]
                # Sometimes saving might not return a nested array
                modelData = data[data_key]
                if modelData.dtype == "object":
                    modelData = np.stack(modelData)

                # Try 5 indices and pick best according to validation set
                models = []
                for i in range(5):
                    model = xgboostRanker(SEED_BASE + foldIndex + 20*i, SDMIX_RANK_PARAMETERS)
                    model.fit(
                        modelData[train], ranking[train], qid=splits["groupIndex"][train],
                    )
                    joblib.dump(model, foldOutput / f"{mName}{i}.joblib", compress=3)
                    models.append(model)

                # Selection
                predictedValid = [
                    model.predict(modelData[valid])
                    for model in models
                ]
                summaries = [
                    bestSelectionMetrics(target[valid], np.exp(pred), splits["groupIndex"][valid])
                    for pred in predictedValid
                ]
                scores = [(s["bestHits"], -s["meanRegret"]) for s in summaries]
                print("Best of 5", mName)
                print(list(enumerate(scores)))
                bestModel = models[np.argmax(scores)]
                joblib.dump(bestModel, foldOutput / f"{mName}.joblib", compress=3)

            if mName in ["ourChainGpProbabilityBest", "ourChainGpProbabilityBestPCA"]:
                model = fitLegacyChainGp(
                    data["chain"], logTarget, train, valid, 20260910,
                    enable_pca=mName == "ourChainGpProbabilityBestPCA"
                )

            if "sdmix4" in mName.lower():
                if "dpbr" in mName.lower():
                    data_key = mName.split('-')[1]
                    print(mName, data_key)
                    featuresPath = manifest["dpbrFeatures"][splitName]

                    model = fitSdMix4Dpbr(
                        data[data_key],
                        datasetDirectory,
                        featuresPath,
                        target, relevance,
                        splits["groupIndex"], train, valid,
                        data_key
                    )
                else:
                    data_keys = mName.split('-')[1:]
                    print(mName, data_keys)
                    model = fitSdMix4Xgboost(
                        data[data_keys[0]], data[data_keys[1]],
                        target, relevance,
                        splits["groupIndex"], train, valid,
                        data_keys,
                    )

            if model is not None:
                joblib.dump(model, foldOutput / f"{mName}.joblib", compress=3)

        card = {
            "schemaVersion": 2,
            "task": 3,
            "fold": fold,
            "split": splitName,
            "trainSplits": list(trainSplits),
            "testSplits": list(testSplits),
            "validationSplit": validationSplit,
            "target": "log smoothed LER plus within group relevance.",
        }
        (foldOutput / "MODEL_CARD.json").write_text(json.dumps(card, indent=2, sort_keys=True) + "\n")
        print(foldOutput)


def main() -> None:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("datasetDirectory", type=Path)
    parser.add_argument("taskDirectory", type=Path)
    parser.add_argument("--model", choices=set(ALL_TASK2 + ALL_TASK3 + ["all", "nonBo"]), default="all")
    parser.add_argument("--fold", choices=(tuple(TASK2_FOLDS.keys()) + ("all",)), default="all")
    parser.add_argument("--splitName", type=str)
    parser.add_argument("--epochs", type=int, default=200, help="Training epochs for chainMLP and chainGp")
    parser.add_argument("--scope", choices=("replay", "prospective"), default="replay")
    parser.add_argument("--task2Dataset", type=Path, default=repository / "datasets" / "task2")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.epochs < 1:
        parser.error("--epochs must be positive")
    manifest = json.loads((arguments.taskDirectory / "dataset.json").read_text())
    if manifest.get("schemaVersion") != 3:
        raise ValueError("trainModel.py now expects one of the final schema-version-3 datasets")
    task = int(manifest["task"])
    if task == 2:
        if arguments.model not in (ALL_TASK2 + ["all", "nonBo"]):
            raise ValueError(f"{arguments.model} is not a Task-2 model")
        trainTask2(
            arguments.datasetDirectory,
            arguments.taskDirectory,
            arguments.output,
            modelName=arguments.model,
            foldName=arguments.fold,
            splitName=arguments.splitName,
            epochs=arguments.epochs,
        )
    elif task == 3:
        if arguments.model not in (ALL_TASK3 + ["all"]):
            raise ValueError(f"{arguments.model} is not a Task-3 model")
        trainTask3(
            arguments.datasetDirectory,
            arguments.taskDirectory,
            arguments.output,
            modelName=arguments.model,
            foldName=arguments.fold,
            splitName=arguments.splitName,
        )
    else:
        raise ValueError("the selected Task-1 models are deterministic or use frozen pair-level comparisons, so they do not use trainModel.py")


if __name__ == "__main__":
    main()


"""
python scripts/trainModel.py datasets datasets/NEW/task2 --output models/NEW/task2 --splitName 'LER@0.03-shape' --model nonBo
python scripts/trainModel.py datasets datasets/NEW/task2 --output models/NEW/task2 --splitName 'LER@0.07-shape' --model nonBo

python scripts/trainModel.py datasets datasets/NEW/task3 --output models/NEW/task3 --splitName 'LER@0.07-shape' --model all
python scripts/trainModel.py datasets datasets/NEW/task3 --output models/NEW/task3 --splitName 'LER@0.07-shape' --model crossSummaryXgboost

python scripts/trainModel.py datasets datasets/NEW/task2 --output models/NEW/task2 --splitName 'LER@0.07-shape'
python scripts/trainModel.py datasets datasets/NEW/task3 --output models/NEW/task3 --splitName 'LER@0.07-shape'

python scripts/trainModel.py datasets datasets/NEW/task2 --output models/NEW/task2 --splitName 'LER@0.03-shape' --model chainMLP
python scripts/trainModel.py datasets datasets/NEW/task2 --output models/NEW/task2 --splitName 'LER@0.03-shape' --model chainGp

python scripts/trainModel.py datasets datasets/NEW/task3 --output models/NEW/task3 --splitName 'LER@0.03-shape' --model all
"""
