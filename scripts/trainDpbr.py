#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from scipy.special import logit
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


TASK2_FOLDS = ("C", "D", "E")
DPBR_SEED_BASE = 20276000


def model(seed: int) -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror", n_estimators=300, max_depth=2,
        learning_rate=0.025, min_child_weight=6, subsample=0.9,
        colsample_bytree=0.75, reg_lambda=24.0, reg_alpha=0.1,
        random_state=seed, n_jobs=2, tree_method="hist",
    )


def fitDeploymentModels(trainingData: Path) -> dict[str, XGBRegressor]:
    values = np.load(trainingData, allow_pickle=False)
    required = {"exact", "f", "q", "b", "ler"}
    if not required.issubset(values.files):
        raise ValueError(f"{trainingData} must contain {sorted(required)}")
    features = np.asarray(values["exact"], dtype=np.float32)
    fitted = {}
    for modelIndex, name in enumerate(("f", "q", "b", "ler")):
        predictor = model(DPBR_SEED_BASE + modelIndex)
        target = logit(np.clip(np.asarray(values[name], dtype=float), 1e-8, 1.0 - 1e-8))
        predictor.fit(features, target, verbose=False)
        fitted[name] = predictor
    return fitted


def saveDeploymentModels(models: dict[str, XGBRegressor], trainingData: Path, outputDirectory: Path, scope: str) -> None:
    outputDirectory.mkdir(parents=True, exist_ok=True)
    fileNames = {
        "f": "f_prior_xgb.joblib",
        "q": "q_prior_xgb.joblib",
        "b": "b_prior_xgb.joblib",
        "ler": "ler_prior_xgb.joblib",
    }
    for name, fileName in fileNames.items():
        joblib.dump(models[name], outputDirectory / fileName, compress=3)
    values = np.load(trainingData, allow_pickle=False)
    card = {
        "schemaVersion": 1,
        "modelVersion": "dpbr64",
        "name": "Decoder-Pathway Bayesian Ranker",
        "scope": scope,
        "training": {
            "codes": int(len(values["exact"])),
            "groups": int(len(set(values["groups"].astype(str).tolist()))) if "groups" in values.files else None,
            "featureDimension": int(values["exact"].shape[1]),
            "source": str(trainingData),
        },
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


def main() -> None:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("datasetDirectory", type=Path)
    parser.add_argument("--fold", choices=("C", "D", "E", "all"), default="all")
    parser.add_argument("--trainingData", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    manifest = json.loads((arguments.datasetDirectory / "dataset.json").read_text())
    if manifest.get("schemaVersion") != 2:
        raise ValueError("trainDpbr.py now expects a final schema-version-2 dataset")
    task = int(manifest["task"])
    if task not in (2, 3):
        raise ValueError("DPBR is not part of the final Task-1 model collection")

    if arguments.trainingData is not None:
        trainingData = arguments.trainingData
    elif task == 2 and manifest.get("dpbrTrainingData"):
        trainingData = arguments.datasetDirectory / manifest["dpbrTrainingData"]
    else:
        trainingData = repository / "datasets" / "task2" / "dpbrTrainingData.npz"
    if not trainingData.exists():
        raise FileNotFoundError(trainingData)

    fitted = fitDeploymentModels(trainingData)
    if task == 2:
        folds = TASK2_FOLDS if arguments.fold == "all" else (arguments.fold,)
        for fold in folds:
            saveDeploymentModels(fitted, trainingData, arguments.output / f"fold{fold}" / "dpbr", f"Task 2 fold {fold}")
    else:
        saveDeploymentModels(fitted, trainingData, arguments.output / "dpbr", "Task 3 historical replay")


if __name__ == "__main__":
    main()
