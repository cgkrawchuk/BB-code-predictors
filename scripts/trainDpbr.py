#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.special import logit
from xgboost import XGBRegressor


def model(seed: int) -> XGBRegressor:
    return XGBRegressor(objective="reg:squarederror", n_estimators=300, max_depth=2, learning_rate=0.025, min_child_weight=6, subsample=0.9, colsample_bytree=0.75, reg_lambda=24.0, reg_alpha=0.1, random_state=seed, n_jobs=4, tree_method="hist")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("datasetDirectory")
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    datasetDirectory = Path(arguments.datasetDirectory)
    outputDirectory = Path(arguments.output)
    outputDirectory.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((datasetDirectory / "dataset.json").read_text())
    features = np.load(datasetDirectory / manifest["features"]["path"])["dpbr"]
    outcomes = np.load(datasetDirectory / manifest["outcomes"]["path"])
    budget = outcomes["failure"].shape[1]
    fallbackCount = outcomes["fallbackAny"].sum(axis=1)
    postCount = outcomes["failureAfterFallback"].sum(axis=1)
    bpCount = outcomes["failureBpConverged"].sum(axis=1)
    targets = {
        "f": (fallbackCount + 0.5) / (budget + 1.0),
        "q": (postCount + 0.5) / (fallbackCount + 1.0),
        "b": (bpCount + 0.5) / (budget - fallbackCount + 1.0),
        "ler": (outcomes["failure"].sum(axis=1) + 0.5) / (budget + 1.0),
    }
    for index, name in enumerate(("f", "q", "b", "ler")):
        fitted = model(20260814 + index)
        fitted.fit(features, logit(np.clip(targets[name], 1e-8, 1.0 - 1e-8)))
        joblib.dump(fitted, outputDirectory / f"{name}_prior_xgb.joblib")
    card = {
        "schema_version": 1,
        "model_version": "dpbr_v1",
        "name": "Decoder-Pathway Bayesian Ranker",
        "training": {"codes": int(len(features)), "feature_dim": int(features.shape[1]), "trials_per_code": int(budget)},
        "recommended": {"low_fidelity_trials": 64, "prior_concentration": 64},
        "pathway": {"f": "P(BP fallback)", "q": "P(logical failure | fallback)", "b": "P(logical failure | BP converged)", "identity": "p_L=f*q+(1-f)*b"},
    }
    (outputDirectory / "MODEL_CARD.json").write_text(json.dumps(card, indent=2, sort_keys=True) + "\n")
    print(outputDirectory)


if __name__ == "__main__":
    main()
