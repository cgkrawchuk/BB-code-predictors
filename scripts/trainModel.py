#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logit

from bbqldpc.evaluation import withinGroupRankTarget
from bbqldpc.models import buildPredictor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("datasetDirectory")
    parser.add_argument("--model", default="xgboostRegressor")
    parser.add_argument("--features", default="crossSummary")
    parser.add_argument("--target", choices=["ler", "rank"], default="ler")
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    datasetDirectory = Path(arguments.datasetDirectory)
    manifest = json.loads((datasetDirectory / "dataset.json").read_text())
    values = np.load(datasetDirectory / manifest["features"]["path"])
    featureNames = [name.strip() for name in arguments.features.split(",")]
    featureMatrix = np.column_stack([values[name] for name in featureNames])
    labels = manifest["labels"]
    if any(label is None for label in labels):
        raise RuntimeError("dataset has no ler labels")
    ler = np.asarray([label["ler"] for label in labels], dtype=float)
    trials = np.asarray([label["trials"] for label in labels], dtype=float)
    groups = np.asarray([f"{code['shape'][0]}x{code['shape'][1]}|k{code['k']}" for code in manifest["codes"]])
    target = logit((ler * trials + 0.5) / (trials + 1.0)) if arguments.target == "ler" else withinGroupRankTarget(ler, groups)
    predictor = buildPredictor(arguments.model)
    predictor.fit(featureMatrix, target, groups)
    predictor.save(Path(arguments.output))
    print(arguments.output)


if __name__ == "__main__":
    main()
