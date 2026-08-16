#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from scipy.special import expit
from bbqldpc.bicycle import buildBbCode
from bbqldpc.features import buildFeatureBundles, extractDpbrFeatures
from bbqldpc.types import BbCodeSpec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("candidates")
    parser.add_argument("--model", required=True)
    parser.add_argument("--features", choices=["dpbr", "exact", "crossSummary"], default="dpbr")
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    raw = json.loads(Path(arguments.candidates).read_text())
    rows = raw["codes"] if isinstance(raw, dict) and "codes" in raw else raw
    codes = [buildBbCode(BbCodeSpec.fromDict(row)) for row in rows]
    bundles = buildFeatureBundles(codes)
    featureMatrix = np.stack([extractDpbrFeatures(code) for code in codes]) if arguments.features == "dpbr" else np.stack([bundle.fixedBlocks()[arguments.features] for bundle in bundles])
    model = joblib.load(arguments.model)
    prediction = expit(np.asarray(model.predict(featureMatrix), dtype=float))
    output = [{"code": code.toDict(), "predictedLer": float(value)} for code, value in zip(codes, prediction)]
    Path(arguments.output).write_text(json.dumps({"model": str(arguments.model), "features": arguments.features, "predictions": output}, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
