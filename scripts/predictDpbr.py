#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bbqldpc.bicycle import buildBbCode
from bbqldpc.features import extractDpbrFeatures
from bbqldpc.pathway import DpbrPredictor, PathwayCounts, updatePathwayPriors
from bbqldpc.types import BbCodeSpec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("candidates")
    parser.add_argument("counts")
    parser.add_argument("--modelDirectory", required=True)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    candidateRaw = json.loads(Path(arguments.candidates).read_text())
    countRaw = json.loads(Path(arguments.counts).read_text())
    rows = candidateRaw["codes"] if isinstance(candidateRaw, dict) else candidateRaw
    countRows = countRaw["counts"] if isinstance(countRaw, dict) else countRaw
    if len(rows) != len(countRows):
        raise ValueError("one pathway-count record is required per candidate")
    codes = [buildBbCode(BbCodeSpec.fromDict(row)) for row in rows]
    featureMatrix = np.stack([extractDpbrFeatures(code) for code in codes])
    predictor = DpbrPredictor.load(Path(arguments.modelDirectory))
    priors = predictor.predictPriors(featureMatrix)
    output = []
    for code, prior, row in zip(codes, priors, countRows):
        counts = PathwayCounts(int(row["budget"]), int(row["fallback"]), int(row["failureAfterFallback"]), int(row["failureBpConverged"]))
        output.append({"code": code.toDict(), "priors": prior.toDict(), "posterior": updatePathwayPriors(prior, counts, predictor.concentration), "counts": counts.toDict()})
    Path(arguments.output).write_text(json.dumps({"modelVersion": "dpbr_v1", "predictions": output}, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
