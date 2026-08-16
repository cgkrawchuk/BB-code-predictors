#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from bbqldpc.bicycle import buildBbCode
from bbqldpc.decoder import evaluateLer
from bbqldpc.features import extractDpbrFeatures
from bbqldpc.pathway import DpbrPredictor, PathwayCounts, updatePathwayPriors
from bbqldpc.types import BbCodeSpec, DecoderConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheel")
    parser.add_argument("--modelDirectory")
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    rows = json.loads((root / "examples" / "candidates.json").read_text())["codes"]
    codes = [buildBbCode(BbCodeSpec.fromDict(row)) for row in rows]
    priors = None
    predictor = None
    if arguments.modelDirectory:
        featureMatrix = np.stack([extractDpbrFeatures(code) for code in codes])
        predictor = DpbrPredictor.load(Path(arguments.modelDirectory))
        priors = predictor.predictPriors(featureMatrix)
        print(json.dumps([prior.toDict() for prior in priors], indent=2))
    if arguments.wheel:
        result = evaluateLer(codes[0], DecoderConfig(trialsPerPolicy=16, policyCount=1), Path(arguments.wheel))
        output = {"counts": PathwayCounts.fromLerResult(result).toDict()}
        if predictor is not None and priors is not None:
            counts = PathwayCounts.fromLerResult(result)
            output["posterior"] = updatePathwayPriors(priors[0], counts, predictor.concentration)
        print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
