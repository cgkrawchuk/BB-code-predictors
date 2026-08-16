#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bbqldpc.bicycle import buildBbCode
from bbqldpc.distance import componentDistanceMitm
from bbqldpc.logicalCounts import fullMinimumPauliLogicalCount
from bbqldpc.tanner import countShortCycles
from bbqldpc.features import extractFeatureBundle
from bbqldpc.types import BbCodeSpec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate")
    parser.add_argument("--maxDistance", type=int, default=8)
    parser.add_argument("--countMinimumLogicals", action="store_true")
    arguments = parser.parse_args()
    raw = json.loads(Path(arguments.candidate).read_text())
    row = raw["codes"][0] if isinstance(raw, dict) and "codes" in raw else raw
    code = buildBbCode(BbCodeSpec.fromDict(row))
    bundle = extractFeatureBundle(code)
    xDistance = componentDistanceMitm(code.hz, code.hx, arguments.maxDistance)
    zDistance = componentDistanceMitm(code.hx, code.hz, arguments.maxDistance)
    distances = [value["distance"] for value in (xDistance, zDistance) if value["distance"] is not None]
    output = {
        "code": code.toDict(),
        "cyclesHx": list(countShortCycles(code.hx)),
        "cyclesHz": list(countShortCycles(code.hz)),
        "exactFeatureDimensions": int(bundle.exactFeatures.size),
        "crossSummaryDimensions": int(bundle.crossSummaryFeatures.size),
        "crossTokenShape": list(bundle.crossTokens.shape),
        "xDistance": xDistance,
        "zDistance": zDistance
    }
    if arguments.countMinimumLogicals and distances:
        distance = min(distances)
        if distance not in (6, 7, 8):
            raise RuntimeError("exact minimum-logical counting currently supports distance 6, 7 or 8")
        output["minimumPauliLogicals"] = fullMinimumPauliLogicalCount(code.hx, code.hz, distance, distance)
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
