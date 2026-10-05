#!/usr/bin/env python3
from __future__ import annotations
import argparse
import numpy as np
import json
from dataclasses import asdict
from pathlib import Path
from bbqldpc.datasets.builder import buildDataset, evaluateDatasetLer, saveDataset
from bbqldpc import BbCodeSpec, buildBbCode, DatasetConfig, DecoderConfig, LerResult


def saveDpbrFeatures(lerResults: list[dict] | list[LerResult], savepath: Path):
    if isinstance(lerResults[0], LerResult):
        lerResults = [r.toDict() for r in lerResults]

    features = {
        k: np.stack([r["arrays"][k] for r in lerResults])
        for k in lerResults[0]["arrays"].keys()
    }
    summaryFeatures = {
        k: np.stack([r[k] for r in lerResults])
        for k in [
            "failures",
            "trials",
            "ler",
            "fallbackCount",
            "failureAfterFallbackCount",
            "failureBpConvergedCount",
            "syndromeInconsistencies"
        ]
    }
    features.update({
        "f": summaryFeatures["fallbackCount"] / summaryFeatures["trials"],
        "q": np.where(
            summaryFeatures["fallbackCount"] > 0,
            summaryFeatures["failureAfterFallbackCount"] / summaryFeatures["fallbackCount"],
            0,
        ),
        "b": np.where(
            (summaryFeatures["trials"] - summaryFeatures["fallbackCount"]) > 0,
            summaryFeatures["failureBpConvergedCount"] / (summaryFeatures["trials"] - summaryFeatures["fallbackCount"]),
            0,
        ),
        "ler": summaryFeatures["ler"],
    })

    for counts in [16, 64]:
        # Axis order is code, policy, trial.
        # Counts taken across policies.
        nCodes, nPolicies, nSamples = features["fallbackAny"].shape

        def _extractCounts(a):
            return a[:, :, :int(np.ceil(counts / nPolicies))].reshape(nCodes, -1)[:, :counts].sum(axis=1)

        features.update({
            f"fallback{counts}": _extractCounts(features["fallbackAny"]),
            f"faf{counts}": _extractCounts(features["failureAfterFallback"]),
            f"bp{counts}": _extractCounts(features["failureBpConverged"]),
        })

    np.savez_compressed(savepath, **features)
    return features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--output", required=True)
    parser.add_argument("--wheel")
    parser.add_argument("--codepath")
    parser.add_argument("--dpbr_only", default=False, action="store_true")
    arguments = parser.parse_args()
    raw = json.loads(Path(arguments.config).read_text())

    code_specs = json.loads(Path(arguments.codepath).read_text())
    codes = [
        buildBbCode(BbCodeSpec.fromDict(spec))
        for spec in code_specs["codes"]
    ]

    decoderRaw = raw.get("decoder", {})
    decoderConfig = DecoderConfig(**decoderRaw)
    config = DatasetConfig(
        tuple(tuple(map(int, shape)) for shape in raw["shapes"]),
        int(raw["candidatesPerShape"]),
        int(raw.get("supportWeight", 3)),
        tuple(map(int, raw.get("allowedK", [4, 8, 12, 16]))),
        int(raw.get("seed", 20260814)),
        bool(raw.get("includeLer", True)),
        decoderConfig,
        Path(arguments.wheel) if arguments.wheel else None
    )

    savePath = Path(arguments.output) / f'LER_{decoderConfig.digest()}.json'

    if arguments.dpbr_only:
        with open(savePath, "r") as f:
            allLerResults = json.load(f)
            lerResults = allLerResults["result"]
    else:
        lerResults = evaluateDatasetLer(codes, config)
        with open(savePath, "w") as f:
            json.dump({
                "result": [r.toDict() for r in lerResults],
                "graph_id": [code.codeId for code in codes],
                "config": asdict(decoderConfig),
            }, f, indent=4, sort_keys=True)

    saveDpbrFeatures(lerResults, Path(arguments.output) / f'LER_{decoderConfig.digest()}.npz')
    print(savePath)


if __name__ == "__main__":
    main()


# uv run scripts/getLERforDataset.py examples/LERconf.json --output datasets/task3 --codepath datasets/task3/codes.json
# uv run scripts/getLERforDataset.py examples/LERconf.json --output datasets/task2 --codepath datasets/task2/dataset.json
# uv run scripts/getLERforDataset.py examples/LERconf.json --output datasets/task1 --codepath datasets/task1/dataset.json


# uv run scripts/getLERforDataset.py examples/LERconf.json --output datasets/codes/sampled --codepath datasets/codes/sampled/codes.json
