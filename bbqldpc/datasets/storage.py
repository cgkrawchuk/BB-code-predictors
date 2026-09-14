from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
from bbqldpc.types import BuiltBbCode, FeatureBundle, LerResult


def saveDataset(outputDirectory: Path, codes: list[BuiltBbCode], featureBundles: list[FeatureBundle], lerResults: list[LerResult | None]) -> tuple[Path, Path]:
    outputDirectory = Path(outputDirectory)
    outputDirectory.mkdir(parents=True, exist_ok=True)
    tokenOffsets = [0]
    for bundle in featureBundles:
        tokenOffsets.append(tokenOffsets[-1] + len(bundle.crossTokens))
    featurePath = outputDirectory / "features.npz"
    featureValues: dict[str, Any] = {
        "exact": np.stack([bundle.exactFeatures for bundle in featureBundles]),
        "crossSummary": np.stack([bundle.crossSummaryFeatures for bundle in featureBundles]),
        "crossTokens": np.concatenate([bundle.crossTokens for bundle in featureBundles]),
        "tokenOffsets": np.asarray(tokenOffsets, dtype=np.int32)
    }
    if all(bundle.dpbrFeatures is not None for bundle in featureBundles):
        featureValues["dpbr"] = np.stack([bundle.dpbrFeatures for bundle in featureBundles])
    if all(result is not None and result.arrays is not None for result in lerResults):
        featureValues["outcomes"] = np.stack([result.arrays["failure"] for result in lerResults if result is not None])
    np.savez_compressed(featurePath, **featureValues)
    manifest = {
        "schemaVersion": 1,
        "codes": [code.toDict() for code in codes],
        "labels": [result.toDict() if result is not None else None for result in lerResults],
        "features": {
            "path": featurePath.name,
            "exactDimensions": int(featureBundles[0].exactFeatures.size),
            "crossSummaryDimensions": int(featureBundles[0].crossSummaryFeatures.size),
            "crossTokenDimensions": int(featureBundles[0].crossTokens.shape[1])
        }
    }
    manifestPath = outputDirectory / "dataset.json"
    manifestPath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifestPath, featurePath


def loadFeatureBundles(featurePath: Path, metadata: list[dict[str, Any]] | None = None) -> list[FeatureBundle]:
    values = np.load(featurePath)
    offsets = values["tokenOffsets"]
    metadata = metadata or [{} for _ in range(len(offsets) - 1)]
    return [
        FeatureBundle(
            values["exact"][index],
            values["crossSummary"][index],
            values["crossTokens"][offsets[index]:offsets[index + 1]], metadata[index],
            values["dpbr"][index] if "dpbr" in values.files else None
        ) for index in range(len(offsets) - 1)
    ]
