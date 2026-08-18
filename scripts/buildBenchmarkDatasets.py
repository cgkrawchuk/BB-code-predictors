#!/usr/bin/env python3
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bbqldpc.bicycle import buildBbCode
from bbqldpc.datasets.final import FINAL_TASKS, buildFinalDatasets
from bbqldpc.features import buildFeatureBundles
from bbqldpc.fourier import invariantCrossVector, invariantPowerMultiset, vectorDigest
from bbqldpc.types import BbCodeSpec



def fileSha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

def saveFeatureBundles(path: Path, bundles) -> None:
    offsets = [0]
    for bundle in bundles:
        offsets.append(offsets[-1] + len(bundle.crossTokens))
    values = {
        "exact": np.stack([bundle.exactFeatures for bundle in bundles]),
        "crossSummary": np.stack([bundle.crossSummaryFeatures for bundle in bundles]),
        "crossTokens": np.concatenate([bundle.crossTokens for bundle in bundles]),
        "tokenOffsets": np.asarray(offsets, dtype=np.int64),
    }
    if all(bundle.dpbrFeatures is not None for bundle in bundles):
        values["dpbr"] = np.stack([bundle.dpbrFeatures for bundle in bundles])
    np.savez_compressed(path, **values)


def buildBroad(configPath: Path, config: dict, outputDirectory: Path) -> None:
    codes = [buildBbCode(BbCodeSpec.fromDict(row)) for row in config["codes"]]
    outputDirectory.mkdir(parents=True, exist_ok=True)
    sourceFeaturePath = (configPath.parent / config["sourceFeatures"]).resolve()
    shutil.copy2(sourceFeaturePath, outputDirectory / "features.npz")
    sourceFeatures = np.load(sourceFeaturePath)
    outcomePath = (configPath.parent / config["sourceOutcomes"]).resolve()
    priorPath = (configPath.parent / config["sourcePriors"]).resolve()
    shutil.copy2(outcomePath, outputDirectory / "outcomes.npz")
    shutil.copy2(priorPath, outputDirectory / "priors.npz")
    outcomes = np.load(outcomePath)
    labels = []
    for index, code in enumerate(codes):
        failure = outcomes["failure"][index]
        fallback = outcomes["fallbackAny"][index]
        post = outcomes["failureAfterFallback"][index]
        bp = outcomes["failureBpConverged"][index]
        labels.append({
            "failures": int(failure.sum()),
            "trials": int(len(failure)),
            "ler": float(failure.mean()),
            "fallbackCount": int(fallback.sum()),
            "failureAfterFallbackCount": int(post.sum()),
            "failureBpConvergedCount": int(bp.sum()),
        })
    manifest = {
        "schemaVersion": 1,
        "name": config["name"],
        "role": config["role"],
        "description": config["description"],
        "config": str(configPath.relative_to(configPath.parents[2])),
        "codes": [code.toDict() | {"group": config["groups"][index], "era": config["codes"][index]["era"]} for index, code in enumerate(codes)],
        "labels": labels,
        "features": {"path": "features.npz", "dpbrDimensions": int(sourceFeatures["dpbr"].shape[1]), "crossSummaryDimensions": int(sourceFeatures["crossSummary"].shape[1]), "crossTokenDimensions": int(sourceFeatures["crossTokens"].shape[1])},
        "outcomes": {"path": "outcomes.npz", "trialsPerCode": int(outcomes["failure"].shape[1])},
        "priors": {"path": "priors.npz"},
        "decoder": config["decoder"],
        "provenance": {"generatedBy": "scripts/buildBenchmarkDatasets.py", "configSha256": fileSha256(configPath), "sourceFeaturesSha256": fileSha256(sourceFeaturePath), "sourceOutcomesSha256": fileSha256(outcomePath), "sourcePriorsSha256": fileSha256(priorPath)},
    }
    (outputDirectory / "dataset.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def buildCollisions(configPath: Path, config: dict, outputDirectory: Path) -> None:
    leftCodes = [buildBbCode(BbCodeSpec.fromDict(pair["left"])) for pair in config["pairs"]]
    rightCodes = [buildBbCode(BbCodeSpec.fromDict(pair["right"])) for pair in config["pairs"]]
    leftBundles = buildFeatureBundles(leftCodes)
    rightBundles = buildFeatureBundles(rightCodes)
    outputDirectory.mkdir(parents=True, exist_ok=True)
    saveFeatureBundles(outputDirectory / "leftFeatures.npz", leftBundles)
    saveFeatureBundles(outputDirectory / "rightFeatures.npz", rightBundles)
    outcomePath = (configPath.parent / config["sourceOutcomes"]).resolve()
    shutil.copy2(outcomePath, outputDirectory / "outcomes.npz")
    outcomes = np.load(outcomePath)
    offsets = outcomes["pairOffsets"]
    pairs = []
    for index, (row, leftCode, rightCode) in enumerate(zip(config["pairs"], leftCodes, rightCodes)):
        start, end = map(int, offsets[index:index + 2])
        leftFailure = outcomes["leftFailure"][start:end]
        rightFailure = outcomes["rightFailure"][start:end]
        pairs.append(row | {
            "leftCodeId": leftCode.codeId,
            "rightCodeId": rightCode.codeId,
            "trials": end - start,
            "leftLer": float(leftFailure.mean()),
            "rightLer": float(rightFailure.mean()),
            "gapRightMinusLeft": float(rightFailure.mean() - leftFailure.mean()),
            "powerMatches": bool(np.array_equal(invariantPowerMultiset(*leftCode.spec.shape, leftCode.spec.aSupport, leftCode.spec.bSupport), invariantPowerMultiset(*rightCode.spec.shape, rightCode.spec.aSupport, rightCode.spec.bSupport))),
            "crossDiffers": bool(vectorDigest(invariantCrossVector(*leftCode.spec.shape, leftCode.spec.aSupport, leftCode.spec.bSupport)) != vectorDigest(invariantCrossVector(*rightCode.spec.shape, rightCode.spec.aSupport, rightCode.spec.bSupport))),
        })
    manifest = {
        "schemaVersion": 1,
        "name": config["name"],
        "role": config["role"],
        "description": config["description"],
        "config": str(configPath.relative_to(configPath.parents[2])),
        "pairs": pairs,
        "leftFeatures": "leftFeatures.npz",
        "rightFeatures": "rightFeatures.npz",
        "outcomes": "outcomes.npz",
        "decoder": config["decoder"],
        "resolution": config["resolution"],
        "provenance": {"generatedBy": "scripts/buildBenchmarkDatasets.py", "configSha256": fileSha256(configPath), "sourceOutcomesSha256": fileSha256(outcomePath)},
    }
    (outputDirectory / "dataset.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def buildBlindspot(configPath: Path, config: dict, outputDirectory: Path) -> None:
    codes = [buildBbCode(BbCodeSpec.fromDict(row)) for row in config["codes"]]
    bundles = buildFeatureBundles(codes)
    outputDirectory.mkdir(parents=True, exist_ok=True)
    saveFeatureBundles(outputDirectory / "features.npz", bundles)
    manifest = config | {
        "codes": [code.toDict() for code in codes],
        "config": str(configPath.relative_to(configPath.parents[2])),
        "features": "features.npz",
        "powerMatches": bool(np.array_equal(invariantPowerMultiset(*codes[0].spec.shape, codes[0].spec.aSupport, codes[0].spec.bSupport), invariantPowerMultiset(*codes[1].spec.shape, codes[1].spec.aSupport, codes[1].spec.bSupport))),
        "crossDiffers": bool(vectorDigest(invariantCrossVector(*codes[0].spec.shape, codes[0].spec.aSupport, codes[0].spec.bSupport)) != vectorDigest(invariantCrossVector(*codes[1].spec.shape, codes[1].spec.aSupport, codes[1].spec.bSupport))),
        "provenance": {"generatedBy": "scripts/buildBenchmarkDatasets.py", "configSha256": fileSha256(configPath)},
    }
    (outputDirectory / "dataset.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def buildLegacyDataset(configDirectory: Path, outputRoot: Path, name: str) -> Path:
    configPath = configDirectory / f"{name}.json"
    config = json.loads(configPath.read_text())
    if name == "broadRanking":
        buildBroad(configPath, config, outputRoot / name)
    elif name == "strictCollisions":
        buildCollisions(configPath, config, outputRoot / name)
    else:
        buildBlindspot(configPath, config, outputRoot / name)
    return outputRoot / name / "dataset.json"


def main() -> None:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--configDirectory", type=Path, default=repository / "datasets" / "configs")
    parser.add_argument("--sourceRoot", type=Path, default=repository / "datasets")
    parser.add_argument("--outputRoot", type=Path, default=repository / "datasets")
    parser.add_argument(
        "--name",
        choices=["task1", "task2", "task3", "all", "broadRanking", "strictCollisions", "blindspot", "legacyAll"],
        default="all",
    )
    arguments = parser.parse_args()
    if arguments.name in (*FINAL_TASKS, "all"):
        tasks = FINAL_TASKS if arguments.name == "all" else (arguments.name,)
        for path in buildFinalDatasets(arguments.sourceRoot, arguments.outputRoot, tasks):
            print(path)
        return
    names = ("broadRanking", "strictCollisions", "blindspot") if arguments.name == "legacyAll" else (arguments.name,)
    for name in names:
        print(buildLegacyDataset(arguments.configDirectory, arguments.outputRoot, name))


if __name__ == "__main__":
    main()
