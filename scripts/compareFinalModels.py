#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from bbqldpc.datasets.final import loadFinalManifest, validateFinalDataset
from bbqldpc.evaluation import bestSelectionMetrics, meanWithinGroupSpearman


def writeRows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def display(rows: list[dict]) -> None:
    fields = list(rows[0])
    widths = {field: max(len(field), *(len(str(row[field])) for row in rows)) for field in fields}
    print("  ".join(field.ljust(widths[field]) for field in fields))
    for row in rows:
        print("  ".join(str(row[field]).ljust(widths[field]) for field in fields))


def compareTask1(root: Path) -> list[dict]:
    manifest = loadFinalManifest(root, "task1")
    frozen = manifest["frozenResults"]
    rows = []
    roles = {model["id"]: model["kind"] for model in manifest["models"]}
    names = {model["id"]: model["name"] for model in manifest["models"]}
    for modelId in ("kdOverN2", "exactPairXgboost", "chainEmbedding", "graphOrbitCross", "xzOverlap2Wl", "graphOrbitBispectrum"):
        result = frozen[modelId]
        distinct = int(result["distinctPairs"])
        controls = int(result["equivalentPairs"])
        rows.append({
            "role": roles[modelId], "model": names[modelId],
            "distinctSeparated": f"{int(result['separated'])}/{distinct}",
            "equivalentFalsePositives": f"{int(result['equivalentFalsePositives'])}/{controls}" if controls else "n/a",
            "decoderSamples": 0,
        })
    effect = frozen["pairedEffectPosterior"]
    rows.insert(3, {
        "role": roles["pairedEffectPosterior"], "model": names["pairedEffectPosterior"],
        "distinctSeparated": f"behavioural AUC {effect['values']['256']:.3f}",
        "equivalentFalsePositives": "not structural", "decoderSamples": 256,
    })
    return rows


def compareTask2(root: Path) -> list[dict]:
    manifest = loadFinalManifest(root, "task2")
    values = np.load(root / "task2" / manifest["predictions"], allow_pickle=False)
    target = values["target"]
    groups = values["groups"]
    names = {model["id"]: model["name"] for model in manifest["models"]}
    roles = {model["id"]: model["kind"] for model in manifest["models"]}
    rows = [{"role": roles["kdOverN2"], "model": names["kdOverN2"], "meanSpearman": "n/a", "bestHits": "n/a", "meanRegret": "n/a", "decoderSamples": 0}]
    for modelId, arrayName, samples in (
        ("exactXgboost", "exactXgboost", 0),
        ("chainGp", "chainGp", 0),
        ("dpbr64", "dpbr64", 64),
        ("pw2Xgboost", "pw2Xgboost", 0),
        ("rawMaximumFractional", "rawMaximumFractional", 0),
    ):
        score = values[arrayName]
        metrics = bestSelectionMetrics(target, score, groups)
        rows.append({
            "role": roles[modelId], "model": names[modelId],
            "meanSpearman": f"{meanWithinGroupSpearman(target, score, groups):.3f}",
            "bestHits": f"{metrics['bestHits']}/{metrics['groups']}",
            "meanRegret": f"{metrics['meanRegret']:.6f}", "decoderSamples": samples,
        })
    return rows


def compareTask3(root: Path) -> list[dict]:
    manifest = loadFinalManifest(root, "task3")
    names = {model["id"]: model["name"] for model in manifest["models"]}
    roles = {model["id"]: model["kind"] for model in manifest["models"]}
    values = np.load(root / "task3" / manifest["predictions"], allow_pickle=False)
    target = values["target"]
    groups = values["groups"]
    rows = [{"role": roles["kdOverN2"], "model": names["kdOverN2"], "replayHits": "n/a", "meanRegret": "n/a", "prospectiveHits": "n/a", "decoderSamples": 0}]
    for modelId, samples in (
        ("exactXgboost", 0),
        ("chainGpProbabilityBest", 0),
        ("dpbr64TopOne", 64),
        ("sdmix4", 0),
    ):
        metrics = bestSelectionMetrics(target, values[modelId], groups)
        prospective = "n/a"
        if modelId == "sdmix4":
            summary = json.loads((root / "task3" / manifest["prospectiveSummary"]).read_text())
            prospective = f"{summary['all80']['bestHits']}/{summary['all80']['groups']}"
        rows.append({
            "role": roles[modelId], "model": names[modelId],
            "replayHits": f"{metrics['bestHits']}/{metrics['groups']}",
            "meanRegret": f"{metrics['meanRegret']:.6f}",
            "prospectiveHits": prospective, "decoderSamples": samples,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("1", "2", "3", "all"), default="all")
    parser.add_argument("--datasetRoot", type=Path, default=Path(__file__).resolve().parents[1] / "datasets")
    parser.add_argument("--output", type=Path, default=Path("results/finalModels"))
    arguments = parser.parse_args()
    tasks = ("1", "2", "3") if arguments.task == "all" else (arguments.task,)
    functions = {"1": compareTask1, "2": compareTask2, "3": compareTask3}
    for task in tasks:
        validateFinalDataset(arguments.datasetRoot, f"task{task}")
        rows = functions[task](arguments.datasetRoot)
        path = arguments.output / f"task{task}.csv"
        writeRows(path, rows)
        print(f"\nTask {task}")
        display(rows)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
