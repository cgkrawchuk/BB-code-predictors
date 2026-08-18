from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np


FINAL_TASKS = ("task1", "task2", "task3")


def loadFinalManifest(datasetRoot: Path, task: str) -> dict[str, Any]:
    if task not in FINAL_TASKS:
        raise KeyError(f"unknown final benchmark {task}")
    path = Path(datasetRoot) / task / "dataset.json"
    manifest = json.loads(path.read_text())
    if manifest.get("schemaVersion") != 2 or manifest.get("task") != int(task[-1]):
        raise ValueError(f"invalid final benchmark manifest: {path}")
    return manifest


def validateFinalDataset(datasetRoot: Path, task: str) -> None:
    root = Path(datasetRoot) / task
    manifest = loadFinalManifest(datasetRoot, task)
    for key in ("predictions", "data", "pairedOutcomes", "prospectivePools", "prospectiveSummary"):
        value = manifest.get(key)
        if value is not None and not (root / value).exists():
            raise FileNotFoundError(root / value)
    predictions = manifest.get("predictions")
    if predictions:
        with np.load(root / predictions, allow_pickle=False) as values:
            if "ids" in values.files and len(values["ids"]) == 0:
                raise ValueError(f"{task} has no prediction rows")
            if "pairIds" in values.files and len(values["pairIds"]) == 0:
                raise ValueError(f"{task} has no pair predictions")


def buildFinalDataset(sourceRoot: Path, outputRoot: Path, task: str) -> Path:
    validateFinalDataset(sourceRoot, task)
    source = Path(sourceRoot) / task
    output = Path(outputRoot) / task
    if source.resolve() == output.resolve():
        return output / "dataset.json"
    output.mkdir(parents=True, exist_ok=True)
    manifest = loadFinalManifest(sourceRoot, task)
    paths = {"dataset.json"}
    for key in ("predictions", "data", "pairedOutcomes", "prospectivePools", "prospectiveSummary"):
        if manifest.get(key):
            paths.add(str(manifest[key]))
    for relative in sorted(paths):
        shutil.copy2(source / relative, output / relative)
    validateFinalDataset(outputRoot, task)
    return output / "dataset.json"


def buildFinalDatasets(sourceRoot: Path, outputRoot: Path, tasks: tuple[str, ...] = FINAL_TASKS) -> list[Path]:
    return [buildFinalDataset(sourceRoot, outputRoot, task) for task in tasks]
