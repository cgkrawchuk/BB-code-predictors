from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np


FINAL_TASKS = ("task1", "task2", "task3")
_MANIFEST_FILE_KEYS = (
    "predictions",
    "data",
    "pairedOutcomes",
    "dpbrTrainingData",
    "trainingData",
    "replayData",
    "codes",
    "prospectivePools",
    "prospectiveSelections",
    "prospectiveSummary",
)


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
    for key in _MANIFEST_FILE_KEYS:
        value = manifest.get(key)
        if isinstance(value, str) and not (root / value).exists():
            raise FileNotFoundError(root / value)
    predictions = manifest.get("predictions")
    if predictions:
        with np.load(root / predictions, allow_pickle=False) as values:
            if "ids" in values.files and len(values["ids"]) == 0:
                raise ValueError(f"{task} has no prediction rows")
            if "pairIds" in values.files and len(values["pairIds"]) == 0:
                raise ValueError(f"{task} has no pair predictions")
    if task == "task3":
        with np.load(root / manifest["trainingData"], allow_pickle=False) as values:
            if not {"ids", "exact", "expansion", "chain", "target"}.issubset(values.files):
                raise ValueError("Task 3 trainingData is missing model inputs or targets")
        with np.load(root / manifest["replayData"], allow_pickle=False) as values:
            if not {"ids", "exact", "expansion", "chain", "target", "sourceIndex"}.issubset(values.files):
                raise ValueError("Task 3 replayData is missing model inputs or targets")


def buildFinalDataset(sourceRoot: Path, outputRoot: Path, task: str) -> Path:
    validateFinalDataset(sourceRoot, task)
    source = Path(sourceRoot) / task
    output = Path(outputRoot) / task
    if source.resolve() == output.resolve():
        return output / "dataset.json"
    output.mkdir(parents=True, exist_ok=True)
    manifest = loadFinalManifest(sourceRoot, task)
    paths = {"dataset.json"}
    for key in _MANIFEST_FILE_KEYS:
        if isinstance(manifest.get(key), str):
            paths.add(str(manifest[key]))
    for relative in sorted(paths):
        shutil.copy2(source / relative, output / relative)
    validateFinalDataset(outputRoot, task)
    return output / "dataset.json"


def buildFinalDatasets(sourceRoot: Path, outputRoot: Path, tasks: tuple[str, ...] = FINAL_TASKS) -> list[Path]:
    return [buildFinalDataset(sourceRoot, outputRoot, task) for task in tasks]
