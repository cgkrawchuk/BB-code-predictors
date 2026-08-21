from pathlib import Path

import numpy as np

from bbqldpc.bicycle import buildBbCode
from bbqldpc.datasets.final import FINAL_TASKS, loadFinalManifest, validateFinalDataset
from bbqldpc.discrimination import combinedKdOverN2, xzOverlap2WlSeparates
from bbqldpc.selection import winnerProbabilities
from bbqldpc.types import BbCodeSpec


REPOSITORY = Path(__file__).resolve().parents[1]


def testFinalDatasetsContainOnlySelectedModels() -> None:
    expected = {
        "task1": {"kdOverN2", "exactPairXgboost", "chainEmbedding", "pairedEffectPosterior", "graphOrbitCross", "xzOverlap2Wl", "graphOrbitBispectrum"},
        "task2": {"kdOverN2", "exactXgboost", "chainGp", "dpbr64", "pw2Xgboost", "rawMaximumFractional"},
        "task3": {"kdOverN2", "exactXgboost", "chainGpProbabilityBest", "dpbr64TopOne", "sdmix4"},
    }
    for task in FINAL_TASKS:
        validateFinalDataset(REPOSITORY / "datasets", task)
        manifest = loadFinalManifest(REPOSITORY / "datasets", task)
        assert {model["id"] for model in manifest["models"]} == expected[task]


def testCleanCodeRecordsOmitLegacyTags() -> None:
    forbidden = {"tag", "tags", "role", "era", "source", "family", "canonicalName"}
    for task in ("task1", "task2"):
        manifest = loadFinalManifest(REPOSITORY / "datasets", task)
        assert all(not forbidden.intersection(code) for code in manifest["codes"])


def testCombinedKdOverN2() -> None:
    assert np.isclose(combinedKdOverN2(4, 8, 72), 32 / 72 ** 2)
    assert np.isnan(combinedKdOverN2(4, None, 72))


def testWinnerProbabilitiesNormaliseWithinPools() -> None:
    scores = np.asarray([[0.2, 0.1, 0.5, 0.6], [0.3, 0.4, 0.1, 0.2]])
    groups = np.asarray(["a", "a", "b", "b"])
    probabilities = winnerProbabilities(scores, groups)
    for row in probabilities:
        assert np.isclose(row[:2].sum(), 1.0)
        assert np.isclose(row[2:].sum(), 1.0)


def testOverlapFingerprintDoesNotSeparateIdenticalCodes() -> None:
    code = buildBbCode(BbCodeSpec(3, 3, ((0, 0), (1, 0), (0, 1)), ((0, 0), (1, 1), (2, 0))))
    assert not xzOverlap2WlSeparates(code, code)


def testTask3TrainingReplayAndProspectiveDataAreComplete() -> None:
    manifest = loadFinalManifest(REPOSITORY / "datasets", "task3")
    taskDirectory = REPOSITORY / "datasets" / "task3"
    training = np.load(taskDirectory / manifest["trainingData"], allow_pickle=False)
    replay = np.load(taskDirectory / manifest["replayData"], allow_pickle=False)
    predictions = np.load(taskDirectory / manifest["predictions"], allow_pickle=False)
    prospective = np.load(taskDirectory / manifest["prospectivePools"], allow_pickle=False)
    assert len(training["ids"]) == 192
    assert len(replay["ids"]) == 336
    assert np.array_equal(replay["ids"].astype(str), predictions["ids"].astype(str))
    assert np.array_equal(replay["target"], predictions["target"])
    assert len(prospective["ids"]) == 960
    assert manifest["prospectiveLabelsAvailable"] is False


def testTask3ProspectiveCodeIdsMatchFeatureIds() -> None:
    import json

    taskDirectory = REPOSITORY / "datasets" / "task3"
    records = json.loads((taskDirectory / "codes.json").read_text())
    prospective = np.load(taskDirectory / "prospectivePools.npz", allow_pickle=False)
    assert [record["id"] for record in records["codes"]] == prospective["ids"].astype(str).tolist()


def testTrackedModelIndexIsComplete() -> None:
    import hashlib
    import json

    modelRoot = REPOSITORY / "models" / "final"
    index = json.loads((modelRoot / "MODEL_INDEX.json").read_text())
    indexed = {row["path"]: row["sha256"] for row in index["models"]}
    actual = {path.relative_to(modelRoot).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in modelRoot.rglob("*.joblib")}
    assert indexed == actual
