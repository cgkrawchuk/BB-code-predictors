from __future__ import annotations
import hashlib
import importlib.machinery
import importlib.metadata
import sys
import types
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any
import numpy as np

from bbqldpc.gf2 import gf2Nullspace
from bbqldpc.types import BuiltBbCode, DecoderConfig, LerResult


def errorStreamDigest(errorX: np.ndarray, errorZ: np.ndarray, values: tuple[int | float, ...]) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(values, dtype="<f8").tobytes())
    digest.update(errorX.tobytes())
    digest.update(errorZ.tobytes())
    return digest.hexdigest()


def sampleDepolarisingErrors(n: int, trials: int, physicalErrorRate: float, seed: int) -> tuple[np.ndarray, np.ndarray, str]:
    randomGenerator = np.random.Generator(np.random.PCG64(seed))
    active = randomGenerator.random((trials, n)) < physicalErrorRate
    pauli = np.zeros((trials, n), dtype=np.uint8)
    pauli[active] = randomGenerator.integers(1, 4, size=int(active.sum()), dtype=np.uint8)
    errorX = ((pauli == 1) | (pauli == 2)).astype(np.uint8)
    errorZ = ((pauli == 2) | (pauli == 3)).astype(np.uint8)
    return errorX, errorZ, errorStreamDigest(errorX, errorZ, (n, trials, physicalErrorRate, seed))


def sampleFixedWeightErrors(n: int, trials: int, weight: int, seed: int) -> tuple[np.ndarray, np.ndarray, str]:
    randomGenerator = np.random.Generator(np.random.PCG64(seed))
    errorX = np.zeros((trials, n), dtype=np.uint8)
    errorZ = np.zeros_like(errorX)
    for trial in range(trials):
        support = randomGenerator.choice(n, size=weight, replace=False)
        pauli = randomGenerator.integers(1, 4, size=weight, dtype=np.uint8)
        errorX[trial, support] = pauli != 3
        errorZ[trial, support] = pauli != 1
    if np.any(np.sum(errorX | errorZ, axis=1) != weight):
        raise AssertionError("fixed-weight sampler changed the requested weight")
    return errorX, errorZ, errorStreamDigest(errorX, errorZ, (n, trials, weight, seed))


def buildRelabellingPolicies(n: int, policyCount: int = 4, seed: int | None = None) -> list[dict[str, np.ndarray | str]]:
    checkCount = n // 2
    randomGenerator = np.random.Generator(np.random.PCG64(seed if seed is not None else 202608140000 + n))
    policies = [
        {"name": "identity", "rowOrder": np.arange(checkCount), "columnOrder": np.arange(n)},
        {"name": "reverseColumns", "rowOrder": np.arange(checkCount), "columnOrder": np.arange(n - 1, -1, -1)},
        {"name": "reverseRows", "rowOrder": np.arange(checkCount - 1, -1, -1), "columnOrder": np.arange(n)},
        {"name": "randomBoth0", "rowOrder": randomGenerator.permutation(checkCount), "columnOrder": randomGenerator.permutation(n)},
    ]
    while len(policies) < policyCount:
        index = len(policies) - 3
        policies.append({"name": f"randomBoth{index}", "rowOrder": randomGenerator.permutation(checkCount), "columnOrder": randomGenerator.permutation(n)})
    return policies[:policyCount]


expectedVersion = "2.4.1"
expectedWheelSha256 = "9a77bcfd3570bc3cda0c429ba9e5b3a4404c422228d3b6fcc1b0e7dee6493cdf"


def fileSha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def extractWheel(wheelPath: Path, targetPath: Path, expectedSha256: str = expectedWheelSha256) -> None:
    if fileSha256(wheelPath) != expectedSha256:
        raise RuntimeError("ldpc wheel sha256 mismatch")
    targetPath.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(wheelPath) as archive:
        archive.extractall(targetPath)


def loadBpLsdDecoder(wheelPath: Path | None = None, targetPath: Path | None = None, requiredVersion: str = expectedVersion) -> tuple[type[Any], dict[str, str]]:
    try:
        from ldpc.bplsd_decoder import BpLsdDecoder
        version = importlib.metadata.version("ldpc")
        if version != requiredVersion:
            raise RuntimeError(f"expected ldpc {requiredVersion}, found {version}")
        if BpLsdDecoder.__module__ != "ldpc.bplsd_decoder._bplsd_decoder":
            raise RuntimeError("bp-lsd decoder is not the compiled class")
        return BpLsdDecoder, {"package": "ldpc", "version": version, "class": f"{BpLsdDecoder.__module__}.{BpLsdDecoder.__name__}"}
    except (ImportError, ModuleNotFoundError):
        pass
    if wheelPath is None:
        raise RuntimeError("ldpc is not installed; pass wheelPath for an offline load")
    wheelPath = Path(wheelPath)
    targetPath = Path(targetPath or Path.home() / ".cache" / "bbqldpc" / f"ldpc-{requiredVersion}")
    metadataPath = targetPath / f"ldpc-{requiredVersion}.dist-info" / "METADATA"
    if not metadataPath.exists():
        extractWheel(wheelPath, targetPath)
    packageRoot = targetPath / "ldpc"
    extensionFiles = list((packageRoot / "bplsd_decoder").glob("_bplsd_decoder*.so"))
    if not extensionFiles:
        raise RuntimeError("compiled bp-lsd extension was not found in the wheel")
    package = types.ModuleType("ldpc")
    package.__path__ = [str(packageRoot)]
    package.__package__ = "ldpc"
    package.__spec__ = importlib.machinery.ModuleSpec("ldpc", loader=None, is_package=True)
    package.__spec__.submodule_search_locations = [str(packageRoot)]
    package.__version__ = requiredVersion
    sys.modules["ldpc"] = package
    from ldpc.bplsd_decoder import BpLsdDecoder
    if BpLsdDecoder.__module__ != "ldpc.bplsd_decoder._bplsd_decoder":
        raise RuntimeError("bp-lsd decoder is not the compiled class")
    return BpLsdDecoder, {"package": "ldpc", "version": requiredVersion, "class": f"{BpLsdDecoder.__module__}.{BpLsdDecoder.__name__}", "wheel": str(wheelPath), "wheelSha256": fileSha256(wheelPath), "target": str(targetPath)}


def makeBpLsdDecoder(decoderClass: type[Any], checkMatrix: np.ndarray, componentErrorRate: float, maxIterations: int, lsdOrder: int, serialOrder: Sequence[int] | None = None) -> Any:
    order = list(range(checkMatrix.shape[1])) if serialOrder is None else list(map(int, serialOrder))
    return decoderClass(checkMatrix, error_rate=componentErrorRate, bp_method="product_sum", max_iter=maxIterations, schedule="serial", serial_schedule_order=order, bits_per_step=1, lsd_method="lsd_cs", lsd_order=lsdOrder, always_run_lsd=False)  # bp+lsd reference: https://arxiv.org/abs/2406.18655


def residualIsLogical(residual: np.ndarray, rowspaceDual: np.ndarray) -> bool:
    return bool(np.any((rowspaceDual @ residual) & 1))


def runCodeTrials(code: BuiltBbCode, errorStreams: list[tuple[np.ndarray, np.ndarray]], policies: list[dict[str, np.ndarray | str]], config: DecoderConfig, decoderClass: type[Any]) -> LerResult:
    if len(errorStreams) != len(policies):
        raise ValueError("one error stream is required for each policy")
    trials = int(errorStreams[0][0].shape[0])
    policyCount = len(policies)
    arrays = {name: np.zeros((policyCount, trials), dtype=np.uint8) for name in ("failure", "fallbackAny", "failureBpConverged", "failureAfterFallback", "fallbackRescued", "failureX", "failureZ", "convergedX", "convergedZ")}
    arrays["iterationsX"] = np.zeros((policyCount, trials), dtype=np.uint16)
    arrays["iterationsZ"] = np.zeros((policyCount, trials), dtype=np.uint16)
    syndromeInconsistencies = 0
    componentErrorRate = 2.0 * config.physicalErrorRate / 3.0
    policyResults = []
    for policyIndex, (policy, errors) in enumerate(zip(policies, errorStreams)):
        rowOrder = np.asarray(policy["rowOrder"], dtype=int)
        columnOrder = np.asarray(policy["columnOrder"], dtype=int)
        hx = code.hx[rowOrder][:, columnOrder]
        hz = code.hz[rowOrder][:, columnOrder]
        errorX = errors[0][:, columnOrder]
        errorZ = errors[1][:, columnOrder]
        decoderX = makeBpLsdDecoder(decoderClass, hz, componentErrorRate, config.maxIterations, config.lsdOrder)
        decoderZ = makeBpLsdDecoder(decoderClass, hx, componentErrorRate, config.maxIterations, config.lsdOrder)
        dualHx = gf2Nullspace(hx)
        dualHz = gf2Nullspace(hz)
        for trial in range(trials):
            syndromeX = (hz @ errorX[trial]) & 1
            syndromeZ = (hx @ errorZ[trial]) & 1
            correctionX = np.asarray(decoderX.decode(syndromeX), dtype=np.uint8)
            convergedX = bool(decoderX.converge)
            iterationsX = int(decoderX.iter)
            correctionZ = np.asarray(decoderZ.decode(syndromeZ), dtype=np.uint8)
            convergedZ = bool(decoderZ.converge)
            iterationsZ = int(decoderZ.iter)
            syndromeInconsistencies += int(np.any(((hz @ correctionX) & 1) != syndromeX))
            syndromeInconsistencies += int(np.any(((hx @ correctionZ) & 1) != syndromeZ))
            failureX = residualIsLogical(errorX[trial] ^ correctionX, dualHx)
            failureZ = residualIsLogical(errorZ[trial] ^ correctionZ, dualHz)
            failure = failureX or failureZ
            fallback = not (convergedX and convergedZ)
            arrays["failure"][policyIndex, trial] = failure
            arrays["fallbackAny"][policyIndex, trial] = fallback
            arrays["failureBpConverged"][policyIndex, trial] = failure and not fallback
            arrays["failureAfterFallback"][policyIndex, trial] = failure and fallback
            arrays["fallbackRescued"][policyIndex, trial] = fallback and not failure
            arrays["failureX"][policyIndex, trial] = failureX
            arrays["failureZ"][policyIndex, trial] = failureZ
            arrays["convergedX"][policyIndex, trial] = convergedX
            arrays["convergedZ"][policyIndex, trial] = convergedZ
            arrays["iterationsX"][policyIndex, trial] = iterationsX
            arrays["iterationsZ"][policyIndex, trial] = iterationsZ
        policyResults.append({"name": str(policy["name"]), "failures": int(arrays["failure"][policyIndex].sum()), "trials": trials, "ler": float(arrays["failure"][policyIndex].mean()), "fallbackRate": float(arrays["fallbackAny"][policyIndex].mean())})
    if syndromeInconsistencies:
        raise AssertionError(f"decoder returned {syndromeInconsistencies} syndrome-inconsistent corrections")
    if not np.array_equal(arrays["failure"], arrays["failureBpConverged"] | arrays["failureAfterFallback"]):
        raise AssertionError("decoder-stage partition failed")
    totalTrials = int(arrays["failure"].size)
    return LerResult(int(arrays["failure"].sum()), totalTrials, float(arrays["failure"].mean()), int(arrays["fallbackAny"].sum()), int(arrays["failureAfterFallback"].sum()), int(arrays["failureBpConverged"].sum()), syndromeInconsistencies, policyResults, arrays)


def evaluateLer(code: BuiltBbCode, config: DecoderConfig = DecoderConfig(), wheelPath: Path | None = None, decoderClass: type[Any] | None = None, errorStreams: list[tuple[np.ndarray, np.ndarray]] | None = None, policies: list[dict[str, np.ndarray | str]] | None = None) -> LerResult:
    policies = policies or buildRelabellingPolicies(code.n, config.policyCount, config.seed + code.n)
    if errorStreams is None:
        seeds = [config.seed + 1_000_003 * index if config.independentPolicyStreams else config.seed for index in range(len(policies))]
        generated = [sampleDepolarisingErrors(code.n, config.trialsPerPolicy, config.physicalErrorRate, seed) for seed in seeds]
        errorStreams = [(errorX, errorZ) for errorX, errorZ, _ in generated]
    if decoderClass is None:
        decoderClass = loadBpLsdDecoder(wheelPath=wheelPath)[0]
    return runCodeTrials(code, errorStreams, policies, config, decoderClass)


def evaluateFixedWeight(code: BuiltBbCode, weight: int, config: DecoderConfig = DecoderConfig(), wheelPath: Path | None = None, decoderClass: type[Any] | None = None) -> LerResult:
    policies = buildRelabellingPolicies(code.n, config.policyCount, config.seed + code.n + weight)
    generated = [sampleFixedWeightErrors(code.n, config.trialsPerPolicy, weight, config.seed + weight * 1_000_003 + index * 10_000_019) for index in range(len(policies))]
    errorStreams = [(errorX, errorZ) for errorX, errorZ, _ in generated]
    if decoderClass is None:
        decoderClass = loadBpLsdDecoder(wheelPath=wheelPath)[0]
    return runCodeTrials(code, errorStreams, policies, config, decoderClass)


def getPairedTrialData(
        leftCode: BuiltBbCode, rightCode: BuiltBbCode, 
        config: DecoderConfig = DecoderConfig(), 
        wheelPath: Path | None = None, 
        decoderClass: type[Any] | None = None
) -> tuple[LerResult, LerResult]:
    if leftCode.n != rightCode.n:
        raise ValueError("No paired trials for inequivalent n")
    
    policies = buildRelabellingPolicies(leftCode.n, config.policyCount, config.seed + leftCode.n)
    generated = [sampleDepolarisingErrors(leftCode.n, config.trialsPerPolicy, config.physicalErrorRate, config.seed + 1_000_003 + index * 10_000_019) for index in range(len(policies))]
    errorStreams = [(errorX, errorZ) for errorX, errorZ, _ in generated]
    if decoderClass is None:
        decoderClass = loadBpLsdDecoder(wheelPath=wheelPath)[0]
    leftTrials = runCodeTrials(leftCode, errorStreams, policies, config, decoderClass)
    rightTrials = runCodeTrials(rightCode, errorStreams, policies, config, decoderClass)
    return leftTrials, rightTrials
