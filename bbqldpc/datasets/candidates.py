from __future__ import annotations
from collections import defaultdict
import networkx as nx
import numpy as np

from bbqldpc.bicycle import buildBbCode
from bbqldpc.tanner import buildTypedTannerGraph, countShortCycles, exactClosedWalkSignature, graphsAreIsomorphic, swapCheckKinds, wlHash
from bbqldpc.groups import enumerateAutomorphisms
from bbqldpc.types import BbCodeSpec, BuiltBbCode


def sampleSupport(ell: int, m: int, weight: int, randomGenerator: np.random.Generator) -> tuple[tuple[int, int], ...]:
    selected = randomGenerator.choice(ell * m, size=weight, replace=False)
    return tuple(sorted((int(value) // m, int(value) % m) for value in selected))


def sampleCandidatePool(shapes: tuple[tuple[int, int], ...] | list[tuple[int, int]], candidatesPerShape: int, supportWeight: int = 3, allowedK: tuple[int, ...] | set[int] = (4, 8, 12, 16), seed: int = 20260814, maxAttemptsFactor: int = 200) -> list[BuiltBbCode]:
    randomGenerator = np.random.Generator(np.random.PCG64(seed))
    allowedSet = set(map(int, allowedK))
    output: list[BuiltBbCode] = []
    for ell, m in shapes:
        automorphisms = enumerateAutomorphisms(ell, m)
        seen: set[tuple[tuple[int, int], str]] = set()
        shapeCodes = []
        attempts = 0
        while len(shapeCodes) < candidatesPerShape and attempts < candidatesPerShape * maxAttemptsFactor:
            attempts += 1
            spec = BbCodeSpec(ell, m, sampleSupport(ell, m, supportWeight, randomGenerator), sampleSupport(ell, m, supportWeight, randomGenerator))
            code = buildBbCode(spec, automorphisms)
            identity = (code.spec.shape, code.codeId)
            if code.k not in allowedSet or identity in seen:
                continue
            seen.add(identity)
            shapeCodes.append(code)
        if len(shapeCodes) < candidatesPerShape:
            raise RuntimeError(f"only found {len(shapeCodes)} candidates for {ell}x{m}")
        output.extend(shapeCodes)
    return output


def graphBucket(code: BuiltBbCode) -> tuple[int, int, tuple[tuple[int, int], ...], tuple[int, ...], str]:
    cycles = tuple(sorted((countShortCycles(code.hx), countShortCycles(code.hz))))
    graph = buildTypedTannerGraph(code.hx, code.hz)
    canonicalHash = min(wlHash(graph), wlHash(swapCheckKinds(graph)))
    return code.n, code.k, cycles, exactClosedWalkSignature(code.hx, code.hz), canonicalHash


def removeGraphDuplicates(codes: list[BuiltBbCode], allowCheckSwap: bool = True) -> list[BuiltBbCode]:
    buckets: dict[tuple[int, int, tuple[tuple[int, int], ...], tuple[int, ...], str], list[BuiltBbCode]] = defaultdict(list)
    for code in codes:
        buckets[graphBucket(code)].append(code)
    output = []
    for bucketCodes in buckets.values():
        representatives: list[tuple[BuiltBbCode, nx.Graph]] = []
        for code in bucketCodes:
            graph = buildTypedTannerGraph(code.hx, code.hz)
            if any(graphsAreIsomorphic(graph, representativeGraph, allowCheckSwap) for _, representativeGraph in representatives):
                continue
            representatives.append((code, graph))
        output.extend(code for code, _ in representatives)
    return output
