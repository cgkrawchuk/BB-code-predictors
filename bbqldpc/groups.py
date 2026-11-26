from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from collections.abc import Sequence

from bbqldpc.types import Automorphism, Point, Support


def invariantFactors(ell: int, m: int) -> tuple[int, int]:
    if ell <= 0 or m <= 0:
        raise ValueError("group periods must be positive")
    return math.gcd(ell, m), math.lcm(ell, m)


def groupAdd(left: Point, right: Point, ell: int, m: int) -> Point:
    return (left[0] + right[0]) % ell, (left[1] + right[1]) % m


def groupNeg(point: Point, ell: int, m: int) -> Point:
    return (-point[0]) % ell, (-point[1]) % m


def scalarMultiply(value: int, point: Point, ell: int, m: int) -> Point:
    return (value * point[0]) % ell, (value * point[1]) % m


def enumerateSurjectiveHomomorphisms(domain: tuple[int, int], target: tuple[int, int]) -> list[Automorphism]:
    domainEll, domainM = domain
    targetEll, targetM = target
    targetPoints = [(x, y) for x in range(targetEll) for y in range(targetM)]
    maps: list[Automorphism] = []
    for firstImage in targetPoints:
        if scalarMultiply(domainEll, firstImage, targetEll, targetM) != (0, 0):
            continue
        for secondImage in targetPoints:
            if scalarMultiply(domainM, secondImage, targetEll, targetM) != (0, 0):
                continue
            generated = {groupAdd(scalarMultiply(a, firstImage, targetEll, targetM), scalarMultiply(b, secondImage, targetEll, targetM), targetEll, targetM) for a in range(domainEll) for b in range(domainM)}
            if len(generated) == targetEll * targetM:
                maps.append((firstImage, secondImage))
    return maps


@lru_cache(maxsize=None)
def enumerateAutomorphisms(ell: int, m: int) -> tuple[Automorphism, ...]:
    return tuple(enumerateSurjectiveHomomorphisms((ell, m), (ell, m)))


def applyHomomorphism(mapping: Automorphism, point: Point, target: tuple[int, int]) -> Point:
    ell, m = target
    firstImage, secondImage = mapping
    return groupAdd(scalarMultiply(point[0], firstImage, ell, m), scalarMultiply(point[1], secondImage, ell, m), ell, m)


def normaliseSupport(ell: int, m: int, support: Sequence[Point]) -> Support:
    points = tuple((int(x) % ell, int(y) % m) for x, y in support)
    if len(set(points)) != len(points):
        raise ValueError("support contains repeated group elements")
    return tuple(sorted(points))


def canonicalSupport(ell: int, m: int, support: Sequence[Point]) -> Support:
    points = normaliseSupport(ell, m, support)
    return min(tuple(sorted(((x - originX) % ell, (y - originY) % m) for x, y in points)) for originX, originY in points)


def canonicalPairBasic(ell: int, m: int, aSupport: Sequence[Point], bSupport: Sequence[Point]) -> tuple[Support, Support]:
    ordered = sorted((canonicalSupport(ell, m, aSupport), canonicalSupport(ell, m, bSupport)))
    return ordered[0], ordered[1]


def canonicalPair(ell: int, m: int, aSupport: Sequence[Point], bSupport: Sequence[Point], automorphisms: Sequence[Automorphism] | None = None) -> tuple[Support, Support]:
    available = list(automorphisms) if automorphisms is not None else enumerateAutomorphisms(ell, m)
    if not available:
        raise RuntimeError("automorphism enumeration returned no identity")
    return min(canonicalPairBasic(ell, m, [applyHomomorphism(mapping, point, (ell, m)) for point in aSupport], [applyHomomorphism(mapping, point, (ell, m)) for point in bSupport]) for mapping in available)


def stableCodeId(ell: int, m: int, canonicalSupports: tuple[Support, Support]) -> str:
    payload = json.dumps({"shape": [ell, m], "canonical": canonicalSupports}, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


def mapSupportsToSortedFactors(ell: int, m: int, aSupport: Sequence[Point], bSupport: Sequence[Point]) -> tuple[int, int, Sequence[Point], Sequence[Point]]:
    # Lexicographic ordering of the factors. (Not computing the invariant factors)
    if ell < m:
        return ell, m, aSupport, bSupport

    return m, ell, tuple((y, x) for (x, y) in aSupport), tuple((y,x) for (x,y) in bSupport)
