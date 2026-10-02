from __future__ import annotations
from collections.abc import Sequence
import numpy as np
from bbqldpc.gf2 import gf2Rank, gf2RankIntMasks, gf2RowspaceContains
from bbqldpc.groups import canonicalPair, groupAdd, groupNeg, normaliseSupport, stableCodeId
from bbqldpc.types import Automorphism, BbCodeSpec, BuiltBbCode, Point


def translationMatrix(ell: int, m: int, shift: Point) -> np.ndarray:
    groupOrder = ell * m
    matrix = np.zeros((groupOrder, groupOrder), dtype=np.uint8)
    shiftX, shiftY = shift
    for x in range(ell):
        for y in range(m):
            row = x * m + y
            column = ((x + shiftX) % ell) * m + ((y + shiftY) % m)
            matrix[row, column] = 1
    return matrix



def supportMatrix(ell: int, m: int, support: Sequence[Point]) -> np.ndarray:
    matrix = np.zeros((ell * m, ell * m), dtype=np.uint8)
    for shift in normaliseSupport(ell, m, support):
        matrix ^= translationMatrix(ell, m, shift)
    return matrix


def buildBbMatrices(ell: int, m: int, aSupport: Sequence[Point], bSupport: Sequence[Point]) -> tuple[np.ndarray, np.ndarray, int]:
    aMatrix = supportMatrix(ell, m, aSupport)
    bMatrix = supportMatrix(ell, m, bSupport)
    hx = np.hstack([aMatrix, bMatrix])
    hz = np.hstack([bMatrix.T, aMatrix.T])
    k = 2 * ell * m - gf2Rank(hx) - gf2Rank(hz)
    return hx, hz, k  # bb construction reference: https://arxiv.org/abs/2308.07915


def buildBbDirect(ell: int, m: int, aSupport: Sequence[Point], bSupport: Sequence[Point]) -> tuple[np.ndarray, np.ndarray, int]:
    aNormal = normaliseSupport(ell, m, aSupport)
    bNormal = normaliseSupport(ell, m, bSupport)
    groupOrder = ell * m
    hx = np.zeros((groupOrder, 2 * groupOrder), dtype=np.uint8)
    hz = np.zeros((groupOrder, 2 * groupOrder), dtype=np.uint8)
    for x in range(ell):
        for y in range(m):
            row = x * m + y
            groupPoint = (x, y)
            for shift in aNormal:
                translated = groupAdd(groupPoint, shift, ell, m)
                hx[row, translated[0] * m + translated[1]] ^= 1
                inverseTranslated = groupAdd(groupPoint, groupNeg(shift, ell, m), ell, m)
                hz[row, groupOrder + inverseTranslated[0] * m + inverseTranslated[1]] ^= 1
            for shift in bNormal:
                translated = groupAdd(groupPoint, shift, ell, m)
                hx[row, groupOrder + translated[0] * m + translated[1]] ^= 1
                inverseTranslated = groupAdd(groupPoint, groupNeg(shift, ell, m), ell, m)
                hz[row, inverseTranslated[0] * m + inverseTranslated[1]] ^= 1
    k = 2 * groupOrder - gf2RankIntMasks(hx) - gf2RankIntMasks(hz)
    return hx, hz, k


def verifyBbMatrices(hx: np.ndarray, hz: np.ndarray, supportWeightA: int | None = None, supportWeightB: int | None = None) -> None:
    if np.any((hx @ hz.T) & 1):
        raise AssertionError("css commutation failed")
    if supportWeightA is None:
        return
    checkWeight = supportWeightA + supportWeightB
    if not np.all(hx.sum(axis=1) == checkWeight) or not np.all(hz.sum(axis=1) == checkWeight):
        raise AssertionError("unexpected check weight")
    if (
            not np.all(np.isin(hx.sum(axis=0), [supportWeightA, supportWeightB]))
            or not np.all(np.isin(hz.sum(axis=0), [supportWeightA, supportWeightB]))
    ):
        raise AssertionError("unexpected qubit degree")


def buildBbCode(spec: BbCodeSpec, automorphisms: Sequence[Automorphism] | None = None, verify: bool = True) -> BuiltBbCode:
    aSupport = normaliseSupport(spec.ell, spec.m, spec.aSupport)
    bSupport = normaliseSupport(spec.ell, spec.m, spec.bSupport)
    normalSpec = BbCodeSpec(spec.ell, spec.m, aSupport, bSupport, spec.name)
    hx, hz, k = buildBbMatrices(spec.ell, spec.m, aSupport, bSupport)
    if verify:
        directHx, directHz, directK = buildBbDirect(spec.ell, spec.m, aSupport, bSupport)
        if not np.array_equal(hx, directHx) or not np.array_equal(hz, directHz) or k != directK:
            raise AssertionError("independent bb constructions disagree")
        verifyBbMatrices(hx, hz, len(aSupport), len(bSupport))
    canonicalSupports = canonicalPair(spec.ell, spec.m, aSupport, bSupport, automorphisms)
    return BuiltBbCode(normalSpec, hx, hz, k, stableCodeId(spec.ell, spec.m, canonicalSupports), canonicalSupports)


def hasLogicalWeightAtMostTwo(checkMatrix: np.ndarray, stabiliserMatrix: np.ndarray) -> bool:
    columnCount = checkMatrix.shape[1]
    columns = [checkMatrix[:, column].tobytes() for column in range(columnCount)]
    zeroSyndrome = bytes(checkMatrix.shape[0])
    for column, syndrome in enumerate(columns):
        if syndrome == zeroSyndrome:
            error = np.zeros(columnCount, dtype=np.uint8)
            error[column] = 1
            if not gf2RowspaceContains(stabiliserMatrix, error):
                return True
    buckets: dict[bytes, list[int]] = {}
    for column, syndrome in enumerate(columns):
        buckets.setdefault(syndrome, []).append(column)
    for bucket in buckets.values():
        for leftPosition, leftColumn in enumerate(bucket):
            for rightColumn in bucket[leftPosition + 1:]:
                error = np.zeros(columnCount, dtype=np.uint8)
                error[leftColumn] = error[rightColumn] = 1
                if not gf2RowspaceContains(stabiliserMatrix, error):
                    return True
    return False
