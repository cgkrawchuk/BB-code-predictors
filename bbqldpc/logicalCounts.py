from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
from numba import njit

from bbqldpc.gf2 import asBinary, gf2Nullspace, gf2Rref, gf2RowspaceContains


@dataclass(frozen=True)
class LogicalCount:
    distance: int
    count: int
    decompositionCount: int
    witness: tuple[int, ...] | None


def columnMasksUint64(matrix: np.ndarray) -> np.ndarray:
    matrix = asBinary(matrix)
    if matrix.shape[0] > 63:
        raise ValueError("uint64 signatures support at most 63 rows")
    output = np.zeros(matrix.shape[1], dtype=np.uint64)
    for column in range(matrix.shape[1]):
        value = np.uint64(0)
        for row in np.flatnonzero(matrix[:, column]):
            value |= np.uint64(1) << np.uint64(int(row))
        output[column] = value
    return output


@njit(cache=True)
def subsetsThree(syndromeColumns: np.ndarray, signatureColumns: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(syndromeColumns)
    size = n * (n - 1) * (n - 2) // 6
    syndromes = np.empty(size, dtype=np.uint64)
    signatures = np.empty(size, dtype=np.uint64)
    lowMasks = np.empty(size, dtype=np.uint64)
    highMasks = np.empty(size, dtype=np.uint64)
    position = 0
    for first in range(n):
        for second in range(first + 1, n):
            for third in range(second + 1, n):
                syndromes[position] = syndromeColumns[first] ^ syndromeColumns[second] ^ syndromeColumns[third]
                signatures[position] = signatureColumns[first] ^ signatureColumns[second] ^ signatureColumns[third]
                lowMask = np.uint64(0)
                highMask = np.uint64(0)
                for bit in (first, second, third):
                    if bit < 64:
                        lowMask |= np.uint64(1) << np.uint64(bit)
                    else:
                        highMask |= np.uint64(1) << np.uint64(bit - 64)
                lowMasks[position] = lowMask
                highMasks[position] = highMask
                position += 1
    return syndromes, signatures, lowMasks, highMasks


@njit(cache=True)
def subsetsFour(syndromeColumns: np.ndarray, signatureColumns: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(syndromeColumns)
    size = n * (n - 1) * (n - 2) * (n - 3) // 24
    syndromes = np.empty(size, dtype=np.uint64)
    signatures = np.empty(size, dtype=np.uint64)
    lowMasks = np.empty(size, dtype=np.uint64)
    highMasks = np.empty(size, dtype=np.uint64)
    position = 0
    for first in range(n):
        for second in range(first + 1, n):
            for third in range(second + 1, n):
                for fourth in range(third + 1, n):
                    syndromes[position] = syndromeColumns[first] ^ syndromeColumns[second] ^ syndromeColumns[third] ^ syndromeColumns[fourth]
                    signatures[position] = signatureColumns[first] ^ signatureColumns[second] ^ signatureColumns[third] ^ signatureColumns[fourth]
                    lowMask = np.uint64(0)
                    highMask = np.uint64(0)
                    for bit in (first, second, third, fourth):
                        if bit < 64:
                            lowMask |= np.uint64(1) << np.uint64(bit)
                        else:
                            highMask |= np.uint64(1) << np.uint64(bit - 64)
                    lowMasks[position] = lowMask
                    highMasks[position] = highMask
                    position += 1
    return syndromes, signatures, lowMasks, highMasks


def sortSubsetTable(table: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
    order = np.argsort(table[0], kind="stable")
    return tuple(array[order] for array in table)


def supportFromMasks(lowMask: int, highMask: int, n: int) -> tuple[int, ...]:
    return tuple(bit for bit in range(n) if (((lowMask >> bit) & 1) if bit < 64 else ((highMask >> (bit - 64)) & 1)))


def groupEnd(values: np.ndarray, start: int) -> int:
    end = start + 1
    while end < len(values) and values[end] == values[start]:
        end += 1
    return end


def differentSignaturePairsCross(leftSignatures: np.ndarray, rightSignatures: np.ndarray) -> int:
    total = len(leftSignatures) * len(rightSignatures)
    leftUnique, leftCounts = np.unique(leftSignatures, return_counts=True)
    rightUnique, rightCounts = np.unique(rightSignatures, return_counts=True)
    leftIndex = rightIndex = equal = 0
    while leftIndex < len(leftUnique) and rightIndex < len(rightUnique):
        if leftUnique[leftIndex] < rightUnique[rightIndex]:
            leftIndex += 1
        elif rightUnique[rightIndex] < leftUnique[leftIndex]:
            rightIndex += 1
        else:
            equal += int(leftCounts[leftIndex]) * int(rightCounts[rightIndex])
            leftIndex += 1
            rightIndex += 1
    return total - equal


def firstDifferent(leftSignatures: np.ndarray, rightSignatures: np.ndarray, sameTable: bool) -> tuple[int, int] | None:
    if sameTable:
        if len(leftSignatures) < 2:
            return None
        for index in range(1, len(leftSignatures)):
            if leftSignatures[index] != leftSignatures[0]:
                return 0, index
        return None
    if not len(leftSignatures) or not len(rightSignatures):
        return None
    for index in range(len(rightSignatures)):
        if rightSignatures[index] != leftSignatures[0]:
            return 0, index
    if len(leftSignatures) > 1 and leftSignatures[1] != rightSignatures[0]:
        return 1, 0
    return None


def countWeightSixSevenOrEightLogicals(checkMatrix: np.ndarray, stabiliserMatrix: np.ndarray, distance: int, certifiedLowerBound: int | None = None) -> LogicalCount:
    if distance not in (6, 7, 8):
        raise ValueError("this routine handles distances 6, 7 and 8")
    if certifiedLowerBound is None or certifiedLowerBound < distance:
        raise ValueError("a matching lower-bound certificate is required")
    checkMatrix = asBinary(checkMatrix)
    stabiliserMatrix = asBinary(stabiliserMatrix)
    reducedCheck = gf2Rref(checkMatrix)[0]
    orthogonal = gf2Nullspace(stabiliserMatrix)
    syndromeColumns = columnMasksUint64(reducedCheck)
    signatureColumns = columnMasksUint64(orthogonal)
    triples = sortSubsetTable(subsetsThree(syndromeColumns, signatureColumns)) if distance in (6, 7) else None
    quads = sortSubsetTable(subsetsFour(syndromeColumns, signatureColumns)) if distance in (7, 8) else None
    decompositionCount = 0
    witnessMasks: tuple[int, int] | None = None
    if distance in (6, 8):
        table = triples if distance == 6 else quads
        if table is None:
            raise AssertionError("missing subset table")
        syndromes, signatures = table[0], table[1]
        syndromeStarts = np.concatenate((np.array([0], dtype=np.int64), np.flatnonzero(syndromes[1:] != syndromes[:-1]).astype(np.int64) + 1))
        syndromeLengths = np.diff(np.concatenate((syndromeStarts, np.array([len(syndromes)], dtype=np.int64))))
        totalEqualSyndrome = sum(int(count) * (int(count) - 1) // 2 for count in syndromeLengths)
        order = np.lexsort((signatures, syndromes))
        sortedSyndromes = syndromes[order]
        sortedSignatures = signatures[order]
        pairChange = (sortedSyndromes[1:] != sortedSyndromes[:-1]) | (sortedSignatures[1:] != sortedSignatures[:-1])
        pairStarts = np.concatenate((np.array([0], dtype=np.int64), np.flatnonzero(pairChange).astype(np.int64) + 1))
        pairLengths = np.diff(np.concatenate((pairStarts, np.array([len(syndromes)], dtype=np.int64))))
        equalSignature = sum(int(count) * (int(count) - 1) // 2 for count in pairLengths)
        decompositionCount = totalEqualSyndrome - equalSignature
        if decompositionCount:
            for start, length in zip(syndromeStarts, syndromeLengths):
                if length < 2:
                    continue
                end = int(start + length)
                relative = np.flatnonzero(signatures[int(start) + 1:end] != signatures[int(start)])
                if len(relative):
                    leftIndex = int(start)
                    rightIndex = int(start) + 1 + int(relative[0])
                    witnessMasks = (int(table[2][leftIndex] | table[2][rightIndex]), int(table[3][leftIndex] | table[3][rightIndex]))
                    break
        multiplicity = math.comb(distance, distance // 2) // 2
    else:
        if triples is None or quads is None:
            raise AssertionError("missing subset tables")
        tripleIndex = quadIndex = 0
        while tripleIndex < len(triples[0]) and quadIndex < len(quads[0]):
            tripleSyndrome = triples[0][tripleIndex]
            quadSyndrome = quads[0][quadIndex]
            if tripleSyndrome < quadSyndrome:
                tripleIndex = groupEnd(triples[0], tripleIndex)
                continue
            if quadSyndrome < tripleSyndrome:
                quadIndex = groupEnd(quads[0], quadIndex)
                continue
            tripleEnd = groupEnd(triples[0], tripleIndex)
            quadEnd = groupEnd(quads[0], quadIndex)
            different = differentSignaturePairsCross(triples[1][tripleIndex:tripleEnd], quads[1][quadIndex:quadEnd])
            decompositionCount += different
            if witnessMasks is None and different:
                pair = firstDifferent(triples[1][tripleIndex:tripleEnd], quads[1][quadIndex:quadEnd], False)
                if pair is None:
                    raise AssertionError("positive count without witness")
                leftIndex = tripleIndex + pair[0]
                rightIndex = quadIndex + pair[1]
                witnessMasks = (int(triples[2][leftIndex] | quads[2][rightIndex]), int(triples[3][leftIndex] | quads[3][rightIndex]))
            tripleIndex, quadIndex = tripleEnd, quadEnd
        multiplicity = math.comb(7, 3)
    if decompositionCount % multiplicity:
        raise AssertionError("decomposition count is not divisible by split multiplicity")
    count = decompositionCount // multiplicity
    witness = None if witnessMasks is None else supportFromMasks(*witnessMasks, checkMatrix.shape[1])
    if bool(count) != bool(witness):
        raise AssertionError("count and witness disagree")
    if witness is not None:
        vector = np.zeros(checkMatrix.shape[1], dtype=np.uint8)
        vector[list(witness)] = 1
        if len(witness) != distance or np.any((checkMatrix @ vector) % 2) or gf2RowspaceContains(stabiliserMatrix, vector):
            raise AssertionError("invalid logical-count witness")
    return LogicalCount(distance, int(count), int(decompositionCount), witness)


def enumerateWeightSixSevenOrEightLogicals(checkMatrix: np.ndarray, stabiliserMatrix: np.ndarray, distance: int, certifiedLowerBound: int | None = None) -> tuple[tuple[int, ...], ...]:
    expected = countWeightSixSevenOrEightLogicals(checkMatrix, stabiliserMatrix, distance, certifiedLowerBound)
    checkMatrix = asBinary(checkMatrix)
    stabiliserMatrix = asBinary(stabiliserMatrix)
    reducedCheck = gf2Rref(checkMatrix)[0]
    orthogonal = gf2Nullspace(stabiliserMatrix)
    syndromeColumns = columnMasksUint64(reducedCheck)
    signatureColumns = columnMasksUint64(orthogonal)
    triples = sortSubsetTable(subsetsThree(syndromeColumns, signatureColumns)) if distance in (6, 7) else None
    quads = sortSubsetTable(subsetsFour(syndromeColumns, signatureColumns)) if distance in (7, 8) else None
    decompositions: dict[tuple[int, int], int] = {}

    def addUnion(leftTable: tuple[np.ndarray, ...], leftIndex: int, rightTable: tuple[np.ndarray, ...], rightIndex: int) -> None:
        lowMask = int(leftTable[2][leftIndex] | rightTable[2][rightIndex])
        highMask = int(leftTable[3][leftIndex] | rightTable[3][rightIndex])
        if lowMask.bit_count() + highMask.bit_count() != distance:
            raise AssertionError("overlapping split contradicts the lower-bound certificate")
        key = lowMask, highMask
        decompositions[key] = decompositions.get(key, 0) + 1

    if distance in (6, 8):
        table = triples if distance == 6 else quads
        if table is None:
            raise AssertionError("missing subset table")
        syndromes, signatures = table[0], table[1]
        starts = np.concatenate((np.array([0], dtype=np.int64), np.flatnonzero(syndromes[1:] != syndromes[:-1]).astype(np.int64) + 1))
        lengths = np.diff(np.concatenate((starts, np.array([len(syndromes)], dtype=np.int64))))
        useful = (lengths >= 2) & (np.minimum.reduceat(signatures, starts) != np.maximum.reduceat(signatures, starts))
        for start, length in zip(starts[useful], lengths[useful]):
            start = int(start)
            end = start + int(length)
            bySignature: dict[int, list[int]] = {}
            for index in range(start, end):
                bySignature.setdefault(int(signatures[index]), []).append(index)
            signatureGroups = list(bySignature.values())
            for leftGroup in range(len(signatureGroups)):
                for rightGroup in range(leftGroup + 1, len(signatureGroups)):
                    for leftIndex in signatureGroups[leftGroup]:
                        for rightIndex in signatureGroups[rightGroup]:
                            addUnion(table, leftIndex, table, rightIndex)
        multiplicity = math.comb(distance, distance // 2) // 2
    else:
        if triples is None or quads is None:
            raise AssertionError("missing subset tables")
        tripleIndex = quadIndex = 0
        while tripleIndex < len(triples[0]) and quadIndex < len(quads[0]):
            if triples[0][tripleIndex] < quads[0][quadIndex]:
                tripleIndex = groupEnd(triples[0], tripleIndex)
                continue
            if quads[0][quadIndex] < triples[0][tripleIndex]:
                quadIndex = groupEnd(quads[0], quadIndex)
                continue
            tripleEnd = groupEnd(triples[0], tripleIndex)
            quadEnd = groupEnd(quads[0], quadIndex)
            leftBySignature: dict[int, list[int]] = {}
            rightBySignature: dict[int, list[int]] = {}
            for index in range(tripleIndex, tripleEnd):
                leftBySignature.setdefault(int(triples[1][index]), []).append(index)
            for index in range(quadIndex, quadEnd):
                rightBySignature.setdefault(int(quads[1][index]), []).append(index)
            for leftSignature, leftIndices in leftBySignature.items():
                for rightSignature, rightIndices in rightBySignature.items():
                    if leftSignature == rightSignature:
                        continue
                    for leftIndex in leftIndices:
                        for rightIndex in rightIndices:
                            addUnion(triples, leftIndex, quads, rightIndex)
            tripleIndex, quadIndex = tripleEnd, quadEnd
        multiplicity = math.comb(7, 3)
    if len(decompositions) != expected.count:
        raise AssertionError("enumeration disagrees with the count routine")
    if any(value != multiplicity for value in decompositions.values()):
        raise AssertionError("a support has the wrong split multiplicity")
    supports = tuple(sorted(supportFromMasks(lowMask, highMask, checkMatrix.shape[1]) for lowMask, highMask in decompositions))
    for support in supports:
        vector = np.zeros(checkMatrix.shape[1], dtype=np.uint8)
        vector[list(support)] = 1
        if np.any((checkMatrix @ vector) % 2) or gf2RowspaceContains(stabiliserMatrix, vector):
            raise AssertionError("enumerated support failed the logical test")
    return supports


def stabiliserSubspaceDimensionWithinSupport(stabiliserMatrix: np.ndarray, support: tuple[int, ...]) -> int:
    stabiliserMatrix = asBinary(stabiliserMatrix)
    basis = gf2Rref(stabiliserMatrix)[0]
    allowed = set(map(int, support))
    outside = [bit for bit in range(stabiliserMatrix.shape[1]) if bit not in allowed]
    restrictedRank = gf2Rref(basis[:, outside])[0].shape[0] if outside else 0
    dimension = basis.shape[0] - restrictedRank
    if dimension < 0:
        raise AssertionError("negative restricted stabiliser dimension")
    return int(dimension)


def fullMinimumPauliLogicalCount(hx: np.ndarray, hz: np.ndarray, distance: int, certifiedLowerBound: int | None = None) -> dict:
    xSupports = enumerateWeightSixSevenOrEightLogicals(hz, hx, distance, certifiedLowerBound)
    zSupports = enumerateWeightSixSevenOrEightLogicals(hx, hz, distance, certifiedLowerBound)
    xWithZStabilisers = sum(1 << stabiliserSubspaceDimensionWithinSupport(hz, support) for support in xSupports)
    zWithXStabilisers = sum(1 << stabiliserSubspaceDimensionWithinSupport(hx, support) for support in zSupports)
    commonSupports = len(set(xSupports) & set(zSupports))
    total = xWithZStabilisers + zWithXStabilisers + commonSupports
    return {"distance": int(distance), "xMinimumSupportCount": len(xSupports), "zMinimumSupportCount": len(zSupports), "xWithZStabiliserCount": int(xWithZStabilisers), "zWithXStabiliserCount": int(zWithXStabilisers), "bothNontrivialSameSupportCount": int(commonSupports), "fullMinimumPauliCount": int(total), "xSupports": [list(support) for support in xSupports], "zSupports": [list(support) for support in zSupports]}
