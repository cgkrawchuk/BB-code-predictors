from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from bbqldpc.gf2 import asBinary, gf2Nullspace, gf2Rank, gf2Rref, gf2RowspaceContains


@dataclass(frozen=True)
class CosetMinimum:
    logicalBits: tuple[int, ...]
    weight: int
    support: tuple[int, ...]


@dataclass(frozen=True)
class ComponentDistance:
    distance: int | None
    logicalQubits: int
    cosets: tuple[CosetMinimum, ...]


def independentRows(matrix: np.ndarray) -> np.ndarray:
    return gf2Rref(asBinary(matrix))[0]


def quotientBasis(checkMatrix: np.ndarray, stabiliserMatrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    checkMatrix = asBinary(checkMatrix)
    stabiliserMatrix = asBinary(stabiliserMatrix)
    stabiliserBasis = independentRows(stabiliserMatrix)
    currentBasis = stabiliserBasis.copy()
    currentRank = gf2Rank(currentBasis)
    logicalVectors: list[np.ndarray] = []
    for vector in gf2Nullspace(checkMatrix):
        trialBasis = np.vstack([currentBasis, vector])
        trialRank = gf2Rank(trialBasis)
        if trialRank > currentRank:
            logicalVectors.append(vector.copy())
            currentBasis = trialBasis
            currentRank = trialRank
    expectedCount = checkMatrix.shape[1] - gf2Rank(checkMatrix) - gf2Rank(stabiliserMatrix)
    if len(logicalVectors) != expectedCount:
        raise AssertionError("quotient basis dimension changed")
    logicalMatrix = np.stack(logicalVectors) if logicalVectors else np.zeros((0, checkMatrix.shape[1]), dtype=np.uint8)
    if np.any((checkMatrix @ logicalMatrix.T) % 2):
        raise AssertionError("logical basis has nonzero syndrome")
    return stabiliserBasis, logicalMatrix


def minimumWeightInCosetMilp(target: np.ndarray, stabilisers: np.ndarray) -> tuple[int, np.ndarray]:
    target = asBinary(np.asarray(target).reshape(-1))
    stabilisers = asBinary(stabilisers)
    stabiliserCount, n = stabilisers.shape
    if target.shape[0] != n:
        raise ValueError("target length mismatch")
    variableCount = n + stabiliserCount + n
    objective = np.zeros(variableCount, dtype=float)
    objective[:n] = 1.0
    matrix = np.zeros((n, variableCount), dtype=float)
    matrix[:, :n] = np.eye(n)
    if stabiliserCount:
        matrix[:, n:n + stabiliserCount] = -stabilisers.T.astype(float)
    matrix[:, n + stabiliserCount:] = -2.0 * np.eye(n)
    constraint = LinearConstraint(matrix, target.astype(float), target.astype(float))
    lower = np.concatenate([np.zeros(n + stabiliserCount), np.full(n, -stabiliserCount - 1.0)])
    upper = np.concatenate([np.ones(n + stabiliserCount), np.full(n, 1.0)])
    result = milp(objective, integrality=np.ones(variableCount, dtype=np.uint8), bounds=Bounds(lower, upper), constraints=constraint, options={"presolve": True})
    if not result.success or result.x is None:
        raise RuntimeError(f"milp failed: {result.message}")
    witness = np.rint(result.x[:n]).astype(np.uint8)
    if not gf2RowspaceContains(stabilisers, witness ^ target):
        raise AssertionError("milp witness is outside the requested coset")
    return int(witness.sum()), witness


def componentDistanceMilp(checkMatrix: np.ndarray, stabiliserMatrix: np.ndarray) -> ComponentDistance:
    checkMatrix = asBinary(checkMatrix)
    stabiliserMatrix = asBinary(stabiliserMatrix)
    stabiliserBasis, logicalBasis = quotientBasis(checkMatrix, stabiliserMatrix)
    if logicalBasis.shape[0] == 0:
        return ComponentDistance(None, 0, tuple())
    cosets: list[CosetMinimum] = []
    for logicalBits in itertools.product((0, 1), repeat=logicalBasis.shape[0]):
        if not any(logicalBits):
            continue
        target = np.zeros(checkMatrix.shape[1], dtype=np.uint8)
        for bit, vector in zip(logicalBits, logicalBasis):
            if bit:
                target ^= vector
        weight, witness = minimumWeightInCosetMilp(target, stabiliserBasis)
        if np.any((checkMatrix @ witness) % 2) or gf2RowspaceContains(stabiliserBasis, witness):
            raise AssertionError("invalid distance witness")
        cosets.append(CosetMinimum(tuple(map(int, logicalBits)), weight, tuple(map(int, np.flatnonzero(witness)))))
    return ComponentDistance(min(coset.weight for coset in cosets), logicalBasis.shape[0], tuple(cosets))


def bruteComponentDistance(checkMatrix: np.ndarray, stabiliserMatrix: np.ndarray) -> int | None:
    checkMatrix = asBinary(checkMatrix)
    stabiliserMatrix = asBinary(stabiliserMatrix)
    n = checkMatrix.shape[1]
    if n > 22:
        raise ValueError("brute distance is restricted to n <= 22")
    for weight in range(1, n + 1):
        for support in itertools.combinations(range(n), weight):
            vector = np.zeros(n, dtype=np.uint8)
            vector[list(support)] = 1
            if not np.any((checkMatrix @ vector) % 2) and not gf2RowspaceContains(stabiliserMatrix, vector):
                return weight
    return None


def columnMasks(matrix: np.ndarray) -> list[int]:
    matrix = asBinary(matrix)
    masks = []
    for column in range(matrix.shape[1]):
        value = 0
        for row in np.flatnonzero(matrix[:, column]):
            value |= 1 << int(row)
        masks.append(value)
    return masks


def subsetTables(checkMatrix: np.ndarray, stabiliserMatrix: np.ndarray, maxSize: int = 4) -> tuple[dict[int, dict[int, list[tuple[int, int]]]], np.ndarray]:
    checkMatrix = asBinary(checkMatrix)
    stabiliserMatrix = asBinary(stabiliserMatrix)
    orthogonal = gf2Nullspace(stabiliserMatrix)
    checkColumns = columnMasks(checkMatrix)
    orthogonalColumns = columnMasks(orthogonal)
    tables: dict[int, dict[int, list[tuple[int, int]]]] = {}
    for size in range(1, maxSize + 1):
        groups: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for combination in itertools.combinations(range(checkMatrix.shape[1]), size):
            syndrome = 0
            signature = 0
            supportMask = 0
            for bit in combination:
                syndrome ^= checkColumns[bit]
                signature ^= orthogonalColumns[bit]
                supportMask |= 1 << bit
            groups[syndrome].append((supportMask, signature))
        tables[size] = dict(groups)
    return tables, orthogonal


def directMitmWitness(table: dict[int, list[tuple[int, int]]]) -> int | None:
    for supportMask, signature in table.get(0, ()):
        if signature != 0:
            return supportMask
    return None


def pairedMitmWitness(leftTable: dict[int, list[tuple[int, int]]], rightTable: dict[int, list[tuple[int, int]]], sameTable: bool) -> int | None:
    for syndrome in leftTable.keys() & rightTable.keys():
        leftItems = leftTable[syndrome]
        rightItems = rightTable[syndrome]
        if len(rightItems) < (2 if sameTable else 1):
            continue
        rightSignatures = [signature for _, signature in rightItems]
        signatureCounts = Counter(rightSignatures)
        if sameTable and len(signatureCounts) == 1:
            continue
        allRight = (1 << len(rightItems)) - 1
        variableBits: dict[int, int] = {}
        for index, (supportMask, _) in enumerate(rightItems):
            marker = 1 << index
            remaining = supportMask
            while remaining:
                lowest = remaining & -remaining
                variable = lowest.bit_length() - 1
                variableBits[variable] = variableBits.get(variable, 0) | marker
                remaining ^= lowest
        leftOrder = sorted(range(len(leftItems)), key=lambda index: (signatureCounts.get(leftItems[index][1], 0), index))
        for leftIndex in leftOrder:
            leftSupport, leftSignature = leftItems[leftIndex]
            candidates = allRight
            remaining = leftSupport
            while remaining and candidates:
                lowest = remaining & -remaining
                candidates &= ~variableBits.get(lowest.bit_length() - 1, 0)
                remaining ^= lowest
            while candidates:
                lowestCandidate = candidates & -candidates
                rightIndex = lowestCandidate.bit_length() - 1
                if rightSignatures[rightIndex] != leftSignature:
                    return leftSupport | rightItems[rightIndex][0]
                candidates ^= lowestCandidate
    return None


def componentDistanceMitm(checkMatrix: np.ndarray, stabiliserMatrix: np.ndarray, maxWeight: int = 8) -> dict:
    if maxWeight < 1 or maxWeight > 8:
        raise ValueError("mitm distance supports weights 1 through 8")
    checkMatrix = asBinary(checkMatrix)
    stabiliserMatrix = asBinary(stabiliserMatrix)
    tables, orthogonal = subsetTables(checkMatrix, stabiliserMatrix, min(4, maxWeight))
    splits = {1: (1, 0), 2: (2, 0), 3: (3, 0), 4: (4, 0), 5: (2, 3), 6: (3, 3), 7: (3, 4), 8: (4, 4)}
    for weight in range(1, maxWeight + 1):
        leftSize, rightSize = splits[weight]
        witnessMask = directMitmWitness(tables[leftSize]) if rightSize == 0 else pairedMitmWitness(tables[leftSize], tables[rightSize], leftSize == rightSize)
        if witnessMask is None:
            continue
        support = tuple(bit for bit in range(checkMatrix.shape[1]) if (witnessMask >> bit) & 1)
        witness = np.zeros(checkMatrix.shape[1], dtype=np.uint8)
        witness[list(support)] = 1
        if int(witness.sum()) != weight or np.any((checkMatrix @ witness) % 2) or not np.any((orthogonal @ witness) % 2):
            raise AssertionError("invalid mitm distance witness")
        return {"distance": weight, "support": list(support), "certifiedExact": True}
    return {"distance": None, "certifiedLowerBound": maxWeight + 1, "certifiedExact": False}


def minimumWeightLogicalCountMitm(checkMatrix: np.ndarray, stabiliserMatrix: np.ndarray, distance: int) -> int:
    if distance < 1 or distance > 8:
        raise ValueError("logical count supports distances 1 through 8")
    checkMatrix = asBinary(checkMatrix)
    stabiliserMatrix = asBinary(stabiliserMatrix)
    orthogonal = gf2Nullspace(stabiliserMatrix)
    checkColumns = columnMasks(checkMatrix)
    orthogonalColumns = columnMasks(orthogonal)
    n = checkMatrix.shape[1]
    if distance <= 4:
        count = 0
        for combination in itertools.combinations(range(n), distance):
            syndrome = 0
            signature = 0
            for bit in combination:
                syndrome ^= checkColumns[bit]
                signature ^= orthogonalColumns[bit]
            count += int(syndrome == 0 and signature != 0)
        return count
    leftSize, rightSize = {5: (2, 3), 6: (3, 3), 7: (3, 4), 8: (4, 4)}[distance]

    def buildTable(size: int) -> dict[int, list[tuple[int, int]]]:
        groups: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for combination in itertools.combinations(range(n), size):
            syndrome = 0
            signature = 0
            supportMask = 0
            for bit in combination:
                syndrome ^= checkColumns[bit]
                signature ^= orthogonalColumns[bit]
                supportMask |= 1 << bit
            groups[syndrome].append((supportMask, signature))
        return groups

    leftTable = buildTable(leftSize)
    rightTable = leftTable if leftSize == rightSize else buildTable(rightSize)
    pairCount = 0
    for syndrome in leftTable.keys() & rightTable.keys():
        leftItems = leftTable[syndrome]
        rightItems = rightTable[syndrome]
        if leftTable is rightTable:
            for index, (leftSupport, leftSignature) in enumerate(leftItems):
                for rightSupport, rightSignature in rightItems[index + 1:]:
                    pairCount += int(not (leftSupport & rightSupport) and bool(leftSignature ^ rightSignature))
        else:
            for leftSupport, leftSignature in leftItems:
                for rightSupport, rightSignature in rightItems:
                    pairCount += int(not (leftSupport & rightSupport) and bool(leftSignature ^ rightSignature))
    multiplicity = math.comb(distance, leftSize) // 2 if leftSize == rightSize else math.comb(distance, leftSize)
    if pairCount % multiplicity:
        raise AssertionError("logical count is not divisible by split multiplicity")
    return pairCount // multiplicity
