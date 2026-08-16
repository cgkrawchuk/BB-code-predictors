from __future__ import annotations
import numpy as np


def asBinary(values: np.ndarray) -> np.ndarray:
    raw = np.asarray(values)
    if np.any((raw != 0) & (raw != 1)):
        raise ValueError("array is not binary")
    return raw.astype(np.uint8, copy=False)


def gf2Rref(matrix: np.ndarray) -> tuple[np.ndarray, list[int]]:
    work = asBinary(matrix).copy()
    rowCount, columnCount = work.shape
    pivotColumns: list[int] = []
    pivotRow = 0
    for column in range(columnCount):
        candidates = np.flatnonzero(work[pivotRow:, column])
        if candidates.size == 0:
            continue
        selectedRow = pivotRow + int(candidates[0])
        if selectedRow != pivotRow:
            work[[pivotRow, selectedRow]] = work[[selectedRow, pivotRow]]
        for otherRow in range(rowCount):
            if otherRow != pivotRow and work[otherRow, column]:
                work[otherRow] ^= work[pivotRow]
        pivotColumns.append(column)
        pivotRow += 1
        if pivotRow == rowCount:
            break
    return work[:pivotRow], pivotColumns


def gf2Rank(matrix: np.ndarray) -> int:
    return len(gf2Rref(matrix)[1])


def gf2RankIntMasks(matrix: np.ndarray) -> int:
    binaryMatrix = asBinary(matrix)
    rowMasks = [sum(int(bit) << column for column, bit in enumerate(row)) for row in binaryMatrix]
    rank = 0
    for column in range(binaryMatrix.shape[1] - 1, -1, -1):
        pivot = next((index for index in range(rank, len(rowMasks)) if (rowMasks[index] >> column) & 1), None)
        if pivot is None:
            continue
        rowMasks[rank], rowMasks[pivot] = rowMasks[pivot], rowMasks[rank]
        for index in range(len(rowMasks)):
            if index != rank and ((rowMasks[index] >> column) & 1):
                rowMasks[index] ^= rowMasks[rank]
        rank += 1
        if rank == len(rowMasks):
            break
    return rank


def gf2Nullspace(matrix: np.ndarray) -> np.ndarray:
    reduced, pivotColumns = gf2Rref(matrix)
    columnCount = matrix.shape[1]
    pivotSet = set(pivotColumns)
    freeColumns = [column for column in range(columnCount) if column not in pivotSet]
    basis = np.zeros((len(freeColumns), columnCount), dtype=np.uint8)
    for index, freeColumn in enumerate(freeColumns):
        basis[index, freeColumn] = 1
        for row, pivotColumn in enumerate(pivotColumns):
            basis[index, pivotColumn] = reduced[row, freeColumn]
    if basis.size and np.any((asBinary(matrix) @ basis.T) & 1):
        raise AssertionError("nullspace construction failed")
    return basis


def gf2RowspaceContains(matrix: np.ndarray, vector: np.ndarray) -> bool:
    binaryMatrix = asBinary(matrix)
    binaryVector = asBinary(np.asarray(vector).reshape(1, -1))
    return gf2Rank(binaryMatrix) == gf2Rank(np.vstack([binaryMatrix, binaryVector]))


def gf2Solve(matrix: np.ndarray, rhs: np.ndarray) -> tuple[np.ndarray, bool]:
    binaryMatrix = asBinary(matrix)
    binaryRhs = asBinary(np.asarray(rhs).reshape(-1, 1))
    if binaryMatrix.shape[0] != binaryRhs.shape[0]:
        raise ValueError("rhs has the wrong length")
    augmented = np.hstack([binaryMatrix, binaryRhs])
    rowCount, columnCount = binaryMatrix.shape
    pivotRow = 0
    pivotColumns: list[int] = []
    for column in range(columnCount):
        candidates = np.flatnonzero(augmented[pivotRow:, column])
        if candidates.size == 0:
            continue
        selectedRow = pivotRow + int(candidates[0])
        if selectedRow != pivotRow:
            augmented[[pivotRow, selectedRow]] = augmented[[selectedRow, pivotRow]]
        for otherRow in range(rowCount):
            if otherRow != pivotRow and augmented[otherRow, column]:
                augmented[otherRow] ^= augmented[pivotRow]
        pivotColumns.append(column)
        pivotRow += 1
        if pivotRow == rowCount:
            break
    for row in range(pivotRow, rowCount):
        if not np.any(augmented[row, :columnCount]) and augmented[row, columnCount]:
            return np.zeros(columnCount, dtype=np.uint8), False
    solution = np.zeros(columnCount, dtype=np.uint8)
    for row, column in enumerate(pivotColumns):
        solution[column] = augmented[row, columnCount]
    if np.any((binaryMatrix @ solution) % 2 != binaryRhs.ravel()):
        raise AssertionError("gf2 solve returned an invalid solution")
    return solution, True


def independentRowIndices(matrix: np.ndarray) -> np.ndarray:
    work = asBinary(matrix).copy()
    rowIds = np.arange(work.shape[0])
    pivotRow = 0
    for column in range(work.shape[1]):
        candidates = np.flatnonzero(work[pivotRow:, column])
        if candidates.size == 0:
            continue
        selectedRow = pivotRow + int(candidates[0])
        if selectedRow != pivotRow:
            work[[pivotRow, selectedRow]] = work[[selectedRow, pivotRow]]
            rowIds[[pivotRow, selectedRow]] = rowIds[[selectedRow, pivotRow]]
        for otherRow in range(pivotRow + 1, work.shape[0]):
            if work[otherRow, column]:
                work[otherRow] ^= work[pivotRow]
        pivotRow += 1
        if pivotRow == work.shape[0]:
            break
    return np.sort(rowIds[:pivotRow])
