from __future__ import annotations

import networkx as nx
import numpy as np
from bbqldpc.gf2 import asBinary


def countShortCycles(checkMatrix: np.ndarray) -> tuple[int, int]:
    binaryMatrix = asBinary(checkMatrix).astype(np.int64)
    commonNeighbours = binaryMatrix @ binaryMatrix.T
    np.fill_diagonal(commonNeighbours, 0)
    fourCycles = int(np.sum(commonNeighbours * (commonNeighbours - 1) // 2) // 2)
    rowSupports = [set(np.flatnonzero(binaryMatrix[row]).tolist()) for row in range(binaryMatrix.shape[0])]
    sixCycles = 0
    for first in range(binaryMatrix.shape[0]):
        for second in range(first + 1, binaryMatrix.shape[0]):
            firstSecond = rowSupports[first] & rowSupports[second]
            if not firstSecond:
                continue
            for third in range(second + 1, binaryMatrix.shape[0]):
                secondThird = rowSupports[second] & rowSupports[third]
                thirdFirst = rowSupports[third] & rowSupports[first]
                if not secondThird or not thirdFirst:
                    continue
                for firstVariable in firstSecond:
                    for secondVariable in secondThird:
                        if secondVariable == firstVariable:
                            continue
                        sixCycles += sum(1 for thirdVariable in thirdFirst if thirdVariable != firstVariable and thirdVariable != secondVariable)
    return fourCycles, int(sixCycles)  # lifted-product cycle reference: https://arxiv.org/abs/2607.13666


def bruteCycleCounts(checkMatrix: np.ndarray) -> tuple[int, int]:
    binaryMatrix = asBinary(checkMatrix)
    graph = nx.Graph()
    graph.add_nodes_from(("check", row) for row in range(binaryMatrix.shape[0]))
    graph.add_nodes_from(("qubit", column) for column in range(binaryMatrix.shape[1]))
    graph.add_edges_from((("check", int(row)), ("qubit", int(column))) for row, column in zip(*np.nonzero(binaryMatrix)))

    def canonicalCycle(path: tuple[tuple[str, int], ...]) -> tuple[tuple[str, int], ...]:
        variants = []
        for sequence in (path, tuple(reversed(path))):
            variants.extend(sequence[offset:] + sequence[:offset] for offset in range(len(sequence)))
        return min(variants)

    counts = []
    for length in (4, 6):
        cycles: set[tuple[tuple[str, int], ...]] = set()
        for startNode in graph.nodes():
            def search(currentNode: tuple[str, int], path: list[tuple[str, int]]) -> None:
                if len(path) == length:
                    if graph.has_edge(currentNode, startNode):
                        cycles.add(canonicalCycle(tuple(path)))
                    return
                for nextNode in graph.neighbors(currentNode):
                    if nextNode == startNode or nextNode in path:
                        continue
                    search(nextNode, path + [nextNode])
            search(startNode, [startNode])
        counts.append(len(cycles))
    return int(counts[0]), int(counts[1])


def buildTypedTannerGraph(hx: np.ndarray, hz: np.ndarray) -> nx.Graph:
    graph = nx.Graph()
    for qubit in range(hx.shape[1]):
        graph.add_node(("q", qubit), kind="q")
    for check in range(hx.shape[0]):
        graph.add_node(("x", check), kind="x")
        graph.add_edges_from((("x", check), ("q", int(qubit))) for qubit in np.flatnonzero(hx[check]))
    for check in range(hz.shape[0]):
        graph.add_node(("z", check), kind="z")
        graph.add_edges_from((("z", check), ("q", int(qubit))) for qubit in np.flatnonzero(hz[check]))
    return graph


def graphsAreIsomorphic(leftGraph: nx.Graph, rightGraph: nx.Graph, allowCheckSwap: bool = False) -> bool:
    if nx.vf2pp_is_isomorphic(leftGraph, rightGraph, node_label="kind"):
        return True
    if not allowCheckSwap:
        return False
    swappedGraph = swapCheckKinds(rightGraph)
    return nx.vf2pp_is_isomorphic(leftGraph, swappedGraph, node_label="kind")


def swapCheckKinds(graph: nx.Graph) -> nx.Graph:
    output = graph.copy()
    for _, data in output.nodes(data=True):
        if data.get("kind") == "x":
            data["kind"] = "z"
        elif data.get("kind") == "z":
            data["kind"] = "x"
    return output


def wlHash(graph: nx.Graph, iterations: int = 10) -> str:
    return nx.weisfeiler_lehman_graph_hash(graph, node_attr="kind", iterations=iterations)



def exactClosedWalkSignature(hx: np.ndarray, hz: np.ndarray, powers: tuple[int, ...] = (2, 4, 6, 8)) -> tuple[int, ...]:
    incidence = np.vstack([asBinary(hx), asBinary(hz)]).astype(np.int64)
    checkCount, qubitCount = incidence.shape
    adjacency = np.zeros((checkCount + qubitCount, checkCount + qubitCount), dtype=np.int64)
    adjacency[:checkCount, checkCount:] = incidence
    adjacency[checkCount:, :checkCount] = incidence.T
    current = np.eye(adjacency.shape[0], dtype=np.int64)
    output = []
    lastPower = 0
    for power in sorted(powers):
        for _ in range(power - lastPower):
            current = current @ adjacency
        output.append(int(np.trace(current)))
        lastPower = power
    return tuple(output)

def fastTannerSpectrum(hx: np.ndarray, hz: np.ndarray, decimals: int = 9) -> np.ndarray:
    incidence = np.vstack([hx, hz]).astype(float, copy=False)
    singularValues = np.linalg.svd(incidence, compute_uv=False)
    spectrum = np.sort(np.concatenate([-singularValues, singularValues[::-1]]))
    spectrum = np.round(spectrum, decimals)
    spectrum[np.abs(spectrum) < 0.5 * 10 ** (-decimals)] = 0.0
    return spectrum


def adjacencySpectrum(graph: nx.Graph, decimals: int = 9) -> np.ndarray:
    nodeList = sorted(graph.nodes())
    spectrum = np.linalg.eigvalsh(nx.to_numpy_array(graph, nodelist=nodeList, dtype=float))
    spectrum = np.round(spectrum, decimals)
    spectrum[np.abs(spectrum) < 0.5 * 10 ** (-decimals)] = 0.0
    return spectrum
