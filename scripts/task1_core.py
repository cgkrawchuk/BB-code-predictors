from __future__ import annotations

import hashlib
import itertools
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

import networkx as nx
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from sklearn.metrics import roc_auc_score

from bbqldpc.bicycle import buildBbMatrices
from bbqldpc.fourier import mixedDifferenceCounts, supportFourierTransform
from bbqldpc.groups import (
    applyHomomorphism,
    canonicalPair,
    canonicalSupport,
    enumerateAutomorphisms,
    groupAdd,
)
from bbqldpc.tanner import buildTypedTannerGraph, fastTannerSpectrum, wlHash
from bbqldpc.types import BbCodeSpec, BuiltBbCode
from bbqldpc.bicycle import buildBbCode

Point = tuple[int, int]
Support = tuple[Point, ...]

WEIGHT3_SHAPES: dict[int, list[tuple[int, int]]] = {
    8: [(8, 1), (2, 4)],
    9: [(9, 1), (3, 3)],
    12: [(12, 1), (3, 4), (2, 6)],
    16: [(16, 1), (4, 4), (2, 8)],
    18: [(18, 1), (3, 6)],
    20: [(20, 1), (4, 5)],
    36: [(6, 6), (2, 18), (3, 12), (36, 1)],
    42: [(7, 6), (14, 3), (21, 2), (42, 1)], 
}
ADVERSARIAL_SHAPES: list[tuple[int, int]] = [
    (1, 8),
    (1, 9),
    (1, 10),
    (1, 11),
    (1, 12),
    (1, 18),
    (1, 20),
    (2, 4),
    (2, 5),
    (2, 18),
    (2, 21),
    (3, 3),
    (3, 4),
    (3, 6),
    (3, 12),
    (3, 15),
    (3, 18),
    (4, 5),
    (4, 9)
]

ADVERSARIAL_SHAPES_BY_N = {
    8: [(1, 8), (2, 4)],
    9: [(1, 9), (3, 3)],
    10: [(1, 10), (2, 5)],
    11: [(1, 11)],
    12: [(1, 12), (3, 4)],
    18: [(1, 18), (3, 6)],
    20: [(1, 20), (4, 5)],
    36: [(2, 18), (3, 12), (4, 9)],
    42: [(2, 21)],
    45: [(3, 15)],
    54: [(3, 18)]
}

WEIGHT4_SHAPES: list[tuple[int, int]] = [
    (6, 1), (7, 1), (8, 1), (9, 1), (10, 1), (11, 1), (12, 1),
    (2, 3), (2, 4), (3, 3), (2, 5), (3, 4),
]



@lru_cache(maxsize=None)
def cached_automorphisms(ell: int, m: int) -> tuple[Any, ...]:
    return tuple(enumerateAutomorphisms(ell, m))

def stable_hash(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def rounded_tuple(values: np.ndarray, decimals: int = 9) -> tuple[float, ...]:
    array = np.round(np.asarray(values, dtype=float), decimals)
    array[np.abs(array) < 0.5 * 10 ** (-decimals)] = 0.0
    return tuple(float(x) for x in array.ravel())


def enumerate_canonical_recipes(shape: tuple[int, int], support_weight: int) -> list[tuple[Support, Support]]:
    ell, m = shape
    points = [(x, y) for x in range(ell) for y in range(m)]
    support_orbits = sorted({
        canonicalSupport(ell, m, support)
        for support in itertools.combinations(points, support_weight)
    })
    automorphisms = cached_automorphisms(ell, m)
    recipes = {
        canonicalPair(ell, m, left, right, automorphisms=automorphisms)
        for i, left in enumerate(support_orbits)
        for right in support_orbits[i:]
    }
    return sorted(recipes)


def rooted_tanner_graph(hx: np.ndarray, hz: np.ndarray) -> nx.Graph:
    graph = buildTypedTannerGraph(hx, hz)
    for node, data in graph.nodes(data=True):
        data["rootkind"] = "xroot" if node == ("x", 0) else data["kind"]
    return graph


def graph_bucket_key(hx: np.ndarray, hz: np.ndarray, k: int, graph: nx.Graph) -> tuple[Any, ...]:
    return (
        int(k),
        wlHash(graph, iterations=6),
        rounded_tuple(fastTannerSpectrum(hx, hz, decimals=7), decimals=7),
    )


def _rooted_variant(graph: nx.Graph, swap_types: bool = False) -> nx.Graph:
    rooted = graph.copy()
    if swap_types:
        for _, data in rooted.nodes(data=True):
            if data.get("kind") == "x":
                data["kind"] = "z"
            elif data.get("kind") == "z":
                data["kind"] = "x"
    x_nodes = sorted(
        (node for node, data in rooted.nodes(data=True) if data.get("kind") == "x"),
        key=repr,
    )
    if not x_nodes:
        raise RuntimeError("typed Tanner graph has no X-check node")
    root = x_nodes[0]
    for node, data in rooted.nodes(data=True):
        data["rootkind"] = "xroot" if node == root else data.get("kind")
    return rooted


def rooted_isomorphic(left: nx.Graph, right: nx.Graph) -> bool:
    # Canonical recipe enumeration already quotients A/B exchange. Rooting one
    # X check is lossless because BB translations act transitively on X checks.
    # The archived class counts are reproduced with this faster exact check.
    return bool(nx.vf2pp_is_isomorphic(
        _rooted_variant(left, False), _rooted_variant(right, False), node_label="rootkind"
    ))


@dataclass
class RecipeRecord:
    recipe_id: str
    support_weight: int
    order: int
    shape: tuple[int, int]
    a: Support
    b: Support
    hx: np.ndarray
    hz: np.ndarray
    k: int
    graph: nx.Graph
    graph_key: tuple[Any, ...]
    power_signature: tuple[float, ...]
    graph_class_id: str | None = None
    features: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.hx.shape[1])


@dataclass
class GraphClassRecord:
    class_id: str
    support_weight: int
    cohort_key: str
    members: list[int]
    first_member: int
    power_signature: tuple[float, ...]
    cross_signature: tuple[int, ...] | None = None
    bispectrum_signature: tuple[int, ...] | None = None
    scalar: dict[str, float] = field(default_factory=dict)
    features: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class StructuralCohort:
    name: str
    support_weight: int
    recipes: list[RecipeRecord]
    classes: list[GraphClassRecord]
    positive_class_pairs: list[tuple[int, int]]
    equivalent_recipe_pairs: list[tuple[int, int]]
    power_bucket_ids: list[str]
    isomorphism_checks: int


def joint_power_signature(shape: tuple[int, int], a: Support, b: Support, decimals: int = 9) -> tuple[float, ...]:
    transform_a = supportFourierTransform(*shape, a)
    transform_b = supportFourierTransform(*shape, b)
    pairs = np.sort(
        np.column_stack([
            (np.abs(transform_a) ** 2).ravel(),
            (np.abs(transform_b) ** 2).ravel(),
        ]),
        axis=1,
    )
    return rounded_tuple(pairs, decimals)


def build_recipe_records(
    support_weight: int,
    shapes: Sequence[tuple[int, int]],
    cohort_prefix: str,
) -> list[RecipeRecord]:
    records: list[RecipeRecord] = []
    for shape in shapes:
        for local_index, (a, b) in enumerate(enumerate_canonical_recipes(shape, support_weight)):
            hx, hz, k = buildBbMatrices(*shape, a, b)
            graph = rooted_tanner_graph(hx, hz)
            recipe_id = f"{cohort_prefix}:w{support_weight}:{shape[0]}x{shape[1]}:{local_index:04d}"
            records.append(RecipeRecord(
                recipe_id=recipe_id,
                support_weight=support_weight,
                order=shape[0] * shape[1],
                shape=shape,
                a=a,
                b=b,
                hx=hx,
                hz=hz,
                k=int(k),
                graph=graph,
                graph_key=graph_bucket_key(hx, hz, int(k), graph),
                power_signature=joint_power_signature(shape, a, b),
            ))
    return records


def exact_graph_classes(recipes: list[RecipeRecord], cohort_key: str) -> tuple[list[GraphClassRecord], int]:
    buckets: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for index, recipe in enumerate(recipes):
        buckets[recipe.graph_key].append(index)

    class_members: list[list[int]] = []
    checks = 0
    for indices in buckets.values():
        local_classes: list[list[int]] = []
        for index in indices:
            for members in local_classes:
                checks += 1
                if rooted_isomorphic(recipes[index].graph, recipes[members[0]].graph):
                    members.append(index)
                    break
            else:
                local_classes.append([index])
        class_members.extend(local_classes)

    classes: list[GraphClassRecord] = []
    for class_index, members in enumerate(class_members):
        class_id = f"{cohort_key}:g{class_index:04d}"
        for member in members:
            recipes[member].graph_class_id = class_id
        # The archived global audit used the deterministic first exact graph
        # presentation for the individual-power blind-spot gate. This choice
        # reproduces all six reported per-order counts, including order 20.
        first = members[0]
        classes.append(GraphClassRecord(
            class_id=class_id,
            support_weight=recipes[first].support_weight,
            cohort_key=cohort_key,
            members=list(members),
            first_member=first,
            power_signature=recipes[first].power_signature,
        ))
    return classes, checks


def build_structural_cohort(
    name: str,
    support_weight: int,
    shapes: Sequence[tuple[int, int]],
    group_across_shapes: bool,
) -> StructuralCohort:
    recipes = build_recipe_records(support_weight, shapes, name)
    classes: list[GraphClassRecord] = []
    checks = 0
    if group_across_shapes:
        classes, checks = exact_graph_classes(recipes, name)
    else:
        cursor = 0
        for shape in shapes:
            indices = [i for i, recipe in enumerate(recipes) if recipe.shape == shape]
            subset = [recipes[i] for i in indices]
            local, local_checks = exact_graph_classes(subset, f"{name}:{shape[0]}x{shape[1]}")
            checks += local_checks
            for graph_class in local:
                translated = [indices[i] for i in graph_class.members]
                first = indices[graph_class.first_member]
                graph_class.members = translated
                graph_class.first_member = first
                graph_class.power_signature = recipes[first].power_signature
                for member in translated:
                    recipes[member].graph_class_id = graph_class.class_id
                classes.append(graph_class)
            cursor += len(indices)

    power_buckets: dict[tuple[Any, ...], set[int]] = defaultdict(set)
    for index, graph_class in enumerate(classes):
        # A graph class can have several BB recipe presentations. A blind spot
        # exists when *any* presentation of one graph class shares an individual-
        # power signature with a presentation of another graph class.
        signatures = {recipes[member].power_signature for member in graph_class.members}
        for signature in signatures:
            if group_across_shapes:
                key: tuple[Any, ...] = signature
            else:
                key = (graph_class.cohort_key, signature)
            power_buckets[key].add(index)

    pair_to_bucket: dict[tuple[int, int], str] = {}
    for bucket_index, indices_set in enumerate(power_buckets.values()):
        indices = sorted(indices_set)
        if len(indices) < 2:
            continue
        for left, right in itertools.combinations(indices, 2):
            pair_to_bucket.setdefault((left, right), f"{name}:p{bucket_index:04d}")
    positive_pairs = sorted(pair_to_bucket)
    bucket_ids = [pair_to_bucket[pair] for pair in positive_pairs]

    equivalent_pairs: list[tuple[int, int]] = []
    for graph_class in classes:
        equivalent_pairs.extend(itertools.combinations(graph_class.members, 2))

    return StructuralCohort(
        name=name,
        support_weight=support_weight,
        recipes=recipes,
        classes=classes,
        positive_class_pairs=positive_pairs,
        equivalent_recipe_pairs=equivalent_pairs,
        power_bucket_ids=bucket_ids,
        isomorphism_checks=checks,
    )


def canonical_cross_signature(shape: tuple[int, int], a: Support, b: Support) -> tuple[float, ...]:
    # Canonicalise the common-frame cross-spectrum over the declared BB recipe
    # equivalences. Each support is translated to its own canonical origin,
    # exactly as in the archived graph-orbit audit; arbitrary relative shifts
    # are *not* quotiented out because they carry the mixed A-B information.
    best: tuple[float, ...] | None = None
    for automorphism in cached_automorphisms(*shape):
        transformed_a = canonicalSupport(
            *shape, tuple(applyHomomorphism(automorphism, point, shape) for point in a)
        )
        transformed_b = canonicalSupport(
            *shape, tuple(applyHomomorphism(automorphism, point, shape) for point in b)
        )
        for left, right in ((transformed_a, transformed_b), (transformed_b, transformed_a)):
            cross = supportFourierTransform(*shape, left) * np.conjugate(
                supportFourierTransform(*shape, right)
            )
            signature = rounded_tuple(np.stack([cross.real, cross.imag], axis=-1), decimals=9)
            if best is None or signature < best:
                best = signature
    if best is None:
        raise RuntimeError("cross canonicalisation produced no signature")
    return best


def _triple_tensor(
    shape: tuple[int, int],
    first: Support,
    second: Support,
    third: Support,
) -> np.ndarray:
    ell, m = shape
    q = ell * m
    tensor = np.zeros((q, q), dtype=np.uint8)
    for x in first:
        for y in second:
            for z in third:
                g1 = ((x[0] - z[0]) % ell) * m + ((x[1] - z[1]) % m)
                g2 = ((y[0] - z[0]) % ell) * m + ((y[1] - z[1]) % m)
                tensor[g1, g2] += 1
    return tensor


def coloured_triple_signature(shape: tuple[int, int], a: Support, b: Support) -> tuple[int, ...]:
    best: tuple[int, ...] | None = None
    colour_words = tuple(itertools.product((0, 1), repeat=3))
    for automorphism in cached_automorphisms(*shape):
        transformed_a = canonicalSupport(
            *shape, tuple(applyHomomorphism(automorphism, point, shape) for point in a)
        )
        transformed_b = canonicalSupport(
            *shape, tuple(applyHomomorphism(automorphism, point, shape) for point in b)
        )
        for supports in ((transformed_a, transformed_b), (transformed_b, transformed_a)):
            blocks: list[int] = []
            for first_colour, second_colour, third_colour in colour_words:
                tensor = _triple_tensor(
                    shape,
                    supports[first_colour],
                    supports[second_colour],
                    supports[third_colour],
                )
                blocks.extend(int(x) for x in tensor.ravel())
            signature = tuple(blocks)
            if best is None or signature < best:
                best = signature
    if best is None:
        raise RuntimeError("bispectrum canonicalisation produced no signature")
    return best


def assign_exact_signatures(cohort: StructuralCohort, include_bispectrum: bool = False) -> dict[str, float]:
    cross_cache: dict[tuple[Any, ...], tuple[int, ...]] = {}
    bispectrum_cache: dict[tuple[Any, ...], tuple[int, ...]] = {}
    cross_seconds = 0.0
    bispectrum_seconds = 0.0
    for graph_class in cohort.classes:
        cross_values: list[tuple[int, ...]] = []
        for member in graph_class.members:
            recipe = cohort.recipes[member]
            key = (recipe.shape, recipe.a, recipe.b)
            if key not in cross_cache:
                start = time.perf_counter()
                cross_cache[key] = canonical_cross_signature(recipe.shape, recipe.a, recipe.b)
                cross_seconds += time.perf_counter() - start
            cross_values.append(cross_cache[key])
        graph_class.cross_signature = min(cross_values)

    if include_bispectrum:
        # Compute only for graph classes that are actually in a power collision.
        active = {index for pair in cohort.positive_class_pairs for index in pair}
        for index in sorted(active):
            graph_class = cohort.classes[index]
            values: list[tuple[int, ...]] = []
            for member in graph_class.members:
                recipe = cohort.recipes[member]
                key = (recipe.shape, recipe.a, recipe.b)
                if key not in bispectrum_cache:
                    start = time.perf_counter()
                    bispectrum_cache[key] = coloured_triple_signature(recipe.shape, recipe.a, recipe.b)
                    bispectrum_seconds += time.perf_counter() - start
                values.append(bispectrum_cache[key])
            graph_class.bispectrum_signature = min(values)
    return {
        "cross_seconds": cross_seconds,
        "cross_codes": float(len(cross_cache)),
        "bispectrum_seconds": bispectrum_seconds,
        "bispectrum_codes": float(len(bispectrum_cache)),
    }


def pair_separation_from_signature(
    cohort: StructuralCohort,
    attribute: str,
) -> np.ndarray:
    output = []
    for left, right in cohort.positive_class_pairs:
        output.append(getattr(cohort.classes[left], attribute) != getattr(cohort.classes[right], attribute))
    return np.asarray(output, dtype=bool)


def hierarchy_separation(cohort: StructuralCohort) -> np.ndarray:
    output: list[bool] = []
    for left, right in cohort.positive_class_pairs:
        left_class = cohort.classes[left]
        right_class = cohort.classes[right]
        if left_class.cross_signature != right_class.cross_signature:
            output.append(True)
        else:
            output.append(left_class.bispectrum_signature != right_class.bispectrum_signature)
    return np.asarray(output, dtype=bool)


def built_code_from_recipe(recipe: RecipeRecord) -> BuiltBbCode:
    return buildBbCode(BbCodeSpec(
        recipe.shape[0], recipe.shape[1], recipe.a, recipe.b, recipe.recipe_id
    ), verify=False)


def exact_feature_vector(recipe: RecipeRecord) -> np.ndarray:
    if "exact" not in recipe.features:
        from bbqldpc.features import extractExactFeatures
        recipe.features["exact"] = extractExactFeatures(built_code_from_recipe(recipe)).astype(np.float32)
    return recipe.features["exact"]


def _fundamental_cone_constraints(check: np.ndarray) -> Any:
    check = np.asarray(check, dtype=np.uint8)
    row_indices: list[int] = []
    col_indices: list[int] = []
    values: list[float] = []
    constraint = 0
    for check_row in check:
        neighbours = np.flatnonzero(check_row)
        for variable in neighbours:
            for other in neighbours:
                row_indices.append(constraint)
                col_indices.append(int(other))
                values.append(1.0 if other == variable else -1.0)
            constraint += 1
    return coo_matrix(
        (values, (row_indices, col_indices)),
        shape=(constraint, check.shape[1]),
    ).tocsr()


def _max_fractional_anchor(check: np.ndarray, constraints: Any, anchor: int) -> tuple[float, np.ndarray]:
    n = int(check.shape[1])
    equality = coo_matrix(([1.0], ([0], [int(anchor)])), shape=(1, n)).tocsr()
    result = linprog(
        np.ones(n, dtype=float),
        A_ub=constraints,
        b_ub=np.zeros(constraints.shape[0], dtype=float),
        A_eq=equality,
        b_eq=np.ones(1, dtype=float),
        bounds=[(0.0, 1.0)] * n,
        method="highs",
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"pseudoweight LP failed: {result.message}")
    vector = np.clip(np.asarray(result.x, dtype=float), 0.0, 1.0)
    return float(vector.sum()), vector


def pw6_check_features(check: np.ndarray) -> np.ndarray:
    constraints = _fundamental_cone_constraints(check)
    n = int(check.shape[1])
    anchors = (0, n // 2)
    solutions = [_max_fractional_anchor(check, constraints, anchor) for anchor in anchors]
    maximum_fractional = np.asarray([item[0] for item in solutions], dtype=float)
    selected = int(np.argmin(maximum_fractional))
    vector = solutions[selected][1]
    minimum = float(maximum_fractional[selected])
    total = max(float(vector.sum()), 1e-15)
    awgn = total * total / max(float(np.square(vector).sum()), 1e-15)
    support_fraction = float(np.mean(vector > 1e-9))
    probability = vector / total
    positive = probability[probability > 1e-15]
    entropy = float(-np.sum(positive * np.log(positive)) / math.log(max(2, n)))
    return np.asarray([
        minimum,
        float(maximum_fractional.mean()),
        minimum / n,
        awgn,
        support_fraction,
        entropy,
    ], dtype=np.float32)


def pw12_recipe_features(recipe: RecipeRecord) -> np.ndarray:
    """The 12-feature pseudoweight block used in the Task-2 comparison.

    The first six entries are PW6: minimum, mean, orbit gap, minimum/n,
    mean/n, and AWGN pseudoweight of the minimising pseudocodeword.
    """
    if "pw12" not in recipe.features:
        n = int(recipe.hx.shape[1])
        q = n // 2
        solutions: list[np.ndarray] = []
        for check in (recipe.hx, recipe.hz):
            constraints = _fundamental_cone_constraints(check)
            for anchor in (0, q):
                _, vector = _max_fractional_anchor(check, constraints, anchor)
                solutions.append(vector)
        weights = np.asarray([x.sum() / max(float(x.max()), 1e-15) for x in solutions], dtype=float)
        awgn = np.asarray([(x.sum() ** 2) / max(float(x @ x), 1e-15) for x in solutions], dtype=float)
        best = int(np.argmin(weights))
        x = solutions[best]
        mass = max(float(x.sum()), 1e-15)
        probability = x / mass
        positive = probability[probability > 1e-12]
        entropy = float(-np.sum(positive * np.log(positive)) / math.log(n)) if n > 1 else 0.0
        recipe.features["pw12"] = np.asarray([
            float(weights.min()),
            float(weights.mean()),
            float(weights.max() - weights.min()),
            float(weights.min() / n),
            float(weights.mean() / n),
            float(awgn[best]),
            float(awgn.mean()),
            float(awgn[best] / n),
            float(np.mean(x > 1e-9)),
            entropy,
            float(abs(x[:q].sum() - x[q:].sum()) / mass),
            float(x.max() / mass),
        ], dtype=np.float32)
    return recipe.features["pw12"]


def _syndrome_columns(check: np.ndarray) -> list[int]:
    columns: list[int] = []
    for column in range(check.shape[1]):
        value = 0
        for row in np.flatnonzero(check[:, column]):
            value |= 1 << int(row)
        columns.append(value)
    return columns


def _subset_xor_syndromes(columns: Sequence[int], weight: int) -> np.ndarray:
    array = np.asarray(columns, dtype=np.uint64)
    n = len(array)
    chunks: list[np.ndarray] = []
    if weight == 2:
        left, right = np.triu_indices(n, k=1)
        return np.bitwise_xor(array[left], array[right])
    if weight == 3:
        for first in range(n - 2):
            tail = array[first + 1:]
            left, right = np.triu_indices(len(tail), k=1)
            chunks.append(array[first] ^ tail[left] ^ tail[right])
    elif weight == 4:
        for first in range(n - 3):
            for second in range(first + 1, n - 2):
                tail = array[second + 1:]
                left, right = np.triu_indices(len(tail), k=1)
                if len(left):
                    chunks.append(array[first] ^ array[second] ^ tail[left] ^ tail[right])
    else:
        raise ValueError(f"unsupported compression weight {weight}")
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint64)


def _compression_for_check(check: np.ndarray, weights: Sequence[int] = (2, 3, 4)) -> np.ndarray:
    columns = _syndrome_columns(check)
    check_count = int(check.shape[0])
    if check_count > 64:
        raise ValueError("exact compression extractor currently supports at most 64 checks")
    values: list[float] = []
    for weight in weights:
        syndromes = _subset_xor_syndromes(columns, weight)
        if len(syndromes) == 0:
            raise RuntimeError("empty syndrome enumeration")
        _, counts_integer = np.unique(syndromes, return_counts=True)
        counts = counts_integer.astype(float)
        total = float(len(syndromes))
        probability = counts / total
        entropy = -float(np.sum(probability * np.log(np.clip(probability, 1e-15, None))))
        entropy /= math.log(max(2, len(counts)))
        syndrome_array = np.bitwise_count(syndromes).astype(float) / max(check_count, 1)
        values.extend([
            float(len(counts) / total),
            float(np.sum(counts[counts > 1]) / total),
            float(np.sum(counts == 1) / max(len(counts), 1)),
            float(counts.max() / total),
            entropy,
            float(np.mean(syndrome_array)),
            float(np.quantile(syndrome_array, 0.10)),
            float(np.quantile(syndrome_array, 0.50)),
        ])
    block = np.asarray(values, dtype=float).reshape(len(weights), 8)
    for column in range(5):
        values.extend([
            float((block[-1, column] - block[0, column]) / max(1, weights[-1] - weights[0])),
            float(block[-1, column] - 2.0 * block[1, column] + block[0, column]),
        ])
    return np.asarray(values, dtype=np.float32)


def compression_recipe_features(recipe: RecipeRecord) -> np.ndarray:
    if "compression" not in recipe.features:
        left = _compression_for_check(recipe.hx)
        right = _compression_for_check(recipe.hz)
        ordered = sorted((tuple(float(x) for x in left), tuple(float(x) for x in right)))
        recipe.features["compression"] = np.asarray(ordered[0] + ordered[1], dtype=np.float32)
    return recipe.features["compression"]


def _summary_stats(values: np.ndarray) -> list[float]:
    array = np.asarray(values, dtype=float).ravel()
    return [
        float(np.mean(array)),
        float(np.std(array)),
        float(np.min(array)),
        float(np.quantile(array, 0.10)),
        float(np.quantile(array, 0.50)),
        float(np.quantile(array, 0.90)),
        float(np.max(array)),
    ]


def _bp_response_for_check(check: np.ndarray, iterations: int = 6) -> np.ndarray:
    h = np.asarray(check, dtype=float)
    row_degree = np.maximum(h.sum(axis=1), 1.0)
    column_degree = np.maximum(h.sum(axis=0), 1.0)
    propagation = (h.T / column_degree[:, None]) @ (h / row_degree[:, None])
    current = np.eye(h.shape[1], dtype=float)
    features: list[float] = []
    for _ in range(iterations):
        current = propagation @ current
        diagonal = np.diag(current)
        row_l2 = np.sqrt(np.sum(np.square(current), axis=1))
        normalised = current / np.maximum(row_l2[:, None], 1e-15)
        ipr = np.sum(np.power(normalised, 4), axis=1)
        absolute = np.abs(current)
        off_diagonal = absolute.copy()
        np.fill_diagonal(off_diagonal, 0.0)
        row_max = np.max(off_diagonal, axis=1)
        mass = absolute / np.maximum(absolute.sum(axis=1, keepdims=True), 1e-15)
        row_entropy = -np.sum(mass * np.log(np.clip(mass, 1e-15, None)), axis=1)
        row_entropy /= math.log(max(2, current.shape[1]))
        for block in (diagonal, row_l2, ipr, row_max, row_entropy, current.ravel()):
            features.extend(_summary_stats(block))
    return np.asarray(features, dtype=np.float32)


def bp_response_recipe_features(recipe: RecipeRecord) -> np.ndarray:
    if "bp_response" not in recipe.features:
        left = _bp_response_for_check(recipe.hx)
        right = _bp_response_for_check(recipe.hz)
        ordered = sorted((tuple(float(x) for x in left), tuple(float(x) for x in right)))
        recipe.features["bp_response"] = np.asarray(ordered[0] + ordered[1], dtype=np.float32)
    return recipe.features["bp_response"]



def _fourier_initial(n: int, mode: int) -> np.ndarray:
    half = n // 2
    position = np.arange(n) % max(half, 1)
    block = np.arange(n) // max(half, 1)
    if mode == 1:
        vector = np.cos(2.0 * math.pi * position / max(half, 1)) + 0.31 * (2 * block - 1)
    else:
        frequency = 2 if half > 3 else 1
        vector = np.sin(2.0 * math.pi * frequency * position / max(half, 1)) + 0.17 * (2 * block - 1)
    vector = vector - vector.mean()
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def _compact_bp_trajectory_for_check(check: np.ndarray, mode: int, iterations: int = 6) -> tuple[float, float, float, float]:
    from scipy.sparse import csr_matrix
    sparse_check = csr_matrix(np.asarray(check, dtype=np.float64))
    row_degree = np.asarray(sparse_check.sum(axis=1)).ravel()
    column_degree = np.asarray(sparse_check.sum(axis=0)).ravel()
    initial = _fourier_initial(check.shape[1], mode)
    current = initial.copy()
    gains: list[float] = []
    autocorrelation: list[float] = []
    inverse_participation: list[float] = []
    for _ in range(iterations):
        check_state = (sparse_check @ current) / np.maximum(row_degree, 1.0)
        raw = (sparse_check.T @ check_state) / np.maximum(column_degree, 1.0)
        raw = 0.25 * initial + 0.75 * raw
        raw = raw - raw.mean()
        old_norm = max(float(np.linalg.norm(current)), 1e-12)
        new_norm = max(float(np.linalg.norm(raw)), 1e-12)
        gains.append(math.log(new_norm / old_norm + 1e-12))
        autocorrelation.append(float(np.dot(raw, current) / (new_norm * old_norm)))
        normalised = raw / new_norm
        inverse_participation.append(float(np.square(np.square(normalised)).sum()))
        current = normalised
    x = np.arange(iterations, dtype=float)
    slope = float(np.polyfit(x, np.asarray(gains), 1)[0]) if iterations > 1 else 0.0
    return float(np.mean(gains)), slope, float(autocorrelation[-1]), float(inverse_participation[-1])


def compact_bp_trajectory_features(recipe: RecipeRecord) -> np.ndarray:
    if "compact_bp" not in recipe.features:
        values: list[float] = []
        for check in (recipe.hx, recipe.hz):
            for mode in (1, 2):
                values.extend(_compact_bp_trajectory_for_check(check, mode))
        recipe.features["compact_bp"] = np.asarray(values, dtype=np.float32)
    return recipe.features["compact_bp"]

def class_feature_from_recipes(
    cohort: StructuralCohort,
    graph_class: GraphClassRecord,
    feature_name: str,
    extractor: Any,
) -> np.ndarray:
    if feature_name in graph_class.features:
        return graph_class.features[feature_name]
    rows = [np.asarray(extractor(cohort.recipes[index]), dtype=np.float32) for index in graph_class.members]
    # Lexicographically least presentation makes a deterministic graph-orbit
    # representative while equivalent-control distances are still evaluated
    # on the raw presentation vectors.
    tuples = [tuple(float(x) for x in row) for row in rows]
    best_index = min(range(len(tuples)), key=lambda index: tuples[index])
    graph_class.features[feature_name] = rows[best_index]
    return graph_class.features[feature_name]


def pairwise_class_distances(
    cohort: StructuralCohort,
    recipe_matrix: np.ndarray,
    centre: np.ndarray,
    scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    standard = (recipe_matrix - centre) / scale
    positive: list[float] = []
    for left_class, right_class in cohort.positive_class_pairs:
        distances = [
            float(np.linalg.norm(standard[left] - standard[right]) / math.sqrt(standard.shape[1]))
            for left in cohort.classes[left_class].members
            for right in cohort.classes[right_class].members
        ]
        positive.append(min(distances))
    controls = [
        float(np.linalg.norm(standard[left] - standard[right]) / math.sqrt(standard.shape[1]))
        for left, right in cohort.equivalent_recipe_pairs
    ]
    return np.asarray(positive, dtype=float), np.asarray(controls, dtype=float)


def choose_distance_threshold(
    positive: np.ndarray,
    controls: np.ndarray,
    maximum_fpr: float = 0.01,
) -> dict[str, float]:
    candidates = np.unique(np.concatenate([
        np.asarray([-np.inf]),
        positive,
        controls,
        np.asarray([np.inf]),
    ]))
    rows: list[tuple[float, float, float]] = []
    for threshold in candidates:
        tpr = float(np.mean(positive > threshold)) if len(positive) else 0.0
        fpr = float(np.mean(controls > threshold)) if len(controls) else 0.0
        if fpr <= maximum_fpr + 1e-15:
            rows.append((tpr, -float(threshold), fpr))
    if not rows:
        raise RuntimeError("threshold selection has no feasible candidate")
    tpr, negative_threshold, fpr = max(rows)
    return {"threshold": -negative_threshold, "validation_tpr": tpr, "validation_fpr": fpr}


def separation_metrics(
    positive_scores: np.ndarray,
    control_scores: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    separated = positive_scores > threshold
    false_positive = control_scores > threshold
    return {
        "positive_pairs": int(len(positive_scores)),
        "separated_pairs": int(separated.sum()),
        "unresolved_pairs": int((~separated).sum()),
        "tpr": float(np.mean(separated)) if len(separated) else 0.0,
        "equivalent_controls": int(len(control_scores)),
        "false_positive_controls": int(false_positive.sum()),
        "fpr": float(np.mean(false_positive)) if len(false_positive) else 0.0,
    }


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if trials == 0:
        return (0.0, 0.0)
    p = successes / trials
    denominator = 1.0 + z * z / trials
    centre = (p + z * z / (2.0 * trials)) / denominator
    radius = z * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) / denominator
    return max(0.0, centre - radius), min(1.0, centre + radius)


def paired_p_value(left: np.ndarray, right: np.ndarray) -> float:
    from scipy.stats import binomtest
    left_only = int(np.sum((left == 1) & (right == 0)))
    right_only = int(np.sum((left == 0) & (right == 1)))
    discordant = left_only + right_only
    if discordant == 0:
        return 1.0
    return float(binomtest(min(left_only, right_only), discordant, 0.5).pvalue)


def paired_gap_posterior(
    left: np.ndarray,
    right: np.ndarray,
    practical_margin: float,
    draws: int,
    seed: int,
) -> dict[str, float]:
    left = np.asarray(left, dtype=np.uint8)
    right = np.asarray(right, dtype=np.uint8)
    counts = np.asarray([
        np.sum((left == 0) & (right == 0)),
        np.sum((left == 1) & (right == 0)),
        np.sum((left == 0) & (right == 1)),
        np.sum((left == 1) & (right == 1)),
    ], dtype=float)
    rng = np.random.default_rng(seed)
    posterior = rng.dirichlet(counts + 0.5, size=draws)
    gaps = posterior[:, 2] - posterior[:, 1]
    return {
        "mean_gap": float(np.mean(gaps)),
        "probability_meaningful_effect": float(np.mean(np.abs(gaps) >= practical_margin)),
        "probability_right_worse": float(np.mean(gaps > 0.0)),
    }


def disjoint_effect_posterior_evaluation(
    strict_manifest: dict[str, Any],
    outcomes: Any,
    budgets: Sequence[int] = (128, 256),
    draws: int = 50000,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    offsets = np.asarray(outcomes["pairOffsets"], dtype=int)
    margin = float(strict_manifest["resolution"]["practicalMargin"])
    p_cutoff = float(strict_manifest["resolution"]["pairedP"])
    rows: list[dict[str, Any]] = []
    for index, pair in enumerate(strict_manifest["pairs"]):
        start, end = offsets[index], offsets[index + 2]
        left = np.asarray(outcomes["leftFailure"][start:end], dtype=np.uint8)
        right = np.asarray(outcomes["rightFailure"][start:end], dtype=np.uint8)
        row: dict[str, Any] = {"pair_id": pair["id"], "trials": int(end - start), "budgets": {}}
        for budget in budgets:
            target_left = left[budget:]
            target_right = right[budget:]
            target_gap = float(target_right.mean() - target_left.mean())
            target_p = paired_p_value(target_left, target_right)
            resolved = bool(target_p < p_cutoff and abs(target_gap) >= margin)
            practical_null = bool(target_p >= 0.2 and abs(target_gap) < margin)
            posterior = paired_gap_posterior(
                left[:budget], right[:budget], margin, draws,
                seed=2026081800 + 1009 * index + budget,
            )
            row["budgets"][str(budget)] = {
                **posterior,
                "target_gap": target_gap,
                "target_p": target_p,
                "target_resolved": resolved,
                "target_practical_null": practical_null,
            }
        rows.append(row)

    summary: dict[str, Any] = {"budgets": {}}
    for budget in budgets:
        key = str(budget)
        clear = [r for r in rows if r["budgets"][key]["target_resolved"] or r["budgets"][key]["target_practical_null"]]
        target = np.asarray([int(r["budgets"][key]["target_resolved"]) for r in clear], dtype=int)
        score = np.asarray([r["budgets"][key]["probability_meaningful_effect"] for r in clear], dtype=float)
        auc = None if len(np.unique(target)) < 2 else float(roc_auc_score(target, score))
        at_08 = score >= 0.8
        tp = int(np.sum(at_08 & (target == 1)))
        fp = int(np.sum(at_08 & (target == 0)))
        positives = int(np.sum(target == 1))
        negatives = int(np.sum(target == 0))
        summary["budgets"][key] = {
            "clear_pairs": int(len(clear)),
            "resolved_targets": positives,
            "practical_null_targets": negatives,
            "auc": auc,
            "threshold_0_8_tpr": None if positives == 0 else tp / positives,
            "threshold_0_8_fpr": None if negatives == 0 else fp / negatives,
        }
    return rows, summary


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
