#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from task1_core import (  # noqa: E402
    WEIGHT3_SHAPES,
    WEIGHT4_SHAPES,
    RecipeRecord,
    assign_exact_signatures,
    build_structural_cohort,
    coloured_triple_signature,
    canonical_cross_signature,
    joint_power_signature,
    rooted_tanner_graph,
    graph_bucket_key,
)
from bbqldpc.bicycle import buildBbMatrices  # noqa: E402


def digest_signature(signature: tuple[Any, ...] | None) -> str | None:
    if signature is None:
        return None
    return hashlib.sha256(repr(signature).encode()).hexdigest()


def recipe_row(recipe: RecipeRecord, cohort: str, class_id: str, active: bool = True) -> dict[str, Any]:
    return {
        "recipe_id": recipe.recipe_id,
        "cohort": cohort,
        "support_weight": recipe.support_weight,
        "order": recipe.order,
        "ell": recipe.shape[0],
        "m": recipe.shape[1],
        "n": recipe.n,
        "k": recipe.k,
        "a": [list(point) for point in recipe.a],
        "b": [list(point) for point in recipe.b],
        "graph_class_id": class_id,
        "active": bool(active),
    }


def main() -> None:
    started = time.time()
    feature_dir = ROOT / "features"
    result_dir = ROOT / "results"
    feature_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    records: dict[str, dict[str, Any]] = {}
    pair_rows: list[dict[str, Any]] = []
    control_rows: list[dict[str, Any]] = []
    cohort_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []

    expected_w3 = {
        8: (22, 16, 4),
        9: (19, 18, 6),
        12: (168, 83, 40),
        16: (212, 162, 76),
        18: (243, 235, 140),
        20: (496, 248, 156),
    }

    for order, shapes in WEIGHT3_SHAPES.items():
        name = f"weight3_order{order}"
        print(f"building {name}", flush=True)
        build_start = time.time()
        cohort = build_structural_cohort(name, 3, shapes, group_across_shapes=True)
        print(f"{name}: classes ready elapsed={time.time()-started:.2f}s", flush=True)
        signature_timing = assign_exact_signatures(cohort, include_bispectrum=True)
        print(f"{name}: signatures ready elapsed={time.time()-started:.2f}s", flush=True)
        active_classes = {class_index for pair in cohort.positive_class_pairs for class_index in pair}
        active_recipes = {
            recipe_index
            for class_index in active_classes
            for recipe_index in cohort.classes[class_index].members
        }
        recipe_to_class = {
            recipe_index: class_index
            for class_index, graph_class in enumerate(cohort.classes)
            for recipe_index in graph_class.members
        }
        active_controls = [
            (left, right)
            for left, right in cohort.equivalent_recipe_pairs
            if recipe_to_class[left] in active_classes
        ]

        for recipe_index in sorted(active_recipes):
            recipe = cohort.recipes[recipe_index]
            records[recipe.recipe_id] = recipe_row(
                recipe, name, cohort.classes[recipe_to_class[recipe_index]].class_id
            )

        for control_index, (left, right) in enumerate(active_controls):
            control_rows.append({
                "control_id": f"{name}:equiv:{control_index:05d}",
                "cohort": name,
                "corpus": "weight3",
                "order": order,
                "shape": "cross_shape_or_same_shape",
                "left_id": cohort.recipes[left].recipe_id,
                "right_id": cohort.recipes[right].recipe_id,
                "graph_class_id": cohort.recipes[left].graph_class_id,
                "control_kind": "exact_typed_tanner_equivalent_presentation",
            })

        for pair_index, (left_class_index, right_class_index) in enumerate(cohort.positive_class_pairs):
            left_class = cohort.classes[left_class_index]
            right_class = cohort.classes[right_class_index]
            left_recipe = cohort.recipes[left_class.first_member]
            right_recipe = cohort.recipes[right_class.first_member]
            pair_rows.append({
                "pair_id": f"{name}:pair:{pair_index:05d}",
                "cohort": name,
                "corpus": "weight3",
                "support_weight": 3,
                "order": order,
                "shape": "cross_shape_or_same_shape",
                "left_class_id": left_class.class_id,
                "right_class_id": right_class.class_id,
                "left_member_ids": json.dumps([cohort.recipes[i].recipe_id for i in left_class.members]),
                "right_member_ids": json.dumps([cohort.recipes[i].recipe_id for i in right_class.members]),
                "left_k": left_recipe.k,
                "right_k": right_recipe.k,
                "matched_k": left_recipe.k == right_recipe.k,
                "individual_power_separated": False,
                "cross_separated": left_class.cross_signature != right_class.cross_signature,
                "bispectrum_separated": left_class.bispectrum_signature != right_class.bispectrum_signature,
                "hierarchy_separated": (
                    left_class.cross_signature != right_class.cross_signature
                    or left_class.bispectrum_signature != right_class.bispectrum_signature
                ),
                "left_cross_digest": digest_signature(left_class.cross_signature),
                "right_cross_digest": digest_signature(right_class.cross_signature),
                "left_bispectrum_digest": digest_signature(left_class.bispectrum_signature),
                "right_bispectrum_digest": digest_signature(right_class.bispectrum_signature),
            })

        ambiguous_classes = len(active_classes)
        expected = expected_w3[order]
        observed = (len(cohort.recipes), len(cohort.classes), ambiguous_classes)
        if observed != expected:
            raise AssertionError((name, observed, expected))
        cross_ties = sum(
            cohort.classes[left].cross_signature == cohort.classes[right].cross_signature
            for left, right in cohort.positive_class_pairs
        )
        if cross_ties != 0:
            raise AssertionError((name, "unexpected cross ties", cross_ties))

        cohort_rows.append({
            "cohort": name,
            "corpus": "weight3",
            "order": order,
            "shape": ",".join(f"{ell}x{m}" for ell, m in shapes),
            "canonical_recipes": len(cohort.recipes),
            "typed_graph_classes": len(cohort.classes),
            "power_ambiguous_graph_classes": ambiguous_classes,
            "positive_pairs": len(cohort.positive_class_pairs),
            "matched_k_positive_pairs": sum(
                cohort.recipes[cohort.classes[left].first_member].k
                == cohort.recipes[cohort.classes[right].first_member].k
                for left, right in cohort.positive_class_pairs
            ),
            "equivalent_controls": len(active_controls),
            "cross_unresolved": cross_ties,
            "bispectrum_unresolved": sum(
                cohort.classes[left].bispectrum_signature == cohort.classes[right].bispectrum_signature
                for left, right in cohort.positive_class_pairs
            ),
            "graph_isomorphism_checks": cohort.isomorphism_checks,
        })
        timing_rows.append({
            "cohort": name,
            "build_seconds": time.time() - build_start,
            **signature_timing,
        })
        del cohort
        gc.collect()

    archived_weight4 = json.loads((ROOT / "inputs" / "CROSS_SPECTRUM_WEIGHT4_AUDIT.json").read_text())
    archived_by_shape = {tuple(row["shape"]): row for row in archived_weight4["shapes"]}
    weight4_total_recipes = 0
    weight4_total_pairs = 0
    weight4_cross_ties = 0
    weight4_bispectrum_ties = 0

    for shape in WEIGHT4_SHAPES:
        name = f"weight4_{shape[0]}x{shape[1]}"
        print(f"building {name}", flush=True)
        build_start = time.time()
        cohort = build_structural_cohort(name, 4, [shape], group_across_shapes=False)
        print(f"{name}: classes ready elapsed={time.time()-started:.2f}s", flush=True)
        signature_timing = assign_exact_signatures(cohort, include_bispectrum=True)
        print(f"{name}: signatures ready elapsed={time.time()-started:.2f}s", flush=True)
        active_classes = {class_index for pair in cohort.positive_class_pairs for class_index in pair}
        active_recipes = {
            recipe_index
            for class_index in active_classes
            for recipe_index in cohort.classes[class_index].members
        }
        recipe_to_class = {
            recipe_index: class_index
            for class_index, graph_class in enumerate(cohort.classes)
            for recipe_index in graph_class.members
        }
        active_controls = [
            (left, right)
            for left, right in cohort.equivalent_recipe_pairs
            if recipe_to_class[left] in active_classes
        ]

        for recipe_index in sorted(active_recipes):
            recipe = cohort.recipes[recipe_index]
            records[recipe.recipe_id] = recipe_row(
                recipe, name, cohort.classes[recipe_to_class[recipe_index]].class_id
            )
        for control_index, (left, right) in enumerate(active_controls):
            control_rows.append({
                "control_id": f"{name}:equiv:{control_index:05d}",
                "cohort": name,
                "corpus": "weight4",
                "order": shape[0] * shape[1],
                "shape": f"{shape[0]}x{shape[1]}",
                "left_id": cohort.recipes[left].recipe_id,
                "right_id": cohort.recipes[right].recipe_id,
                "graph_class_id": cohort.recipes[left].graph_class_id,
                "control_kind": "exact_typed_tanner_equivalent_presentation",
            })

        for pair_index, (left_class_index, right_class_index) in enumerate(cohort.positive_class_pairs):
            left_class = cohort.classes[left_class_index]
            right_class = cohort.classes[right_class_index]
            left_recipe = cohort.recipes[left_class.first_member]
            right_recipe = cohort.recipes[right_class.first_member]
            pair_rows.append({
                "pair_id": f"{name}:pair:{pair_index:05d}",
                "cohort": name,
                "corpus": "weight4",
                "support_weight": 4,
                "order": shape[0] * shape[1],
                "shape": f"{shape[0]}x{shape[1]}",
                "left_class_id": left_class.class_id,
                "right_class_id": right_class.class_id,
                "left_member_ids": json.dumps([cohort.recipes[i].recipe_id for i in left_class.members]),
                "right_member_ids": json.dumps([cohort.recipes[i].recipe_id for i in right_class.members]),
                "left_k": left_recipe.k,
                "right_k": right_recipe.k,
                "matched_k": left_recipe.k == right_recipe.k,
                "individual_power_separated": False,
                "cross_separated": left_class.cross_signature != right_class.cross_signature,
                "bispectrum_separated": left_class.bispectrum_signature != right_class.bispectrum_signature,
                "hierarchy_separated": (
                    left_class.cross_signature != right_class.cross_signature
                    or left_class.bispectrum_signature != right_class.bispectrum_signature
                ),
                "left_cross_digest": digest_signature(left_class.cross_signature),
                "right_cross_digest": digest_signature(right_class.cross_signature),
                "left_bispectrum_digest": digest_signature(left_class.bispectrum_signature),
                "right_bispectrum_digest": digest_signature(right_class.bispectrum_signature),
            })

        archived = archived_by_shape[shape]
        if len(cohort.recipes) != int(archived["canonical_recipes"]):
            raise AssertionError((shape, len(cohort.recipes), archived["canonical_recipes"]))
        cross_ties = sum(
            cohort.classes[left].cross_signature == cohort.classes[right].cross_signature
            for left, right in cohort.positive_class_pairs
        )
        if cross_ties != int(archived["unresolved_after_graph_orbit_cross"]):
            raise AssertionError((shape, cross_ties, archived["unresolved_after_graph_orbit_cross"]))
        bispectrum_ties = sum(
            cohort.classes[left].bispectrum_signature == cohort.classes[right].bispectrum_signature
            for left, right in cohort.positive_class_pairs
        )
        if bispectrum_ties != 0:
            raise AssertionError((shape, "unexpected bispectrum tie", bispectrum_ties))

        weight4_total_recipes += len(cohort.recipes)
        weight4_total_pairs += len(cohort.positive_class_pairs)
        weight4_cross_ties += cross_ties
        weight4_bispectrum_ties += bispectrum_ties
        cohort_rows.append({
            "cohort": name,
            "corpus": "weight4",
            "order": shape[0] * shape[1],
            "shape": f"{shape[0]}x{shape[1]}",
            "canonical_recipes": len(cohort.recipes),
            "typed_graph_classes": len(cohort.classes),
            "power_ambiguous_graph_classes": len(active_classes),
            "positive_pairs": len(cohort.positive_class_pairs),
            "matched_k_positive_pairs": sum(
                cohort.recipes[cohort.classes[left].first_member].k
                == cohort.recipes[cohort.classes[right].first_member].k
                for left, right in cohort.positive_class_pairs
            ),
            "equivalent_controls": len(active_controls),
            "cross_unresolved": cross_ties,
            "bispectrum_unresolved": bispectrum_ties,
            "graph_isomorphism_checks": cohort.isomorphism_checks,
            "archived_power_collision_classes": archived["power_collision_classes"],
            "archived_graph_classes_in_power_collisions": archived["graph_classes_in_power_collisions"],
        })
        timing_rows.append({
            "cohort": name,
            "build_seconds": time.time() - build_start,
            **signature_timing,
        })
        del cohort
        gc.collect()

    if weight4_total_recipes != 965 or weight4_cross_ties != 1 or weight4_bispectrum_ties != 0:
        raise AssertionError((weight4_total_recipes, weight4_cross_ties, weight4_bispectrum_ties))

    print(f"starting strict14 construction elapsed={time.time()-started:.2f}s", flush=True)
    strict_manifest = json.loads((ROOT / "inputs" / "strict_dataset.json").read_text())
    for pair_index, pair in enumerate(strict_manifest["pairs"]):
        member_ids: list[str] = []
        side_digests: dict[str, dict[str, str]] = {}
        for side in ("left", "right"):
            spec = pair[side]
            shape = tuple(int(x) for x in spec["shape"])
            a = tuple(tuple(int(value) for value in point) for point in spec["a"])
            b = tuple(tuple(int(value) for value in point) for point in spec["b"])
            hx, hz, k = buildBbMatrices(*shape, a, b)
            recipe_id = f"strict:{pair['pairId']}:{side}"
            recipe = RecipeRecord(
                recipe_id=recipe_id,
                support_weight=len(a),
                order=shape[0] * shape[1],
                shape=shape,
                a=a,
                b=b,
                hx=hx,
                hz=hz,
                k=int(k),
                graph=None,
                graph_key=("strict", pair["pairId"], side),
                power_signature=joint_power_signature(shape, a, b),
                graph_class_id=f"strict:{pair['pairId']}:{side}:class",
            )
            records[recipe_id] = recipe_row(recipe, "strict14", recipe.graph_class_id or "")
            member_ids.append(recipe_id)
            # The strict cohort stores the prospectively frozen GraphOrbitCross
            # decision in its manifest. Re-enumerating the full automorphism group
            # for its largest shapes is unnecessary for this replay and markedly
            # more expensive than the exhaustive small-group audit.
            side_digests[side] = {
                "cross": f"archived:{pair['pairId']}:{side}",
                "bispectrum": "not_computed_cross_already_separates",
            }

        left_id, right_id = member_ids
        left_record = records[left_id]
        right_record = records[right_id]
        power_tied = bool(pair["powerMatches"])
        cross_separated = bool(pair["crossDiffers"])
        bispectrum_separated = None
        if not power_tied or not cross_separated:
            raise AssertionError((pair["pairId"], power_tied, cross_separated))
        print(f"strict pair {pair_index + 1}/14: {pair['pairId']}", flush=True)
        pair_rows.append({
            "pair_id": f"strict14:pair:{pair_index:03d}:{pair['pairId']}",
            "cohort": "strict14",
            "corpus": "strict14",
            "support_weight": len(pair["left"]["a"]),
            "order": int(pair["shape"][0]) * int(pair["shape"][1]),
            "shape": f"{pair['shape'][0]}x{pair['shape'][1]}",
            "left_class_id": f"strict:{pair['pairId']}:left:class",
            "right_class_id": f"strict:{pair['pairId']}:right:class",
            "left_member_ids": json.dumps([left_id]),
            "right_member_ids": json.dumps([right_id]),
            "left_k": left_record["k"],
            "right_k": right_record["k"],
            "matched_k": left_record["k"] == right_record["k"],
            "distance": int(pair["distance"]),
            "individual_power_separated": False,
            "cross_separated": cross_separated,
            "bispectrum_separated": bispectrum_separated,
            "hierarchy_separated": cross_separated,
            "left_cross_digest": side_digests["left"]["cross"],
            "right_cross_digest": side_digests["right"]["cross"],
            "left_bispectrum_digest": side_digests["left"]["bispectrum"],
            "right_bispectrum_digest": side_digests["right"]["bispectrum"],
        })

    pair_frame = pd.DataFrame(pair_rows)
    control_frame = pd.DataFrame(control_rows)
    cohort_frame = pd.DataFrame(cohort_rows)
    timing_frame = pd.DataFrame(timing_rows)

    records_path = feature_dir / "TASK1_ACTIVE_RECORDS.json"
    pairs_path = feature_dir / "TASK1_STRUCTURAL_PAIRS.csv"
    controls_path = feature_dir / "TASK1_EQUIVALENCE_CONTROLS.csv"
    cohorts_path = result_dir / "cohort_counts.csv"
    timing_path = result_dir / "exact_signature_timings.csv"

    records_path.write_text(json.dumps({
        "schema_version": 1,
        "description": "All recipe presentations needed by Task-1 positive pairs and equivalence controls",
        "records": [records[key] for key in sorted(records)],
    }, indent=2))
    pair_frame.to_csv(pairs_path, index=False)
    control_frame.to_csv(controls_path, index=False)
    cohort_frame.to_csv(cohorts_path, index=False)
    timing_frame.to_csv(timing_path, index=False)

    report = {
        "schema_version": 1,
        "runtime_seconds": time.time() - started,
        "active_records": len(records),
        "structural_pairs": int(len(pair_frame)),
        "weight3_pairs": int((pair_frame["corpus"] == "weight3").sum()),
        "weight3_matched_k_pairs": int(((pair_frame["corpus"] == "weight3") & pair_frame["matched_k"]).sum()),
        "weight4_pairs": int((pair_frame["corpus"] == "weight4").sum()),
        "weight4_matched_k_pairs": int(((pair_frame["corpus"] == "weight4") & pair_frame["matched_k"]).sum()),
        "strict_pairs": int((pair_frame["corpus"] == "strict14").sum()),
        "equivalence_controls": int(len(control_frame)),
        "weight3_cross_unresolved": int(((pair_frame["corpus"] == "weight3") & ~pair_frame["cross_separated"]).sum()),
        "weight4_cross_unresolved": int(((pair_frame["corpus"] == "weight4") & ~pair_frame["cross_separated"]).sum()),
        "hierarchy_unresolved": int((~pair_frame["hierarchy_separated"]).sum()),
        "files": {
            "records": str(records_path.relative_to(ROOT)),
            "pairs": str(pairs_path.relative_to(ROOT)),
            "controls": str(controls_path.relative_to(ROOT)),
            "cohorts": str(cohorts_path.relative_to(ROOT)),
            "timings": str(timing_path.relative_to(ROOT)),
        },
    }
    report_path = result_dir / "BENCHMARK_BUILD_REPORT.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
