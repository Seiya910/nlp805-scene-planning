from collections import defaultdict

import numpy as np

from layout_repair import MARGIN, TOL, repair_layout

from .cases import INVERSE, SCENES, head
from .extraction import NEAREST, RULES


STARTS = 20
HALF_SIZE = 0.10


def edge_indices(relations, names):
    ids = {name: i for i, name in enumerate(names)}
    return tuple(sorted((ids[a], int(d == "above"), ids[b]) for a, d, b in relations))


def satisfies(centers, edges):
    return all(centers[b, axis] - centers[a, axis] >= MARGIN - TOL for a, axis, b in edges)


# 直接调用项目的修复函数 / reuse the same solver as the main project.
def repair(centers, edges, method="joint"):
    objects = [
        {"id": str(i), "bbox": [x - HALF_SIZE, y - HALF_SIZE, x + HALF_SIZE, y + HALF_SIZE]}
        for i, (x, y) in enumerate(centers)
    ]
    relations = [
        {"subject": str(a), "relation": ("left_of", "above")[axis], "object": str(b)}
        for a, axis, b in edges
    ]
    fixed, status = repair_layout({"objects": objects, "relations": relations}, method)
    if status not in {"repaired", "already_satisfied", "one_pass", "no_directional_relations"}:
        raise RuntimeError(f"unable to repair layout: {status}")
    boxes = np.array([obj["bbox"] for obj in fixed["objects"]])
    return (boxes[:, :2] + boxes[:, 2:]) / 2


def propagation(rows):
    grouped = defaultdict(list)
    for case, predictions in rows:
        grouped[case.scene].append((case, predictions))
    counts = defaultdict(lambda: {"trials": 0, "passed": 0})
    rng = np.random.default_rng(80501)
    for scene, group in sorted(grouped.items()):
        names = tuple(map(head, SCENES[scene[0]]))
        gold = edge_indices(group[0][0].gold, names)
        horizontal, vertical = sorted(gold, key=lambda edge: edge[1])
        a, axis, b = vertical
        swap = (1, 0, 2)
        predicted = [
            (rule, edge_indices(guesses[rule], names))
            for _, guesses in group for rule in RULES
        ]
        # 固定水平关系，只改竖直关系 / intervene on one triple at a time.
        edits = [
            ("correct", gold),
            ("attach", (horizontal, (swap[a], axis, swap[b]))),
            ("omit", (horizontal,)),
            ("reverse", (horizontal, (b, axis, a))),
        ]
        for _ in range(STARTS):
            start = rng.uniform(HALF_SIZE, 1 - HALF_SIZE, (3, 2))
            memo = {}
            for label, edges in predicted + edits:
                key = tuple(sorted(edges))
                if key not in memo:
                    memo[key] = satisfies(repair(start, key), gold)
                counts[label]["trials"] += 1
                counts[label]["passed"] += memo[key]
    return dict(counts)


def paired_example(rows):
    case, predictions = next(
        (case, guesses) for case, guesses in rows
        if case.scene == (0, "left", "above", "B") and case.form == "relative"
    )
    names = tuple(map(head, SCENES[0]))
    gold = edge_indices(case.gold, names)
    predicted = edge_indices(predictions[NEAREST], names)
    start = np.array([[0.65, 0.65], [0.35, 0.65], [0.50, 0.35]])
    mirror = start.copy()
    mirror[:, 0] = 1 - mirror[:, 0]
    pair = []
    for initial in (start, mirror):
        centers = repair(initial, predicted)
        pair.append({"centers": dict(zip(names, centers.round(4).tolist())),
                     "supplied_ok": satisfies(centers, predicted),
                     "reference_ok": satisfies(centers, gold)})
    return pair


# 反转约束顺序，保留同一起点 / order is the only difference in each pair.
def order_checks():
    rng = np.random.default_rng(80502)
    report = {}
    for size in (3, 4, 5):
        stats = {
            method: dict(pairs=0, forward_ok=0, reverse_ok=0, pass_changes=0, coordinate_changes=0)
            for method in ("sequential", "joint")
        }
        for _ in SCENES:
            for direction in INVERSE:
                axis = int(direction in ("above", "below"))
                edges = [
                    (i, axis, i + 1) if direction in ("left", "above") else (i + 1, axis, i)
                    for i in range(size - 1)
                ]
                for _ in range(STARTS):
                    start = rng.uniform(HALF_SIZE, 1 - HALF_SIZE, (size, 2))
                    for method, values in stats.items():
                        first = repair(start, edges, method)
                        second = repair(start, edges[::-1], method)
                        first_ok, second_ok = satisfies(first, edges), satisfies(second, edges)
                        values["pairs"] += 1
                        values["forward_ok"] += first_ok
                        values["reverse_ok"] += second_ok
                        values["pass_changes"] += first_ok != second_ok
                        values["coordinate_changes"] += int(np.max(np.abs(first - second)) > 1e-6)
        report[size] = stats
    return report
