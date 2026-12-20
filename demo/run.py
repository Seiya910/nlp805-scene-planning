import argparse
import json
from pathlib import Path

import numpy as np

from layout_repair import read_layout, repair_layout, satisfies


DEMO = Path(__file__).resolve().parent


def compare(plan):
    start, _, edges = read_layout(plan)
    if not edges:
        raise ValueError("the demo needs at least one directional relation")

    result = {}
    # 共享起始框 / both passes repair the same plan.
    for method in ("original", "sequential", "joint"):
        fixed, status = (plan, "original") if method == "original" else repair_layout(plan, method)
        centers, _, _ = read_layout(fixed)
        result[method] = {
            "status": status,
            "all_relations_satisfied": satisfies(centers, edges),
            "centers": {
                obj["id"]: [round(float(x), 4) for x in xy]
                for obj, xy in zip(plan["objects"], centers.reshape(-1, 2))
            },
            "squared_center_displacement": round(float(np.sum((centers - start) ** 2)), 6),
        }
    return {"prompt": plan["prompt"], "layouts": result}


def main():
    parser = argparse.ArgumentParser(description="Compare the original, sequential and joint layouts.")
    parser.add_argument("--plan", type=Path, default=DEMO / "plan.json")
    parser.add_argument("--expect", type=Path, help="compare the output with a saved example")
    args = parser.parse_args()

    try:
        result = compare(json.loads(args.plan.read_text(encoding="utf-8")))
        if args.expect and result != json.loads(args.expect.read_text(encoding="utf-8")):
            parser.error("layout output differs from the saved example")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
