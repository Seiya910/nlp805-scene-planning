"""Summarize actual official T2I-CompBench vqa_result.json files.

Supply one --score CONDITION/CATEGORY=PATH for every selected run/category.
Official rows contain question_id and answer. IDs must match the complete image
manifest; answers are averaged separately for each category, without filtering
negative values or failed detections. No overall benchmark mean is calculated.
Place this file beside run_sceneplan_eval.py.
"""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from run_sceneplan_eval import (
    CATEGORIES, CONDITIONS, artifact_key, file_sha256, validate_manifest,
)


def question_id(value):
    if isinstance(value, str) and value.isascii() and value.isdigit():
        value = int(value)
    if type(value) is not int or value < 0:
        raise ValueError(f"question_id must be a nonnegative integer: {value!r}")
    return value


def read_scores(path, expected):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: expected a nonempty list of official score rows")
    scores = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{path}: each score row must be an object")
        index = question_id(row.get("question_id"))
        if index not in expected or index in scores:
            raise ValueError(f"{path}: unexpected or duplicate question_id {index}")
        answer = row.get("answer")
        if isinstance(answer, bool) or not isinstance(answer, (str, int, float)):
            raise ValueError(f"{path}: answer for question_id {index} must be numeric")
        value = float(answer)
        if not math.isfinite(value):
            raise ValueError(f"{path}: nonfinite answer for question_id {index}")
        # 保留负分及检测失败分数 / Keep every finite official answer unchanged.
        scores[index] = value
    if set(scores) != set(expected):
        raise ValueError(f"{path}: missing {len(set(expected) - set(scores))} image scores")
    return scores


def score_paths(specifications, conditions, categories):
    paths = {}
    for specification in specifications:
        group, separator, filename = specification.partition("=")
        parts = group.split("/")
        if not separator or len(parts) != 2 or not filename:
            raise ValueError("--score must be CONDITION/CATEGORY=PATH")
        condition, category = parts
        if condition not in CONDITIONS or category not in CATEGORIES or tuple(parts) in paths:
            raise ValueError(f"unknown or duplicate score group: {group}")
        paths[condition, category] = Path(filename)
    required = {(condition, category) for condition in conditions for category in categories}
    if set(paths) != required:
        raise ValueError(f"score groups differ: missing={sorted(required - paths.keys())}, "
                         f"extra={sorted(paths.keys() - required)}")
    if len({path.resolve() for path in paths.values()}) != len(paths):
        raise ValueError("each condition and category needs its own evaluator output")
    return paths


def summarize(manifest, paths, categories):
    rows, sources = [], []
    for condition in manifest["conditions"]:
        for category in categories:
            images = [row for row in manifest["images"]
                      if row["condition"] == condition and row["category"] == category]
            expected = {question_id(row["question_id"]): artifact_key(row) for row in images}
            if not images or len(expected) != len(images):
                raise ValueError(f"missing or duplicate manifest question IDs: {condition}/{category}")
            path = paths[condition, category]
            scores = read_scores(path, expected)
            # 分类平均，不混合六种指标 / Report category means, not an overall score.
            rows.append({"condition": condition, "category": category,
                         "score": statistics.mean(scores.values()), "n_images": len(images),
                         "n_prompts": len({row["prompt_id"] for row in images})})
            sources.append({"condition": condition, "category": category,
                            "path": str(path.resolve()), "sha256": file_sha256(path)})
    return rows, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--score", action="append", required=True, metavar="CONDITION/CATEGORY=PATH")
    parser.add_argument("--evaluator-revision", required=True, help="exact official evaluator revision")
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=list(CATEGORIES))
    parser.add_argument("--output", type=Path, required=True, help="summary JSON to create")
    parser.add_argument("--csv", type=Path, help="optional long-format CSV to create")
    args = parser.parse_args()
    try:
        if len(set(args.categories)) != len(args.categories) or not args.evaluator_revision.strip():
            raise ValueError("categories must be unique and evaluator revision must be supplied")
        outputs = [args.output] + ([args.csv] if args.csv else [])
        if len({p.resolve() for p in outputs}) != len(outputs) or any(p.exists() for p in outputs):
            raise ValueError("output paths must be distinct new files")
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        # 复用生成端检查 / Validate the matched workload and image files before statistics.
        validate_manifest(manifest, args.manifest.parent)
        paths = score_paths(args.score, manifest["conditions"], args.categories)
        rows, sources = summarize(manifest, paths, args.categories)
        result = {"evaluator": "T2I-CompBench", "evaluator_revision": args.evaluator_revision,
                  "manifest": {"path": str(args.manifest.resolve()), "sha256": file_sha256(args.manifest)},
                  "sources": sources, "aggregation": "image_mean",
                  "categories": args.categories, "conditions": manifest["conditions"],
                  "matched_prompt_seed_sets": True,
                  "benchmark_subset": set(args.categories) != set(CATEGORIES), "rows": rows}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if args.csv:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            with args.csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, ["condition", "category", "score", "n_images", "n_prompts"])
                writer.writeheader()
                writer.writerows(rows)
        print(args.output)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
