"""Generate matched ScenePlan images for the official T2I-CompBench evaluators.

JSON/JSONL prompts: {"category":"spatial", "prompt_id":"p1", "prompt":"A cup left of a plate."}
Supply seeds and dimensions explicitly; the paper specifies only 20 steps / CFG 7.
Images use <category>/<condition>/samples/<exact prompt>_<question_id:06d>.png.
Category order is preserved. Complex needs ten seed slots per prompt and prompts
in the official complex_val.txt order; this script does not infer that order.
Optional no_* variants are new ablations, not already reported measurements.
"""

import argparse
import hashlib
import json
from pathlib import Path
import unicodedata

CATEGORIES = ("color", "shape", "texture", "spatial", "non_spatial", "complex")
CONDITIONS = ("direct", "sceneplan", "no_repair", "no_depth", "no_smoothing", "no_schedule")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_key(row):
    return tuple(row[k] for k in ("condition", "category", "prompt_id", "seed"))


def save_manifest(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_prompts(path):
    content = Path(path).read_text(encoding="utf-8-sig")
    rows = ([json.loads(line) for line in content.splitlines() if line.strip()]
            if Path(path).suffix.lower() == ".jsonl" else json.loads(content))
    if not isinstance(rows, list) or not rows:
        raise ValueError("prompts must be a nonempty JSON list or JSONL file")
    seen, result = set(), []
    for row in rows:
        if (not isinstance(row, dict) or row.get("category") not in CATEGORIES
                or any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("prompt_id", "prompt"))):
            raise ValueError("each prompt needs category, prompt_id and exact prompt text")
        key = row["category"], row["prompt_id"]
        if key in seen:
            raise ValueError(f"duplicate prompt identity: {key}")
        seen.add(key)
        result.append({k: row[k] for k in ("category", "prompt_id", "prompt")})
    return result


def workload(prompts, seeds, conditions):
    counters = dict.fromkeys(CATEGORIES, 0)
    for row in prompts:
        prompt = row["prompt"]
        if any(c in prompt for c in ("/", "\\", "_")) or any(unicodedata.category(c) == "Cc" for c in prompt):
            raise ValueError(f"prompt cannot be represented by the official filename convention: {row['prompt_id']}")
        for seed in seeds:
            number = counters[row["category"]]
            counters[row["category"]] += 1
            filename = f"{prompt}_{number:06d}.png"
            if len(filename.encode("utf-8")) > 255:
                raise ValueError(f"official image filename exceeds 255 bytes: {row['prompt_id']}")
            for condition in conditions:
                yield {**row, "condition": condition, "seed": seed, "question_id": number,
                       "image_path": f"images/{row['category']}/{condition}/samples/{filename}"}


def validate_manifest(data, directory):
    """Check full paired coverage and actual image artifacts before summarizing scores."""
    from PIL import Image
    if (data.get("artifact_type") != "sceneplan_image_manifest"
            or data.get("schema_version") != 1 or data.get("status") != "complete"):
        raise ValueError("a complete schema_version=1 image manifest is required")
    if not data["prompts"] or not data["seeds"] or not data["conditions"] or set(data["conditions"]) - set(CONDITIONS):
        raise ValueError("manifest needs nonempty supported conditions, prompts and seeds")
    expected_rows = list(workload(data["prompts"], data["seeds"], data["conditions"]))
    expected = {artifact_key(row): row for row in expected_rows}
    if len(expected) != len(expected_rows) or len(expected) != data["expected_count"]:
        raise ValueError("duplicate or inconsistent workload")
    if len(data["images"]) != len(expected):
        raise ValueError("incomplete image manifest")
    root, seen = Path(directory).resolve(), set()
    size = data["settings"]["width"], data["settings"]["height"]
    for row in data["images"]:
        key = artifact_key(row)
        if key in seen or key not in expected or any(row.get(k) != v for k, v in expected[key].items()):
            raise ValueError(f"unexpected, duplicate or changed image record: {key}")
        seen.add(key)
        path = (root / row["image_path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file() or file_sha256(path) != row.get("sha256"):
            raise ValueError(f"missing or changed image: {path}")
        with Image.open(path) as image:
            if image.format != "PNG" or image.size != size:
                raise ValueError(f"incorrect image dimensions or format: {path}")
            image.verify()


def run_evaluation(args, runner_factory=None, plan_loader=None, timer_factory=None):
    prompts = load_prompts(args.prompts)
    conditions = list(CONDITIONS if args.all_ablations else (args.conditions or CONDITIONS[:2]))
    if (not args.seeds or any(type(s) is not int or not 0 <= s < 2**63 for s in args.seeds)
            or len(set(args.seeds)) != len(args.seeds) or len(set(conditions)) != len(conditions)
            or set(conditions) - set(CONDITIONS)):
        raise ValueError("provide unique supported conditions and unique nonnegative integer seeds")
    if any(p["category"] == "complex" for p in prompts) and len(args.seeds) != 10:
        raise ValueError("official Complex evaluation requires exactly ten ordered seeds per prompt")
    if any(value < 8 or value % 8 for value in (args.width, args.height)):
        raise ValueError("image width and height must be positive multiples of eight")
    jobs = list(workload(prompts, args.seeds, conditions))  # Validate names before loading the model.
    checkpoint = Path(args.checkpoint).expanduser()
    if checkpoint.is_dir():
        if not (checkpoint / "model_index.json").is_file():
            raise ValueError("local checkpoint needs Diffusers model_index.json")
        args.checkpoint = str(checkpoint.resolve())
    elif not args.revision or len(args.revision) != 40 or any(c not in "0123456789abcdef" for c in args.revision.lower()):
        raise ValueError("a Hub checkpoint requires an immutable 40-character --revision")
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    plans, plan_path = {}, None
    if any(condition != "direct" for condition in conditions):
        if not args.plans:
            raise ValueError("non-direct conditions require exact-text cached --plans")
        if plan_loader is None:
            from sceneplan_runner import load_cached_plans
            plan_loader = load_cached_plans
        plans = plan_loader(args.plans)
        for row in prompts:
            plan = plans.get(row["prompt"])
            if not isinstance(plan, dict) or plan.get("prompt", row["prompt"]) != row["prompt"]:
                raise ValueError(f"missing or mismatched cached plan: {row['prompt_id']}")
    settings = dict(dtype=args.dtype, steps=20, height=args.height, width=args.width,
                    guidance_scale=7.0, negative_prompt=None, plan_cache=bool(plans))
    data = dict(schema_version=1, artifact_type="sceneplan_image_manifest", status="planned",
                checkpoint=args.checkpoint, revision=args.revision, settings=settings,
                conditions=conditions, seeds=args.seeds, prompts=prompts, expected_count=len(jobs), images=[],
                optional_ablations=[c for c in conditions if c.startswith("no_")],
                prompts_source=dict(path=str(Path(args.prompts).resolve()), sha256=file_sha256(args.prompts)))
    output.mkdir(parents=True)
    if plans:
        plan_path = output / "used_plans.json"
        save_manifest(plan_path, [{"prompt": p, "plan": plans[p]} for p in dict.fromkeys(r["prompt"] for r in prompts)])
        data["plans_sha256"] = file_sha256(plan_path)
    manifest_path = output / "manifest.json"
    save_manifest(manifest_path, data)
    if args.dry_run:
        print(f"Planned {len(jobs)} images; no generation: {manifest_path}")
        return data
    try:
        if runner_factory is None:
            from sceneplan_runner import TimedScenePlan
            runner_factory = TimedScenePlan
        if timer_factory is None:
            from benchmark_latency import Timer
            timer_factory = lambda: Timer(lambda: None)
        # 同一pipeline和种子做配对 / Reuse one pipeline across every named condition.
        runner = runner_factory(model="sdxl-base", checkpoint=args.checkpoint, revision=args.revision,
                                settings=settings, plans=plan_path, variant="sceneplan" if plans else "direct")
        json.dumps(runner.metadata, allow_nan=False)
        data.update(status="running", runner_metadata=runner.metadata)
        save_manifest(manifest_path, data)
        for job in jobs:
            image = runner.generate(job["prompt"], job["seed"], timer_factory(), variant=job["condition"])
            path = output / job["image_path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() or image.size != (args.width, args.height):
                raise ValueError("image already exists or runner returned incorrect dimensions")
            image.save(path, format="PNG")
            data["images"].append(dict(job, sha256=file_sha256(path)))
        # 不把无同步计时当实验开销 / This quality run makes no latency claims.
        data["status"] = "complete"
        validate_manifest(data, output)
    except BaseException as error:
        data.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save_manifest(manifest_path, data)
    print(f"Validated {len(jobs)} image files: {manifest_path}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("prompts", "checkpoint", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--plans")
    parser.add_argument("--revision")
    for name in ("width", "height"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--conditions", nargs="+", choices=CONDITIONS, help="Default: direct sceneplan")
    selection.add_argument("--all-ablations", action="store_true", help="Include all four optional planned ablations")
    parser.add_argument("--dry-run", action="store_true")
    try:
        run_evaluation(parser.parse_args())
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
