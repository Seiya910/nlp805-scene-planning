"""Measure real inference; legacy and final profiles are recorded separately.

Custom factories return generate(prompt, seed, timer) and metadata. Actual API
requests use timer.agent(name); GPU stages use timer.stage(name, gpu=True).
"""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import platform
import subprocess
import threading
import time
import uuid
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

PIPELINES = {
    "sd15": "StableDiffusionPipeline",
    "sd20-base": "StableDiffusionPipeline",
    "sd20": "StableDiffusionPipeline",
    "sdxl-base": "StableDiffusionXLPipeline",
}
CONDITIONS = ("direct", "sceneplan", "mccd", "sld")
FINAL_PROFILE = "final_sdxl_4090_1024_50"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def checkpoint_hash(path):
    # 只做一次文件摘要，放在计时之前，避免同一路径换权重后误配对。
    result = hashlib.sha256()
    for file in sorted(Path(path).rglob("*")):
        if file.is_file() and file.suffix in (".json", ".safetensors", ".bin", ".txt") and ".cache" not in file.parts:
            result.update(str(file.relative_to(path)).encode())
            with file.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    result.update(chunk)
    return result.hexdigest()


def read_prompts(path, require_ids=False):
    text = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix == ".json":
        rows = json.loads(text)
    elif Path(path).suffix == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        rows = [line.strip() for line in text.splitlines() if line.strip()]
    if not isinstance(rows, list) or not rows:
        raise ValueError("prompt file must contain a nonempty list")
    result, ids = [], set()
    for i, row in enumerate(rows, 1):
        if require_ids and (not isinstance(row, dict) or "prompt_id" not in row):
            raise ValueError("final-profile prompts need explicit prompt_id and prompt fields")
        row = {"prompt_id": f"p{i:04d}", "prompt": row} if isinstance(row, str) else row
        if not isinstance(row, dict) or not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise ValueError(f"invalid prompt at row {i}")
        prompt_id = str(row.get("prompt_id", f"p{i:04d}"))
        if not prompt_id.strip() or prompt_id in ids:
            raise ValueError(f"empty or duplicate prompt_id: {prompt_id}")
        ids.add(prompt_id)
        result.append((prompt_id, row["prompt"]))
    return result


class Timer:
    def __init__(self, sync):
        self.sync = sync
        self.seconds = defaultdict(float)
        self.calls = Counter()
        self.lock = threading.Lock()

    @contextmanager
    def stage(self, name, gpu=False):
        # API/CPU 阶段不做 CUDA sync，避免改变并行 agent 的执行方式。
        if gpu:
            self.sync()
        start = time.perf_counter()
        try:
            yield
        finally:
            if gpu:
                self.sync()
            with self.lock:
                self.seconds[name] += time.perf_counter() - start

    @contextmanager
    def agent(self, name):
        # 每次实际请求记一次；若有 retry，需要在每次请求处分别计数。
        with self.lock:
            self.calls[name] += 1
        with self.stage("agent:" + name):
            yield


class DirectRunner:
    def __init__(self, model, checkpoint, revision, settings):
        import diffusers
        import torch
        options = {"torch_dtype": getattr(torch, settings["dtype"])}
        if revision:
            options["revision"] = revision
        cls = getattr(diffusers, PIPELINES[model])
        self.pipe = cls.from_pretrained(checkpoint, **options).to("cuda:0")
        self.pipe.set_progress_bar_config(disable=True)
        self.settings = settings
        # 保留 checkpoint 自带 scheduler，不擅自换成 DDIM/Euler。
        self.metadata = {"scheduler": {"class": type(self.pipe.scheduler).__name__,
                                      "config": dict(self.pipe.scheduler.config)},
                         "pipeline": type(self.pipe).__name__,
                         "safety_checker": getattr(self.pipe, "safety_checker", None) is not None}

    def generate(self, prompt, seed, timer):
        import torch
        s = self.settings
        with torch.inference_mode(), timer.stage("generation", gpu=True):
            generator = torch.Generator(device="cuda:0").manual_seed(seed)
            self.pipe(prompt, generator=generator, width=s["width"], height=s["height"],
                      num_inference_steps=s["steps"], guidance_scale=s["guidance_scale"],
                      negative_prompt=s["negative_prompt"], num_images_per_prompt=1,
                      output_type="pil")  # 包含 VAE decode，不包含保存图片。


def environment(torch):
    packages = {}
    for name in ("torch", "torchvision", "diffusers", "transformers", "accelerate",
                 "safetensors", "huggingface-hub", "numpy", "Pillow"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        driver = "unknown"
    return {"python": platform.python_version(), "os": platform.platform(),
            "gpu": torch.cuda.get_device_name(0), "cuda_runtime": torch.version.cuda,
            "driver": driver, "packages": packages}


def protocol(config, model, scope=None, experiment_id=None):
    profile = config.get("profile_id", "legacy_mccd_20step")
    final = profile == FINAL_PROFILE
    if profile not in ("legacy_mccd_20step", FINAL_PROFILE):
        raise ValueError("unknown profile_id")
    scope = scope or config.get("measurement_scope", "fresh")
    if scope not in ("fresh", "cached") or (not final and scope != "fresh"):
        raise ValueError("cached scope requires the final profile")
    experiment_id = experiment_id or config.get("experiment_id", "legacy")
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError("experiment_id must be a nonempty string")
    settings, timing = dict(config["generation"]), config["timing"]
    if final:
        if (model != "sdxl-base" or settings["steps"] != 50
                or settings["width"] != 1024 or settings["height"] != 1024):
            raise ValueError("final profile: SDXL-base, 1024x1024 and 50 steps")
    elif settings["steps"] != 20:
        raise ValueError("legacy paper profile uses 20 steps")
    guidance = settings["guidance_scale"]
    if (isinstance(guidance, bool) or not isinstance(guidance, (int, float))
            or not math.isfinite(guidance) or guidance < 0):
        raise ValueError("guidance_scale must be a finite nonnegative number")
    if not final and guidance != 7.0:
        raise ValueError("legacy paper profile uses CFG 7.0")
    if settings["batch_size"] != 1:
        raise ValueError("the latency loop measures one image at a time")
    if settings.get("device", "cuda:0") not in ("cuda", "cuda:0"):
        raise ValueError("latency settings must use the single visible CUDA device")
    if settings["scheduler"] != "checkpoint":
        raise ValueError("retain the checkpoint scheduler in paired runs")
    if not final and settings["plan_cache"] is not False:
        raise ValueError("legacy profile uses uncached planning")
    settings["plan_cache"] = scope == "cached"
    if any(type(settings[k]) is not int or settings[k] < 8 or settings[k] % 8
           for k in ("width", "height")):
        raise ValueError("width/height must be positive multiples of eight")
    if settings["dtype"] not in ("float16", "bfloat16", "float32"):
        raise ValueError("invalid dtype")
    seeds = timing["seeds"]
    if (not isinstance(seeds, list) or not seeds
            or any(type(x) is not int or x < 0 for x in seeds)
            or len(seeds) != len(set(seeds))):
        raise ValueError("seeds must be unique nonnegative integers")
    if (type(timing["warmup"]) is not int or timing["warmup"] < 0
            or type(timing["repeats"]) is not int or timing["repeats"] < 1):
        raise ValueError("invalid warmup/repeats")
    return profile, experiment_id, scope, settings, timing


def check_measurement(condition, scope, timer):
    if scope == "cached" and (timer.calls or "mcp" in timer.seconds):
        raise ValueError("cached-plan timing must not run live mcp or agent requests")
    if condition == "direct":
        if timer.calls:
            raise ValueError("direct generation must not make agent requests")
        return
    if not {"hcd", "generation", "denoising"}.intersection(timer.seconds):
        raise ValueError("runner must record actual generation/denoising time")
    if condition == "sceneplan":
        if "hcd" not in timer.seconds:
            raise ValueError("ScenePlan runner must time hcd")
        if scope == "fresh" and ("mcp" not in timer.seconds or not timer.calls):
            raise ValueError("fresh ScenePlan must time mcp and count actual API requests")
        if scope == "cached" and not {"layout_repair", "repair", "layout"}.intersection(timer.seconds):
            raise ValueError("cached ScenePlan must record its actual repair stage")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompts", required=True)
    p.add_argument("--model", choices=PIPELINES, required=True)
    p.add_argument("--condition", choices=CONDITIONS, default="direct")
    p.add_argument("--config", default="latency_settings.json")
    p.add_argument("--checkpoint", help="原实验的本地 Diffusers checkpoint，或固定 revision 的 Hub repo")
    p.add_argument("--revision", help="Hub checkpoint 必须给出 40 位 commit SHA")
    p.add_argument("--runner", help="真实推理适配器 module:factory；external baselines 必须指定")
    p.add_argument("--scope", choices=("fresh", "cached"), help="fresh MCP 或 cached-plan scope")
    p.add_argument("--experiment-id", help="matched runs share this ID")
    plan_input = p.add_mutually_exclusive_group()
    plan_input.add_argument("--plans", help="cached plan JSON/JSONL; forwarded as runner option plans")
    plan_input.add_argument("--planner", help="live planner factory; forwarded as runner option planner")
    p.add_argument("--limit", type=int, help="只跑前 N 条，便于 smoke test")
    p.add_argument("--allow-other-gpu", action="store_true", help="测试其他 GPU，结果会记录实际型号")
    p.add_argument("--output")
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("limit must be positive")
    try:
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        profile, experiment_id, scope, s, timing = protocol(
            config, args.model, args.scope, args.experiment_id)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        p.error(str(exc))
    final = profile == FINAL_PROFILE
    seeds = timing["seeds"]
    if args.condition in ("mccd", "sld") and not args.runner:
        p.error("external mccd/sld baselines require an explicit --runner")
    runner_ref = args.runner
    if args.condition == "sceneplan" and not runner_ref:
        runner_ref = config.get("runner") or ("sceneplan_runner:TimedScenePlan" if final else None)
        if not runner_ref:
            p.error("ScenePlan requires the real MCP/HCD --runner")
    builtin_final_direct = final and args.condition == "direct" and not runner_ref
    if builtin_final_direct:
        runner_ref = "sceneplan_runner:TimedScenePlan"
    if runner_ref and (not isinstance(runner_ref, str) or ":" not in runner_ref):
        p.error("runner must be module:factory")
    options = config.get("runner_options", {})
    if not isinstance(options, dict):
        p.error("runner_options must be an object")
    options = dict(options)
    if args.plans:
        options.pop("planner", None)
        options["plans"] = args.plans
    if args.planner:
        options.pop("plans", None)
        options["planner"] = args.planner
    if set(options).intersection(("model", "checkpoint", "revision", "settings")):
        p.error("runner_options cannot override shared generation arguments")
    if args.condition == "sceneplan" and runner_ref == "sceneplan_runner:TimedScenePlan":
        required_input = "planner" if scope == "fresh" else "plans"
        different_input = "plans" if scope == "fresh" else "planner"
        if not options.get(required_input) or options.get(different_input):
            p.error(f"{scope} ScenePlan needs --{required_input}")
    plans_sha256 = None
    if scope == "cached":
        if not options.get("plans"):
            p.error("cached scope requires --plans (also for the matched direct run)")
        try:
            plans_sha256 = hashlib.sha256(Path(options["plans"]).read_bytes()).hexdigest()
        except (OSError, TypeError) as exc:
            p.error(str(exc))
    model_config = config["checkpoints"][args.model]
    checkpoint = args.checkpoint or model_config["path_or_repo"]
    revision = args.revision or model_config["revision"]
    if not checkpoint:
        p.error("set --checkpoint to the original model; no automatic community-mirror substitution")
    if Path(checkpoint).is_dir():
        checkpoint = str(Path(checkpoint).resolve())
        if not (Path(checkpoint) / "model_index.json").is_file():
            p.error("local checkpoint needs Diffusers model_index.json")
        checkpoint_identity = checkpoint_hash(checkpoint)
    elif not revision or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision.lower()):
        p.error("Hub checkpoints need an immutable 40-character --revision")
    else:
        checkpoint_identity = checkpoint + "@" + revision
    filename = (f"latency_{profile}_{scope}_{args.model}_{args.condition}.jsonl" if final
                else f"latency_{args.model}_{args.condition}.jsonl")
    output = Path(args.output or f"runs/{filename}")
    if output.exists():
        p.error(f"output already exists: {output}; choose a new file")
    try:
        prompts = read_prompts(args.prompts, require_ids=final)
    except (OSError, TypeError, ValueError) as exc:
        p.error(str(exc))
    if args.limit:
        prompts = prompts[:args.limit]

    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        p.error("use one visible CUDA GPU, e.g. CUDA_VISIBLE_DEVICES=0")
    env = environment(torch)
    expected_gpu = "4090" if final else "A800"
    if expected_gpu not in env["gpu"] and not args.allow_other_gpu:
        p.error(f"{profile} expects {expected_gpu}; --allow-other-gpu records a different-hardware test")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    sync = lambda: torch.cuda.synchronize(0)
    sync()
    start = time.perf_counter()
    factory = DirectRunner
    runner_entry = Path(__file__)
    if builtin_final_direct:
        from sceneplan_runner import TimedScenePlan
        factory = TimedScenePlan
        module = importlib.import_module("sceneplan_runner")
        runner_entry = Path(module.__file__)
    elif runner_ref:
        module, name = runner_ref.split(":", 1)
        module = importlib.import_module(module)
        factory = getattr(module, name)
        runner_entry = Path(module.__file__)
    kwargs = dict(model=args.model, checkpoint=checkpoint, revision=revision, settings=s)
    if builtin_final_direct:
        kwargs["variant"] = "direct"
    elif runner_ref and ("runner_options" in config or args.plans or args.planner):
        kwargs.update(options)
    runner = factory(**kwargs)
    sync()
    load_s = time.perf_counter() - start
    runner_digest = hashlib.sha256(runner_entry.read_bytes()).hexdigest()
    if not isinstance(getattr(runner, "metadata", None), dict) or "scheduler" not in runner.metadata:
        p.error("runner.metadata must include the actual scheduler class/config")
    if args.condition == "sceneplan":
        mcp_model = runner.metadata.get("mcp_model", "")
        if scope == "fresh":
            if not isinstance(mcp_model, str) or not mcp_model:
                p.error("fresh runner.metadata must identify the actual MCP model/snapshot")
            if not final and not (mcp_model == "gpt-4o-mini" or mcp_model.startswith("gpt-4o-mini-")):
                p.error("legacy profile uses GPT-4o-mini")
        if runner.metadata.get("plan_cache") is not (scope == "cached"):
            p.error("runner.metadata plan_cache must match the requested timing scope")
    for _ in range(timing["warmup"]):
        runner.generate(prompts[0][1], seeds[0], Timer(sync))
        sync()

    comparison = {"model": args.model, "checkpoint": checkpoint, "revision": revision,
                  "checkpoint_identity": checkpoint_identity,
                  "generation": s, "scheduler": runner.metadata["scheduler"],
                  "environment": env, "timing": timing}
    identifiers = {"profile_id": profile, "experiment_id": experiment_id,
                   "measurement_scope": scope, "prompt_set_sha256": digest(prompts),
                   "cached_plans_sha256": plans_sha256}
    # Pairing：scope、prompt set 和配置一起决定哪些记录可以配对。
    comparison.update(identifiers)
    run_id = uuid.uuid4().hex
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        for prompt_id, prompt in prompts:
            for seed in seeds:
                for repeat in range(timing["repeats"]):
                    timer = Timer(sync)
                    sync()
                    torch.cuda.reset_peak_memory_stats(0)
                    start = time.perf_counter()
                    error = None
                    try:
                        runner.generate(prompt, seed, timer)
                        sync()
                        check_measurement(args.condition, scope, timer)
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                    elapsed = time.perf_counter() - start
                    row = {"schema_version": 2, "run_id": run_id,
                           "comparison_id": digest(comparison), **comparison,
                           "condition": args.condition, "runner": runner_ref or "diffusers",
                           "runner_entry_sha256": runner_digest,
                           "runner_metadata": runner.metadata, "model_load_s": load_s,
                           "sample_metadata": getattr(runner, "sample_metadata", {}) if error is None else {},
                           "prompt_id": prompt_id, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                           "seed": seed, "repeat": repeat, "status": "failed" if error else "ok",
                           "latency_s": None if error else elapsed, "error": error,
                           "stage_seconds": dict(timer.seconds), "agent_calls": dict(timer.calls),
                           "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated(0) / 2**20,
                           "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved(0) / 2**20}
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    if error:
                        raise SystemExit(f"stopped; failure saved in {output}: {error}")
                    print(f"{args.model} {args.condition} {prompt_id} seed={seed}: {elapsed:.3f}s")


if __name__ == "__main__":
    main()
