"""Connect SDXL generation to cached scene plans or an external live planner."""

import hashlib
import importlib
import json
from pathlib import Path

from sceneplan_diffusion import SDXLGenerator


VARIANTS = ("direct", "sceneplan", "no_repair", "no_depth", "no_smoothing", "no_schedule")


def load_cached_plans(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        data = json.loads(text)
        rows = data if isinstance(data, list) else [data]

    plans = {}
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not isinstance(row.get("plan", row), dict):
            raise ValueError(f"plan row {index} must contain a JSON object")
        plan = row.get("plan", row)
        prompt = row.get("prompt", plan.get("prompt"))
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"plan row {index} needs the original prompt")
        if plan.get("prompt", prompt) != prompt:
            raise ValueError(f"plan row {index} has conflicting prompt text")
        if prompt in plans and plans[prompt] != plan:
            raise ValueError(f"plan row {index} conflicts with an earlier plan for the same prompt")
        plans[prompt] = plan
    if not plans:
        raise ValueError("no cached plans found")
    return plans


def load_live_planner(entry):
    module, separator, factory = entry.partition(":")
    if not separator or not module or not factory:
        raise ValueError("planner must be module:factory")
    planner = getattr(importlib.import_module(module), factory)()
    metadata = getattr(planner, "metadata", None)
    if not callable(planner) or not isinstance(metadata, dict) or not metadata.get("mcp_model"):
        raise ValueError("planner must be callable and identify its mcp_model in metadata")
    return planner


def checked_plan(plan, prompt):
    from layout_repair import read_layout

    if not isinstance(plan, dict) or plan.get("prompt", prompt) != prompt:
        raise ValueError("the scene plan must match the original prompt")
    if not isinstance(plan.get("background", ""), str):
        raise ValueError("plan.background must be a string")
    objects = plan.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError("the plan needs at least one object")
    for obj in objects:
        if not isinstance(obj, dict) or not all(
            isinstance(obj.get(key), str) and obj[key].strip() for key in ("id", "description")
        ):
            raise ValueError("each object needs an id and a description")
    plan = {"relations": [], **plan}
    if not isinstance(plan["relations"], list) or not all(
        isinstance(relation, dict) for relation in plan["relations"]
    ):
        raise ValueError("plan.relations must be a list of objects")
    read_layout(plan, skip_unknown_objects=True)
    return plan


class TimedScenePlan:
    def __init__(self, *, model, checkpoint, revision, settings, plans=None, planner=None,
                 variant="sceneplan"):
        if model != "sdxl-base" or variant not in VARIANTS:
            raise ValueError("use sdxl-base and a supported ScenePlan variant")
        if plans is not None and planner is not None:
            raise ValueError("choose either cached plans or a live planner")
        if plans is None and planner is None and variant != "direct":
            raise ValueError("ScenePlan needs a cached plan file or a live planner")

        self.variant = variant
        self.plans = load_cached_plans(plans) if plans is not None else None
        self.planner = load_live_planner(planner) if planner is not None else None
        self.generator = SDXLGenerator(checkpoint, revision, settings)
        self.metadata = dict(self.generator.metadata)
        if self.planner is not None:
            self.metadata["mcp_model"] = self.planner.metadata["mcp_model"]
        self.metadata["plan_cache"] = self.plans is not None
        if plans is not None:
            self.metadata["plan_sha256"] = hashlib.sha256(Path(plans).read_bytes()).hexdigest()
        self.sample_metadata = {}

    def generate(self, prompt, seed, timer, *, variant=None):
        variant = self.variant if variant is None else variant
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant: {variant}")
        self.sample_metadata = {"variant": variant, "object_count": None, "repair_status": None}
        if variant == "direct":
            with timer.stage("generation", gpu=True):
                return self.generator.generate(prompt, seed, timer)

        # Planning scope：缓存方案可做配对实验，只有实时 planner 计 MCP 请求。
        if self.plans is not None:
            if prompt not in self.plans:
                raise ValueError("missing cached plan for this prompt")
            plan = self.plans[prompt]
        elif self.planner is not None:
            with timer.stage("mcp"):
                plan = self.planner(prompt, timer)
        else:
            raise ValueError("this variant needs a cached or live plan")

        from layout_repair import repair_layout

        with timer.stage("layout_repair"):
            plan = checked_plan(plan, prompt)
            status = "disabled"
            if variant != "no_repair":
                plan, status = repair_layout(plan)
        self.sample_metadata["object_count"] = len(plan["objects"])
        self.sample_metadata["repair_status"] = status

        with timer.stage("hcd", gpu=True):
            return self.generator.generate(
                prompt, seed, timer, plan=plan,
                depth=variant != "no_depth",
                smoothing=variant != "no_smoothing",
                scheduled=variant != "no_schedule",
            )
