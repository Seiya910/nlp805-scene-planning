# T2I-CompBench

This folder records the T2I-CompBench integration used to evaluate the scene-planning
experiments in this project.

Upstream repository: [Karine-Huang/T2I-CompBench](https://github.com/Karine-Huang/T2I-CompBench)

Checked upstream revision:

```text
4aa404212eb5d06e5adbcd9cee696c750d0d25a5
```

Use the upstream `UniDet_eval/2D_spatial_eval.py` evaluator for Spatial.
The official evaluators and their weights are maintained upstream.

## Final report evaluation

`run_sceneplan_eval.py` takes real benchmark prompts with `category`, `prompt_id`,
and `prompt` fields. Give it the cached plans, SDXL-base checkpoint, image size,
and seeds. Images within each category and condition have the upstream
`samples/<prompt>_<question_id>.png` names. Start the evaluator for that category
from the matching run directory. Complex uses the official `complex_val.txt`
order and ten images per prompt.

`summarize_compbench.py` checks the completed image manifest and reads one official
`vqa_result.json` for each selected condition and category. Provide each file as
`--score CONDITION/CATEGORY=PATH` with the evaluator revision. Its full summary
has a separate score for Color, Shape, Texture, Spatial, Non-Spatial, and Complex.
Use `--categories` for a subset. Missing detections retain the scores assigned by
the official evaluator.

## Proposal pilot

The script accepts one normalized JSON object per line:

```json
{"prompt_id":"p01","condition":"direct","seed":0,"spatial_score":0.75,"both_objects_detected":true}
```

The expected conditions are `direct`, `unchecked_plan`, and `checked_plan`.

Run:

```bash
python3 third_party/t2i_compbench/summarize_results.py results.jsonl
```

## ScenePlan ablation

This section covers the earlier four-condition Spatial comparison.

`layout_repair.py` takes a single plan JSON or one cached MCP plan per JSONL row
with a `plan` field. It reports joint infeasibility and invalid layouts separately.
Satisfaction and displacement are calculated on valid plans with directional relations.

In the HCD integration, call `prepare_conditions(cached_plan)` from
`sceneplan_fusion.py` once per prompt. It returns the conditions and joint repair
status. Each condition contains the layout to pass to HCD and a `blend` function.
Call `blend(z_full, z_smooth, k)` at HCD's final blend before advancing to the next
timestep, with `k` counted from 1 to 20. Use the same SDXL-base checkpoint,
scheduler, guidance scale of 7.0, and ten seed IDs in all four conditions.
The project requires the original HCD implementation to generate the latents.

After running the upstream spatial evaluator, use the same JSONL schema above with
conditions `mccd`, `joint_repair`, `scheduled_fusion`, and `sceneplan`.
Keep scores for missing detections as returned by the evaluator.

```bash
python3 third_party/t2i_compbench/summarize_results.py results.jsonl --experiment sceneplan
```
