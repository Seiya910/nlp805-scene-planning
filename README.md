# Scene Planning for Text-to-Image Generation

NLP805 project by Jinjie Wei.

The idea is to check whether a simple scene plan can help a text-to-image model follow spatial relations such as left, right, above, and below.

The initial proposal planned to compare direct prompting, unchecked planning, and checked planning on a small subset of T2I-CompBench.

## Files

- `presentations/proposal_JinjieWei.pptx`: First project presentation
- `example_plan.json`: a small scene-plan example
- `scene_plan.py`: basic checks for objects, boxes, and relations
- `split_prompts.py`: split prompts into development and evaluation sets

## Links

- [Overleaf proposal (editable)](https://www.overleaf.com/5674814873rnyjzpnvchnf#3ca2de)
- [T2I-CompBench](https://github.com/Karine-Huang/T2I-CompBench)

## Usage

```bash
python3 scene_plan.py example_plan.json
python3 split_prompts.py prompts.txt
```

## ScenePlan final report

ScenePlan follows MCCD's multi-agent parsing setup. It repairs the parsed layout
jointly and uses relation-guided layering, frequency smoothing, and early spatial
fusion during SDXL denoising. [MCCD (CVPR 2025)](https://openaccess.thecvf.com/content/CVPR2025/papers/Li_MCCD_Multi-Agent_Collaboration-based_Compositional_Diffusion_for_Complex_Text-to-Image_Generation_CVPR_2025_paper.pdf)

- `layout_repair.py` compares the original, sequential, and joint box layouts.
- `sceneplan_layers.py` places object latents, applies depth ordering, and smooths low-frequency edges.
- `sceneplan_fusion.py` and `sceneplan_diffusion.py` apply the spatial weight during SDXL denoising.
- `sceneplan_runner.py` accepts cached plans or a live planner factory.
- `run_sceneplan_eval.py` produces matched T2I-CompBench images. `summarize_compbench.py` summarizes the official scores.
- `benchmark_latency.py` and `summarize_latency.py` record and compare inference costs.

Cached plans use the same prompt text, object IDs, descriptions, and normalized
`[left, top, right, bottom]` boxes as `example_plan.json`. An optional `background`
string conditions the background branch. The renderer accepts `in_front_of`,
`behind`, and `under` for layer order, and `action_relations` for soft shared edges.
Gaussian sigma and boundary width default to 1 and 2 latent cells. Those are
implementation settings, since the report does not specify them.

The quality run uses 20 steps and guidance 7.0. The final timing profile uses a
single RTX 4090, 1024 × 1024, and 50 steps. A longer run keeps the same first-ten-step
fusion schedule. Optional component ablations produce new outputs when run.

[Quality evaluation](third_party/t2i_compbench/README.md#final-report-evaluation) ·
[Latency settings](latency_notes.md#final-report-timing)
