# Latency test

## Final report timing

The final timing setup uses SDXL-base at 1024 × 1024 with 50 denoising steps on
one RTX 4090. Select it with `--config latency_final_settings.json`. The supplied
defaults are FP16, CFG 7.0, one warm-up, batch size 1, and seeds 0–9. Use prompts
with two or three objects and stable IDs. Matched runs share the checkpoint,
scheduler, prompts, and seeds.

- `fresh`: pass `--planner module:factory` for ScenePlan. The factory returns a planner
  that takes `(prompt, timer)`, returns a plan and sets `metadata["mcp_model"]`.
  Wrap each API request in `timer.agent(name)`.
- `cached`: give both runs the same `--plans` file. Only ScenePlan uses it. The time
  covers layout repair, denoising and decoding.
- `mccd` and `sld` need their own `--runner module:factory` adapters, which time their
  stages with the timer passed to `generate()`.

The logs record allocated and reserved GPU memory in MiB. This setup is separate from
the earlier 20-step setup below.

## Earlier 20-step setup

MCCD (Sec. 4.2) uses SD1.5, SD2.0-base, SD2.0 and SDXL-base with 20 steps and CFG 7.0
on one A800, with GPT-4o-mini for MCP. The paper does not give software versions,
resolution, dtype, scheduler, batch size, exact seeds or warm-up. Those settings below
are choices for this experiment.

## Environment

The supplied software setup is Ubuntu 22.04, Python 3.10.16, PyTorch 2.6.0,
torchvision 0.21.0 and CUDA 12.4 (with a compatible driver). Use an RTX 4090 for the
final profile and an A800 for the earlier profile. Other versions are in
`requirements-latency.txt`; each run also logs the actual GPU, driver, CUDA and packages.

```bash
conda create -n nlp805-latency python=3.10.16 -y
conda activate nlp805-latency
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-latency.txt
python -m pip check
mkdir -p runs
python -m pip freeze > runs/latency_environment.txt
nvidia-smi > runs/latency_gpu.txt
```

Other settings: 512x512, FP16, batch size 1, seeds 0-9, one warm-up run and no plan cache.
CPU offload, torch.compile, xFormers and the SDXL refiner are off, and each checkpoint
keeps its own scheduler. These settings are stored in `latency_settings.json` and are the
same for all compared conditions.

## Run

Set the four `path_or_repo` entries in `latency_settings.json` to local Diffusers folders
(each with `model_index.json`) or Hub repos. Local weights and configs are hashed before
timing; Hub repos must be pinned to a 40-character commit SHA.

```bash
# Try one prompt first and keep this output apart from the main runs.
CUDA_VISIBLE_DEVICES=0 python benchmark_latency.py --prompts data/eval.json --model sd15 --limit 1 --output runs/smoke_sd15.jsonl

# Then run the four backbones.
for model in sd15 sd20-base sd20 sdxl-base; do
  CUDA_VISIBLE_DEVICES=0 python benchmark_latency.py --prompts data/eval.json --model "$model"
done

python summarize_latency.py runs/latency_*.jsonl --output runs/latency_summary.json --csv runs/latency_summary.csv
```

Supply the benchmark prompts as `data/eval.json`, or use a JSONL file with
`prompt_id` and `prompt` fields. The script stops if the output file already exists.

## MCP/HCD runner

For the earlier 20-step setup, `direct` uses the included Diffusers runner. To time
the earlier ScenePlan version, pass `--runner module:factory`. The factory receives
the model, checkpoint, revision, and settings and returns an object with:

- `generate(prompt, seed, timer)`, which returns after the image is generated and decoded;
- `metadata` with the scheduler class and config, `mcp_model` (GPT-4o-mini or a snapshot),
  `plan_cache=False` and the other method settings.

Wrap the two stages in `timer.stage("mcp")` and `timer.stage("hcd", gpu=True)`, and each
API request (retries included) in `timer.agent(name)`. Instrument requests where they
happen and keep existing parallel calls unchanged.

Total latency includes API/network, CPU and GPU time, but not model loading, warm-up,
scoring or saving images. Loading time is reported separately. Stage times are inclusive,
so nested or parallel agent times are already part of MCP. GPU memory is the peak
allocated/reserved memory on the local GPU, excluding remote LLM memory. A failed run
is logged and stops the script.
The summary reports mean, median, P95 and the paired overhead.

## References

- MCCD: https://arxiv.org/abs/2505.02648
- PyTorch 2.6.0: https://pytorch.org/get-started/previous-versions/#v260
- Diffusers SD: https://huggingface.co/docs/diffusers/v0.32.2/api/pipelines/stable_diffusion/text2img
