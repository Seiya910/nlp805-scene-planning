# Three-object demo

[Video](sceneplan-demo.mp4) · [Input plan](plan.json) · [Expected layout output](expected.json)

The video shows joint layout repair, SDXL denoising, and two images generated with the same prompt and seed.

| Direct SDXL-base | ScenePlan + SDXL-base |
| --- | --- |
| ![Direct SDXL output](images/direct.png) | ![ScenePlan output](images/sceneplan.png) |

The saved images use SDXL-base at 1024 × 1024, 20 denoising steps, guidance scale 7.0, and seed 42. They were generated on an Apple GPU.

## Run layout repair

From the repository root with Python 3.12.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy==1.26.4 scipy==1.15.3
.venv/bin/python -m demo.run --expect demo/expected.json
```

## Generate the image pair

On Linux with a CUDA 12.4-compatible NVIDIA driver and Python 3.10.

```sh
python3.10 -m venv runs/demo-venv
runs/demo-venv/bin/python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
runs/demo-venv/bin/python -m pip install -r requirements-latency.txt
runs/demo-venv/bin/python run_sceneplan_eval.py \
  --prompts demo/prompts.jsonl --plans demo/plan.json \
  --checkpoint stabilityai/stable-diffusion-xl-base-1.0 \
  --revision 462165984030d82259a11f4367a4eed129e94a7b \
  --width 1024 --height 1024 --seeds 42 --output runs/three-object-demo
```

The command uses the included prompt and downloads the pinned SDXL-base checkpoint. The run writes the images and a manifest to `runs/three-object-demo/`. [Checkpoint files](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b)
