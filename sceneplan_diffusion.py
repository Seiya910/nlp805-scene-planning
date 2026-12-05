"""Run ScenePlan's regional update inside the standard SDXL pipeline."""


class SDXLGenerator:
    def __init__(self, checkpoint, revision, settings):
        import torch
        from diffusers import StableDiffusionXLPipeline

        self.settings = settings
        self.device = torch.device(settings.get("device", "cuda:0"))
        options = {"torch_dtype": getattr(torch, settings["dtype"])}
        if revision:
            options["revision"] = revision
        self.pipe = StableDiffusionXLPipeline.from_pretrained(checkpoint, **options)
        self.pipe.to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.metadata = {
            "pipeline": type(self.pipe).__name__,
            "scheduler": {
                "class": type(self.pipe.scheduler).__name__,
                "config": dict(self.pipe.scheduler.config),
            },
            "watermark": self.pipe.watermark is not None,
        }

    def _region_options(self, prompt, plan, generator, negative, *, depth, smoothing, scheduled):
        import torch
        from diffusers.utils.torch_utils import randn_tensor

        from sceneplan_fusion import make_blender
        from sceneplan_layers import compose_regions, smooth_boundaries

        ids = [obj["id"] for obj in plan["objects"]]
        prompts = [prompt, plan.get("background", "")]
        prompts.extend(obj["description"] for obj in plan["objects"])
        settings = self.settings
        steps = settings["steps"]
        scale = self.pipe.vae_scale_factor
        shape = (
            1, self.pipe.unet.config.in_channels,
            settings["height"] // scale, settings["width"] // scale,
        )
        raw = randn_tensor(shape, generator=generator, device=self.device, dtype=self.pipe.unet.dtype)
        noise_state = generator.get_state()
        generators = [torch.Generator(device=generator.device).set_state(noise_state) for _ in prompts]
        blend = make_blender(plan, scheduled=scheduled, steps=steps)

        # Shared state：每个分支从同一份 latent 出发，scheduler 每步只调用一次。
        def finish_step(pipe, index, _timestep, values):
            if index == 0 and len(pipe.scheduler.timesteps) != steps:
                raise ValueError("ScenePlan needs one scheduler update per denoising step")
            latents = values["latents"]
            regions = dict(zip(ids, latents[2:].split(1)))
            composed = compose_regions(latents[1:2], regions, plan, use_relations=depth)
            if smoothing:
                composed = smooth_boundaries(
                    composed, plan,
                    sigma=settings.get("smoothing_sigma", 1.0),
                    boundary_width=settings.get("boundary_width", 2),
                )
            fused = blend(latents[:1], composed, index + 1)
            return {"latents": fused.expand_as(latents).contiguous()}

        return {
            "prompt": prompts,
            "negative_prompt": [negative] * len(prompts) if negative is not None else None,
            "generator": generators,
            "latents": raw.expand(len(prompts), -1, -1, -1).contiguous(),
            "callback_on_step_end": finish_step,
            "callback_on_step_end_tensor_inputs": ["latents"],
        }

    def _decode(self, latent):
        import torch

        vae = self.pipe.vae
        model_dtype = vae.dtype
        upcast = model_dtype == torch.float16 and vae.config.force_upcast
        if upcast:
            self.pipe.upcast_vae()
        try:
            dtype = next(vae.post_quant_conv.parameters()).dtype if upcast else vae.dtype
            latent = latent.to(dtype=dtype)
            mean = getattr(vae.config, "latents_mean", None)
            std = getattr(vae.config, "latents_std", None)
            if mean is not None and std is not None:
                mean = latent.new_tensor(mean).view(1, -1, 1, 1)
                std = latent.new_tensor(std).view(1, -1, 1, 1)
                latent = latent * std / vae.config.scaling_factor + mean
            else:
                latent = latent / vae.config.scaling_factor
            image = vae.decode(latent, return_dict=False)[0]
        finally:
            if upcast:
                vae.to(dtype=model_dtype)
        if self.pipe.watermark is not None:
            image = self.pipe.watermark.apply_watermark(image)
        return self.pipe.image_processor.postprocess(image, output_type="pil")[0]

    def generate(self, prompt, seed, timer, *, plan=None, depth=True, smoothing=True, scheduled=True):
        import torch

        settings = self.settings
        device = "cpu" if self.device.type == "mps" else self.device
        generator = torch.Generator(device=device).manual_seed(seed)
        negative = settings.get("negative_prompt")
        kwargs = {"prompt": prompt, "negative_prompt": negative, "generator": generator}
        with torch.inference_mode():
            with timer.stage("denoising", gpu=True):
                if plan is not None:
                    kwargs = self._region_options(
                        prompt, plan, generator, negative,
                        depth=depth, smoothing=smoothing, scheduled=scheduled,
                    )
                latents = self.pipe(
                    **kwargs, height=settings["height"], width=settings["width"],
                    num_inference_steps=settings["steps"],
                    guidance_scale=settings["guidance_scale"], output_type="latent",
                    num_images_per_prompt=1,
                ).images
            with timer.stage("decode", gpu=True):
                return self._decode(latents[:1])
