from layout_repair import read_layout, repair_layout


# 在原 HCD 最终融合处调用，k 从 1 开始。
def make_blender(plan, scheduled=False, *, steps=20):
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    boxes = []
    if scheduled:
        centers, half_sizes, pairs = read_layout(plan, skip_unknown_objects=True)
        for i in sorted({index // 2 for pair in pairs for index in pair}):
            section = slice(2 * i, 2 * i + 2)
            boxes.append((*centers[section], *half_sizes[section]))

    masks = {}

    def blend(z_full, z_smooth, k):
        if type(k) is not int or not 1 <= k <= steps:
            raise ValueError(f"expected a denoising step k from 1 to {steps}")
        if (z_full.shape != z_smooth.shape or z_full.device != z_smooth.device
                or z_full.dtype != z_smooth.dtype or z_full.ndim != 4):
            raise ValueError("HCD latents must share BCHW shape, device, and dtype")
        # Early fusion：沿用前 10 步的权重公式，更长的 run 保持 0.20 基线。
        if k >= 10 or not boxes:
            return 0.8 * z_full + 0.2 * z_smooth

        import torch

        height, width = z_full.shape[-2:]
        device = z_full.device
        key = (height, width, device)
        if key not in masks:
            u = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width
            v = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height
            mask = torch.zeros((height, width), device=device, dtype=torch.float32)
            for x, y, half_w, half_h in boxes:
                mx = (1 - ((u - x) / half_w).abs()).clamp_min(0)
                my = (1 - ((v - y) / half_h).abs()).clamp_min(0)
                mask = torch.maximum(mask, my[:, None] * mx[None, :])
            masks[key] = mask

        weight = 0.20 + 0.20 * masks[key] * ((10 - k) / 9)
        weight = weight.to(z_full.dtype)
        return (1 - weight) * z_full + weight * z_smooth

    return blend


# 同一份 cached MCP plan 生成四个对照，只做一次 joint repair。
def prepare_conditions(plan, *, steps=20):
    repaired, status = repair_layout(plan)
    variants = {
        "mccd": (plan, False),
        "joint_repair": (repaired, False),
        "scheduled_fusion": (plan, True),
        "sceneplan": (repaired, True),
    }
    conditions = {
        name: (layout, make_blender(layout, scheduled, steps=steps))
        for name, (layout, scheduled) in variants.items()
    }
    return conditions, status
