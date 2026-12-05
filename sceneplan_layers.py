"""Region placement and latent composition for ScenePlan."""

import math
from collections.abc import Mapping

import torch
from torch.nn import functional as F


# Region boxes：归一化 xyxy 转成半开区间，极小的合法框仍保留一个 latent cell。
def _pixel_boxes(plan, height, width):
    objects = plan.get("objects")
    if not isinstance(objects, list):
        raise ValueError("plan.objects must be a list")

    boxes = {}
    for obj in objects:
        if not isinstance(obj, dict):
            raise ValueError("each object must be a dictionary")
        obj_id = obj.get("id")
        if not isinstance(obj_id, str) or not obj_id or obj_id in boxes:
            raise ValueError("each object needs a unique nonempty id")
        coords = obj.get("bbox")
        if not isinstance(coords, (list, tuple)) or len(coords) != 4:
            raise ValueError(f"{obj_id} needs four bbox coordinates")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in coords
        ):
            raise ValueError(f"{obj_id} bbox coordinates must be finite numbers")
        x0, y0, x1, y1 = coords
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError(f"{obj_id} needs an ordered normalized xyxy bbox")
        left = min(width - 1, math.floor(x0 * width))
        top = min(height - 1, math.floor(y0 * height))
        boxes[obj_id] = (
            left,
            top,
            max(left + 1, math.ceil(x1 * width)),
            max(top + 1, math.ceil(y1 * height)),
        )
    return boxes


def _latent_shape(latent):
    if (
        not isinstance(latent, torch.Tensor)
        or latent.ndim != 4
        or not latent.is_floating_point()
        or any(dimension == 0 for dimension in latent.shape)
    ):
        raise ValueError("latents must be nonempty floating-point BCHW tensors")
    return latent.shape


# Region placement：每个物体 latent 缩放到自己的框，画布从背景开始。
def compose_regions(background, object_latents, plan):
    """Paint full-canvas object latents into their boxes in plan order."""
    shape = _latent_shape(background)
    boxes = _pixel_boxes(plan, *shape[-2:])
    if not isinstance(object_latents, Mapping) or set(object_latents) != set(boxes):
        raise ValueError("object_latents must map each object id to its latent")
    for region in object_latents.values():
        if (
            _latent_shape(region) != shape
            or region.device != background.device
            or region.dtype != background.dtype
        ):
            raise ValueError("object and background latents must share shape, device, and dtype")

    canvas = background.clone()
    for obj_id, (left, top, right, bottom) in boxes.items():
        patch = F.interpolate(
            object_latents[obj_id],
            size=(bottom - top, right - left),
            mode="bilinear",
            align_corners=False,
        )
        canvas[..., top:bottom, left:right] = patch
    return canvas
