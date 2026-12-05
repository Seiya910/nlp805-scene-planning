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


# Layer order：从远到近覆盖，有遮挡关系时优先满足关系，冲突时保留稳定顺序。
_FRONT_FIRST = {"in_front_of", "front_of", "occludes"}
_BACK_FIRST = {"behind", "under"}
_SOFT_EDGE_WIDTH = 2


def _relations(plan, key, object_ids):
    records = plan.get(key, [])
    if not isinstance(records, list):
        raise ValueError(f"plan.{key} must be a list")
    for relation in records:
        if not isinstance(relation, dict):
            raise ValueError(f"each {key} entry must be a dictionary")
        left, kind, right = (relation.get(name) for name in ("subject", "relation", "object"))
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError(f"each {key} entry needs a relation label")
        if not isinstance(left, str) or not isinstance(right, str):
            raise ValueError(f"each {key} entry needs subject and object ids")
        if "interaction" in relation and not isinstance(relation["interaction"], bool):
            raise ValueError("interaction must be a boolean")
        # A missing box can survive layout-repair fallback. It has no layer here.
        if left in object_ids and right in object_ids and left != right:
            yield left, kind, right, relation.get("interaction", False)


def _layer_order(plan, boxes, use_relations):
    depths = {}
    for obj in plan["objects"]:
        depth = obj.get("depth", 0)
        if isinstance(depth, bool) or not isinstance(depth, (int, float)) or not math.isfinite(depth):
            raise ValueError("object depth must be a finite number")
        depths[obj["id"]] = depth
    pending = sorted(boxes, key=depths.get, reverse=True)
    before = {obj_id: set() for obj_id in boxes}
    interactions = {obj_id: set() for obj_id in boxes}

    if use_relations:
        interactions_data = list(_relations(plan, "action_relations", boxes))
        for subject, kind, target, soft in _relations(plan, "relations", boxes):
            if kind in _FRONT_FIRST:
                before[subject].add(target)
            elif kind in _BACK_FIRST:
                before[target].add(subject)
            if soft or kind == "interacts_with":
                interactions_data.append((subject, kind, target, soft))
        for subject, _, target, _ in interactions_data:
            interactions[subject].add(target)
            interactions[target].add(subject)

    order = []
    while pending:
        ready = next((obj_id for obj_id in pending if not before[obj_id]), None)
        if ready is None:
            # Inconsistent depth edges: use parsed depth and input order for the rest.
            order.extend(pending)
            break
        order.append(ready)
        pending.remove(ready)
        for obj_id in pending:
            before[obj_id].discard(ready)
    return order, interactions


def _interaction_alpha(box, partners, boxes, owner, positions, patch):
    left, top, right, bottom = box
    alpha = torch.ones(patch.shape[-2:], dtype=patch.dtype, device=patch.device)
    for partner in partners:
        x0, y0, x1, y1 = boxes[partner]
        x0, y0 = max(x0, left), max(y0, top)
        x1, y1 = min(x1, right), min(y1, bottom)
        if x1 <= x0 or y1 <= y0:
            continue
        columns = torch.arange(x1 - x0, device=patch.device)
        rows = torch.arange(y1 - y0, device=patch.device)
        dx = torch.minimum(columns, x1 - x0 - 1 - columns)
        dy = torch.minimum(rows, y1 - y0 - 1 - rows)
        distance = torch.minimum(dy[:, None], dx[None, :])
        ramp = (0.5 + distance * (0.5 / _SOFT_EDGE_WIDTH)).clamp_max(1).to(patch.dtype)
        # Only fade against the named partner if that partner is the visible back layer.
        behind = owner[y0:y1, x0:x1] == positions[partner]
        region = alpha[y0 - top:y1 - top, x0 - left:x1 - left]
        region.copy_(torch.minimum(region, torch.where(behind, ramp, 1.0)))
    return alpha


# Region placement：刚性遮挡直接覆盖，交互物体只在共同边界附近做 alpha blend。
def compose_regions(background, object_latents, plan, *, use_relations=True):
    """Compose matching BCHW latents on a background using normalized xyxy boxes."""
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

    order, interactions = _layer_order(plan, boxes, use_relations)
    positions = {obj_id: i for i, obj_id in enumerate(order)}
    owner = (
        torch.full(shape[-2:], -1, dtype=torch.long, device=background.device)
        if any(interactions.values())
        else None
    )
    canvas = background.clone()
    for obj_id in order:
        box = boxes[obj_id]
        left, top, right, bottom = box
        patch = F.interpolate(
            object_latents[obj_id],
            size=(bottom - top, right - left),
            mode="bilinear",
            align_corners=False,
        )
        region = canvas[..., top:bottom, left:right]
        if interactions[obj_id]:
            alpha = _interaction_alpha(box, interactions[obj_id], boxes, owner, positions, patch)
            region.copy_(torch.lerp(region, patch, alpha))
        else:
            region.copy_(patch)
        if owner is not None:
            owner[top:bottom, left:right] = positions[obj_id]
    return canvas


def _boundary_band(boxes, height, width, band_width, device):
    band = torch.zeros((height, width), dtype=torch.bool, device=device)
    for left, top, right, bottom in boxes.values():
        x0, x1 = max(0, left - band_width), min(width, right + band_width)
        y0, y1 = max(0, top - band_width), min(height, bottom + band_width)
        band[y0:y1, x0:min(width, left + band_width)] = True
        band[y0:y1, max(0, right - band_width):x1] = True
        band[y0:min(height, top + band_width), x0:x1] = True
        band[max(0, bottom - band_width):y1, x0:x1] = True
    return band


def _gaussian_blur(latent, kernel):
    channels = latent.size(1)
    radius = kernel.numel() // 2
    horizontal = kernel.view(1, 1, 1, -1).expand(channels, -1, -1, -1)
    vertical = kernel.view(1, 1, -1, 1).expand(channels, -1, -1, -1)
    blurred = F.conv2d(
        F.pad(latent, (radius, radius, 0, 0), mode="replicate"),
        horizontal,
        groups=channels,
    )
    return F.conv2d(
        F.pad(blurred, (0, 0, radius, radius), mode="replicate"),
        vertical,
        groups=channels,
    )


# Frequency split：只在边界带内再平滑低频分量，高频残差原样加回。
def smooth_boundaries(latent, plan, *, sigma=1.0, boundary_width=2):
    """Gaussian smoothing near box edges, in units of latent cells."""
    _, _, height, width = _latent_shape(latent)
    if (
        isinstance(sigma, bool)
        or not isinstance(sigma, (int, float))
        or not math.isfinite(sigma)
        or sigma <= 0
    ):
        raise ValueError("sigma must be a finite positive number")
    if isinstance(boundary_width, bool) or not isinstance(boundary_width, int) or boundary_width < 0:
        raise ValueError("boundary_width must be a nonnegative integer")

    boxes = _pixel_boxes(plan, height, width)
    if not boxes or boundary_width == 0:
        return latent

    dtype = torch.float64 if latent.dtype == torch.float64 else torch.float32
    work = latent.to(dtype)
    radius = math.ceil(3 * sigma)
    offsets = torch.arange(-radius, radius + 1, dtype=dtype, device=latent.device)
    kernel = torch.exp(-0.5 * (offsets / sigma).square())
    kernel /= kernel.sum()
    low = _gaussian_blur(work, kernel)
    residual = work - low
    smooth_low = _gaussian_blur(low, kernel)
    band = _boundary_band(boxes, height, width, boundary_width, latent.device)
    return torch.where(band, smooth_low + residual, work).to(latent.dtype)
