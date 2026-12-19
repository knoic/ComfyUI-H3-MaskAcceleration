"""Target-only token routing for ComfyUI's native MiniMax H3."""
import logging
from contextlib import nullcontext
import comfy.model_prefetch as prefetch
from threading import RLock
from functools import lru_cache

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn.functional as F
from comfy.patcher_extension import WrappersMP
from comfy.cli_args import args as comfy_args


_compiler_lock = RLock()


def dynamic_token_forward(executor, *args, **kwargs):
    # H3 starts its allocation graph before DIFFUSION_MODEL wrappers run.
    # APPLY_MODEL encloses that call. Keep AIMDO weight streaming enabled.
    with _compiler_lock:
        previous = getattr(comfy_args, "disable_comfy_compiler", True)
        if previous:
            return executor(*args, **kwargs)
        comfy_args.disable_comfy_compiler = True
        try:
            return executor(*args, **kwargs)
        finally:
            comfy_args.disable_comfy_compiler = previous


def capture_mask(executor, x, timestep, context, transformer_options, **kwargs):
    # Keep the current sampler's mask local to this forward, including CFG calls.
    opts = dict(transformer_options, _h3_auto_mask=kwargs.get("denoise_mask"))
    return executor(x, timestep, context, opts, **kwargs)


def auto_selection(mask, t, h, w, margin, fraction, invert, *settings):
    if not torch.is_tensor(mask) or mask.ndim != 5 or mask.shape[2] != t:
        return None
    dh, dw = h - mask.shape[-2], w - mask.shape[-1]
    if dh not in (0, 1) or dw not in (0, 1):
        return None
    m = mask[0, 0].detach().float()
    frames = F.pad((1 - m if invert else m)[:, None], (0, dw, 0, dh), mode="replicate")
    return selection(frames, t, h // 2, w // 2, margin, fraction, *settings)


def protection(frames, margin, fade, curve, radius):
    # Foreground and its margin stay intact. Empty slices have no implicit border.
    weights = np.zeros(frames.shape, dtype=np.float32)
    for out, fg in zip(weights, frames):
        if not fg.any():
            continue
        if not fade:
            out[:] = fg
            continue
        d = distance_transform_edt(~fg)
        u = np.clip((d - margin) / (fade + 1), 0, 1)
        out[:] = (1 + np.cos(np.pi * u)) / 2 if curve == "cosine" else 1 - u
    # Always read the original slices to avoid propagating across the clip.
    result = weights.copy()
    for offset in range(1, min(radius + 1, len(frames))):
        strength = 1 - offset / (radius + 1)
        np.maximum(result[offset:], weights[:-offset] * strength, out=result[offset:])
        np.maximum(result[:-offset], weights[offset:] * strength, out=result[:-offset])
    return result


def selection(mask, t, h, w, margin, fraction, fade, curve, radius, per_frame):
    grid = F.adaptive_max_pool2d(mask, (h, w)).float().cpu()
    if not torch.isfinite(grid).all():
        return None
    if not per_frame:
        grid = grid.amax(0, keepdim=True)
    elif len(grid) not in (1, t):
        # Manual pixel-frame masks follow H3's repeating 17-frame groups.
        spans = [1 if i % 5 == 0 else 4 for i in range(t)]
        if sum(spans) == len(grid):
            grid = torch.stack([g.amax(0) for g in grid.split(spans)])
        else:
            logging.warning("H3 Mask Acceleration: ambiguous manual frame count, using mask union")
            grid = grid.amax(0, keepdim=True)
    if not fade and margin:
        grid = F.max_pool2d(grid, 2 * margin + 1, 1, margin)
    fg = grid[:, 0].numpy() > .01
    if not fg.any() or fg.all():
        return None
    weights = protection(fg, margin, fade, curve, radius)
    ranks = np.array([[0,8,2,10],[12,4,14,6],[3,11,1,9],[15,7,13,5]])
    pattern = ranks[np.arange(h)[:, None] % 4, np.arange(w) % 4]
    keep = pattern < np.rint(16 * (fraction + (1 - fraction) * weights))
    if keep.all():
        return None
    return torch.from_numpy(np.flatnonzero(np.broadcast_to(keep, (t,h,w))).astype(np.int64))


def compact(args, video):
    layout = args["layout"]
    a, b, kind = layout.segments[-1]
    x = args["img"]
    mods = args["mod_segments"]
    rope = args["rope_freqs"]
    if (kind != "video" or b != x.shape[0] or mods[-1][:2] != (a, b)
            or rope.shape[1] != b or b - a != layout.signature[1] *
            (layout.signature[2] // 2) * (layout.signature[3] // 2)):
        raise ValueError("H3 Mask Acceleration: incompatible packed layout")
    idx = torch.cat((torch.arange(a, device=x.device), video + a))
    row = mods[-1][2]
    if torch.is_tensor(row) and row.ndim:
        row = row.index_select(0, video)
    return x, idx, mods[:-1] + [(a, len(idx), row)], rope.index_select(1, idx)


class H3MaskAcceleration:
    CATEGORY = "MiniMax H3"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "enabled": ("BOOLEAN", {"default": True}),
            "background_keep": ("FLOAT", {"default": 0.25, "min": 0.0625, "max": 1.0, "step": 0.0625}),
            "margin_tokens": ("INT", {"default": 1, "min": 0, "max": 32}),
            "start_percent": ("INT", {"default": 10, "min": 0, "max": 99}),
            "end_percent": ("INT", {"default": 90, "min": 1, "max": 100}),
            "full_last_steps": ("INT", {"default": 1, "min": 0, "max": 100}),
            "invert_mask": ("BOOLEAN", {"default": False}),
        }, "optional": {
            "fade_tokens": ("INT", {"default": 5, "min": 0, "max": 32}),
            "fade_curve": (["cosine", "linear"],),
            "temporal_radius": ("INT", {"default": 1, "min": 0, "max": 8}),
            "per_frame_mask": ("BOOLEAN", {"default": True}),
            "compiler_mode": (["scoped", "compatibility"],),
            "mask": ("MASK", {"tooltip": "留空自动读取采样遮罩。接线时以手动遮罩为准。"}),
        }}

    def patch(self, model, mask=None, enabled=True, background_keep=.25, margin_tokens=1,
              start_percent=10, end_percent=90, full_last_steps=1, invert_mask=False,
              fade_tokens=5, fade_curve="cosine", temporal_radius=1, per_frame_mask=True,
              compiler_mode="scoped"):
        settings = (fade_tokens, fade_curve, temporal_radius, per_frame_mask)
        if not enabled or background_keep >= 1:
            return (model,)
        net = model.get_model_object("diffusion_model")
        if not any(c.__name__ == "MiniMaxH3Model" for c in type(net).__mro__) or tuple(net.patch_size) != (1, 2, 2):
            raise ValueError("需要 ComfyUI 原生 MiniMax H3 模型")
        n = len(net.blocks)
        first, end = round(n * start_percent / 100), round(n * end_percent / 100)
        if end <= first:
            raise ValueError("加速层范围为空，请增大 end_percent")
        if mask is not None:
            if mask.ndim not in (2, 3) or not mask.numel():
                raise ValueError("MASK 应为 [B,H,W] 或 [H,W]")
            m = mask.detach().reshape(-1, *mask.shape[-2:])
            frames = m.float().cpu()[:, None]
            if invert_mask:
                frames = 1 - frames
            if not torch.isfinite(frames).all() or frames.max() <= .01 or frames.min() > .01:
                logging.warning("H3 Mask Acceleration: empty, full or invalid mask, using full computation")
                return (model,)

        @lru_cache(maxsize=4)
        def indices(t, h, w):
            ids = selection(frames, t, h // 2, w // 2, margin_tokens, background_keep, *settings)
            total = t * (h // 2) * (w // 2)
            logging.info("H3 Mask Acceleration: target tokens %d/%d, blocks [%d,%d)",
                         total if ids is None else len(ids), total, first, end)
            return ids

        # Persistent gather buffers cross AIMDO block boundaries. Allocate
        # them outside the recorder, but let native blocks record normally.
        pause = getattr(prefetch, "pause_malloc_graph", None)
        legacy = compiler_mode == "compatibility" or not callable(pause)
        boundary = nullcontext if legacy else pause
        key = "_h3_mask_route"
        def route(args, extra):
            opts = args["transformer_options"]
            i = opts["block_index"]
            original = extra["original_block"]
            x = args["img"]
            if i == first:
                opts.pop(key, None)
                patches = opts["patches_replace"]["dit"]
                if any(patches.get(("double_block", j)) is not route for j in range(first, end)):
                    raise ValueError("H3 加速层被其他节点覆盖，请关闭冲突节点")
                if opts.get("seamless_tiling") or opts.get("torus"):
                    raise ValueError("H3 遮罩加速不兼容无缝平铺")
                schedule, sigma = opts.get("sample_sigmas"), opts.get("sigmas")
                if full_last_steps and schedule is not None and sigma is not None:
                    cutoff = schedule[max(0, len(schedule) - 1 - full_last_steps)]
                    if float(sigma.min()) <= float(cutoff) + 1e-6:
                        return original(args)
                with boundary():
                    dims = args["layout"].signature[1:4]
                    if mask is None:
                        ids = auto_selection(opts.get("_h3_auto_mask"), *dims, margin_tokens,
                                             background_keep, invert_mask, *settings)
                        if ids is None:
                            logging.info("H3 Mask Acceleration: no usable sampler mask, full computation")
                        else:
                            logging.info("H3 Mask Acceleration: auto mask, target tokens %d/%d",
                                         len(ids), dims[0] * dims[1] * dims[2] // 4)
                    else:
                        ids = indices(*dims)
                    if ids is not None:
                        full, idx, mods, rope = compact(args, ids.to(args["img"].device))
                        x = full.index_select(0, idx)
                        opts[key] = full, idx, mods, rope
            if key not in opts:
                return original(args)
            full, idx, mods, rope = opts[key]
            try:
                result = original(dict(args, img=x, mod_segments=mods, rope_freqs=rope))
                if i == end - 1:
                    logging.info("H3 Mask Acceleration: completed blocks [%d,%d), packed rows %d/%d",
                                 first, end, len(result["img"]), len(full))
                    with boundary():
                        result["img"] = full.index_copy_(0, idx, result["img"])
                return result
            finally:
                if i == end - 1:
                    opts.pop(key, None)

        existing = model.model_options["transformer_options"].get("patches_replace", {}).get("dit", {})
        if any(("double_block", i) in existing for i in range(first, end)):
            raise ValueError("其他节点已替换 H3 中间层，请先关闭 VSA 等冲突补丁")
        patched = model.clone()
        logging.info("H3 Mask Acceleration: compiler mode %s", "compatibility" if legacy else "scoped")
        if legacy:
            patched.add_wrapper_with_key(WrappersMP.APPLY_MODEL, "h3_mask_dynamic", dynamic_token_forward)
        if mask is None:
            patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "h3_mask_auto", capture_mask)
        for i in range(first, end):
            patched.set_model_patch_replace(route, "dit", "double_block", i)
        return (patched,)


NODE_CLASS_MAPPINGS = {"H3MaskAcceleration": H3MaskAcceleration}
NODE_DISPLAY_NAME_MAPPINGS = {"H3MaskAcceleration": "MiniMax H3 Mask Acceleration | 遮罩加速"}
