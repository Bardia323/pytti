"""Mathematical auto-optimizer for cutout counts (N*) and steps per frame (T*).

Computes the optimal cutout count and step count dynamically from:
  1. Canvas dimensions (width, height), aspect ratio, cut_pow, and sampling mode
     (R3 3D stratification for Balanced / Radial / Soft Radial vs i.i.d. Random).
  2. Per-model compute tier (fast ViT-B/32 vs medium ViT-B/16 vs heavy ViT-L/H).
  3. Live per-frame pixel turnover fraction f in [0, 1] measured directly from
     the 2D/3D/Fractal warp grid (disocclusion + Jacobian stretch + displacement)
     or visibility mask, so every feature accumulates ~T_scene* steps over its
     on-screen lifetime without under-cooking fast motion or micro-overfitting
     slow/static scenes.
"""
import math

LIGHT_MODELS = {
    "ViTB32", "RN50", "SigLIP2_ViT_B32", "MobileCLIP2_S0",
    "MobileCLIP2_S2", "ViTB32_FARE4", "ViTB32_TeCoA4",
}
HEAVY_MODELS = {
    "ViTL14", "ConvNeXtLarge", "DFN_ViT_H", "ViTL14_FARE2", "DeltaCLIP_L14",
}


def expected_crop_area_fraction(width, height, cut_pow=1.25, resolution=256, native_detail=False):
    """Exact mean fraction of the canvas covered by one free Balanced crop."""
    w = max(1.0, float(width))
    h = max(1.0, float(height))
    short, long = min(w, h), max(w, h)
    low = (min(0.45, resolution / short) if native_detail
           else min(0.45, max(0.30, resolution / short)))
    low = max(0.10, low)
    hi = 0.96
    p = max(0.25, float(cut_pow))
    exp_s2 = (hi ** (2.0 * p + 1.0) - low ** (2.0 * p + 1.0)) / ((2.0 * p + 1.0) * (hi - low))
    return exp_s2 * (short / long)


def compute_optimal_cutouts(
    width,
    height,
    sampling="Balanced",
    cut_pow=1.25,
    model_key=None,
    motion_turnover=0.0,
    native_detail=False,
):
    """Return mathematically optimal cutout count N* for the given geometry & model.

    For Balanced (R3 quasi-Monte Carlo), N* targets the 3D (x, y, scale) stratification
    knee (anchors + 4^3 = 66 for light models at 1080x1920, anchors + 3.25^3 ~ 36 for
    medium models, anchors + 2.6^3 ~ 20 for heavy models), adjusted for crop area
    coverage (cut_pow & aspect ratio), sampling variance (Random needs ~1.35x more),
    and high-speed motion variance.
    """
    w = max(64, int(width))
    h = max(64, int(height))
    short, long = min(w, h), max(w, h)
    n_anchors = (long + short - 1) // short

    if model_key in HEAVY_MODELS:
        free_base = 10 if model_key == "DFN_ViT_H" else 18
        lo_cap, hi_cap = (8, 16) if model_key == "DFN_ViT_H" else (12, 36)
    elif model_key is None or model_key in LIGHT_MODELS:
        free_base = 64  # 4^3 clean 3D R3 stratification
        lo_cap, hi_cap = 24, 128
    else:
        # Medium tier (ViT-B/16, SigLIP2_ViT_B, RN50x4, ConvNeXt-B, PE_Core_B, etc.)
        free_base = 34
        lo_cap, hi_cap = 16, 64

    # Coverage compensation relative to reference 16:9 at cut_pow=1.25 (~0.207 canvas/crop)
    ref_cov = 0.207
    cov = max(0.05, expected_crop_area_fraction(w, h, cut_pow=cut_pow, native_detail=native_detail))
    cov_scale = max(0.85, min(1.30, (ref_cov / cov) ** 0.5))

    # Structured R3 modes converge much faster than i.i.d. Random
    samp_scale = 1.35 if (sampling == "Random") else 1.0

    # Keep cutout count independent of live motion jitter and snap to fixed buckets
    # so torch.compile(dynamic=False) NEVER triggers mid-run recompilations!
    n_free = free_base * cov_scale * samp_scale
    total = int(round(n_anchors + n_free))
    total = max(lo_cap, min(hi_cap, total))

    buckets = (12, 16, 24, 32, 48, 64, 80, 96, 128)
    best = min(buckets, key=lambda b: abs(b - total))
    best = max(lo_cap, min(hi_cap, best))
    if sampling == "Kaleidoscope 4-Way":
        best = max(lo_cap, (best // 4) * 4)
    return min(hi_cap, best)


def measure_warp_turnover(grid=None, vis=None, stabilize=1.0):
    """Measure exact per-frame pixel turnover fraction f in [0, 1] from a warp grid / visibility mask.

    - ``grid``: ``(1, H, W, 2)`` normalized [-1, 1] sampling grid from 2D/3D/Fractal warp.
    - ``vis``: optional visibility mask in [0, 1] (1 = kept surface, 0 = newly exposed).
    - ``stabilize``: carry-over fraction in [0, 1] for Fractal/Video source blending.
    """
    f_grid = 0.0
    if grid is not None:
        import torch
        import torch.nn.functional as F
        with torch.no_grad():
            g = grid[:1].detach().float()
            if g.dim() == 4 and g.shape[-1] == 2:
                # Downsample to 32x32 for <0.05 ms overhead
                gs = F.interpolate(g.permute(0, 3, 1, 2), size=(32, 32), mode="bilinear", align_corners=True)[0]
                dev = gs.device
                lin = torch.linspace(-1.0, 1.0, 32, device=dev)
                yy, xx = torch.meshgrid(lin, lin, indexing="ij")
                # 1) Out-of-bounds disocclusion fraction (strictly outside [-1, 1])
                oob = ((gs[0].abs() > 1.001) | (gs[1].abs() > 1.001)).float().mean()
                # 2) Normalized screen-space displacement (half of [-1, 1] range = screen fraction)
                disp = (0.5 * torch.hypot(gs[0] - xx, gs[1] - yy)).mean()
                # 3) Local Jacobian area expansion (zoom-in stretches pixels -> needs fresh detail)
                step = 2.0 / 31.0
                dx = (gs[:, :, 1:] - gs[:, :, :-1]) / step
                dy = (gs[:, 1:, :] - gs[:, :-1, :]) / step
                dx = F.pad(dx, (0, 1, 0, 0), mode="replicate")
                dy = F.pad(dy, (0, 0, 0, 1), mode="replicate")
                jac = (dx[0] * dy[1] - dx[1] * dy[0]).abs().clamp_min(0.05)
                stretch = (jac.rsqrt() - 1.0).clamp(0.0, 2.0).mean()
                f_grid = float((oob + 0.75 * stretch + 0.85 * disp).clamp(0.0, 1.0))

    f_vis = 0.0
    if vis is not None:
        import torch
        with torch.no_grad():
            v = vis.detach().float().clamp(0.0, 1.0).mean()
            stab = max(0.0, min(1.0, float(stabilize)))
            f_vis = float(max(0.0, min(1.0, 1.0 - stab * float(v))))

    return max(0.0, min(1.0, max(f_grid, f_vis)))


def compute_spatial_lr_map(grid=None, vis=None, strength=0.0, size=64):
    """Build a smooth [1, 1, size, size] per-pixel LR weight map from a 2D/3D/Fractal warp.

    Boosts newly disoccluded edges (OOB), parallax/zoom expansion (Jacobian stretch), and
    high-displacement regions while cooling already-converged static areas so fine detail
    stays sharp. Normalized to spatial mean 1.0. Returns None when strength <= 0.
    """
    s = max(0.0, min(1.0, float(strength or 0.0)))
    if s <= 1e-4 or (grid is None and vis is None):
        return None
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        fresh = None
        if grid is not None:
            g = grid[:1].detach().float()
            if g.dim() == 4 and g.shape[-1] == 2:
                gs = F.interpolate(g.permute(0, 3, 1, 2), size=(size, size), mode="bilinear", align_corners=True)[0]
                dev = gs.device
                lin = torch.linspace(-1.0, 1.0, size, device=dev)
                yy, xx = torch.meshgrid(lin, lin, indexing="ij")
                oob = ((gs[0].abs() > 0.995) | (gs[1].abs() > 0.995)).float()
                flow = (0.5 * torch.hypot(gs[0] - xx, gs[1] - yy) / 0.08).clamp(0.0, 1.0)
                step = 2.0 / float(max(1, size - 1))
                dx = F.pad((gs[:, :, 1:] - gs[:, :, :-1]) / step, (0, 1, 0, 0), mode="replicate")
                dy = F.pad((gs[:, 1:, :] - gs[:, :-1, :]) / step, (0, 0, 0, 1), mode="replicate")
                det = (dx[0] * dy[1] - dx[1] * dy[0]).abs().clamp(0.15, 4.0)
                stretch = ((1.0 / det) - 1.0).clamp(0.0, 1.0)
                fresh = torch.maximum(oob, torch.maximum(0.75 * stretch, 0.65 * flow)).unsqueeze(0).unsqueeze(0)
        if vis is not None:
            v = (1.0 - vis.detach().float().clamp(0.0, 1.0))
            if v.dim() == 2:
                v = v.unsqueeze(0).unsqueeze(0)
            elif v.dim() == 3:
                v = v.unsqueeze(0)
            v = F.interpolate(v[:, :1], size=(size, size), mode="bilinear", align_corners=False)
            fresh = v if fresh is None else torch.maximum(fresh, v)
        if fresh is None:
            return None
        fresh = F.avg_pool2d(F.pad(fresh, (2, 2, 2, 2), mode="replicate"), 5, stride=1)
        lo = 1.0 - 0.50 * s
        hi = 1.0 + 1.10 * s
        wmap = lo + (hi - lo) * fresh.clamp(0.0, 1.0)
        wmap = wmap / wmap.mean().clamp_min(1e-4)
        return wmap.clamp(0.35, 2.5)


def estimate_initial_turnover(animation_mode, params=None, view=None):
    """Analytic initial turnover estimate f0 before the first warp grid is available."""
    mode = str(animation_mode or "off")
    if mode == "off":
        return 0.0
    if mode == "Fractal":
        stab = float((view or {}).get("fractal_stabilize", 70.0)) / 100.0
        # Base turnover from blending + modest motion estimate
        return max(0.04, min(0.50, (1.0 - stab) * 0.65 + 0.05))
    if mode == "Video Source":
        return 0.25

    def _num(val):
        try:
            return float(val)
        except Exception:
            return 0.0

    p = params or {}
    if mode == "3D":
        tz = abs(_num(p.get("translate_z_3d", 0)))
        tx = abs(_num(p.get("translate_x", 0)))
        ty = abs(_num(p.get("translate_y", 0)))
        pan = abs(float((view or {}).get("cam_pan", 0.0) or 0.0))
        tilt = abs(float((view or {}).get("cam_tilt", 0.0) or 0.0))
        roll = abs(float((view or {}).get("cam_roll", 0.0) or 0.0))
        # Typical 3D depth ~1000-1500 units: tz=90 -> ~7% turnover; 1 deg pan -> ~1.5%
        f = tz / 1250.0 + (tx + ty) / 1400.0 + (pan + tilt) / 70.0 + roll / 120.0
        return max(0.0, min(1.0, f))

    if mode == "2D":
        w = max(64.0, _num(p.get("width", 1080)))
        h = max(64.0, _num(p.get("height", 1920)))
        tx = abs(_num(p.get("translate_x", 0))) / w
        ty = abs(_num(p.get("translate_y", 0))) / h
        zx = abs(_num(p.get("zoom_x_2d", 0))) / w
        zy = abs(_num(p.get("zoom_y_2d", 0))) / h
        rot = abs(_num(p.get("rotate_2d", 0))) / 90.0
        return max(0.0, min(1.0, tx + ty + 0.8 * (zx + zy) + 0.5 * rot))

    return 0.08


def compute_optimal_steps(
    animation_mode,
    turnover,
    target_scene_steps=250,
    static_steps_done=0,
    static_chunk=25,
    min_anim_steps=3,
):
    """Compute optimal steps for the next frame and whether a static scene has converged.

    Returns ``(steps, is_static, converged)``:
      - Static scene (``animation_mode == "off"`` or ``turnover < 0.002``):
        runs chunks of ``static_chunk`` steps until ``static_steps_done`` reaches
        ``target_scene_steps`` (default 250), then returns ``(0, True, True)`` to
        prevent micro-overfitting.
      - Animated scene (``turnover >= 0.002``):
        ``T* = round(target_scene_steps * turnover)``, clamped to ``[min_anim_steps, target_scene_steps]``
        so each feature accumulates ``~target_scene_steps`` over its on-screen lifetime.
    """
    T_scene = max(20, int(target_scene_steps))
    f = max(0.0, min(1.0, float(turnover)))
    is_static = (str(animation_mode or "off") == "off") or (f < 0.002)

    if is_static:
        rem = T_scene - max(0, int(static_steps_done))
        if rem <= 0:
            return 0, True, True
        return min(max(1, int(static_chunk)), rem), True, False

    raw = int(round(T_scene * f))
    steps = max(int(min_anim_steps), min(T_scene, raw))
    return steps, False, False
