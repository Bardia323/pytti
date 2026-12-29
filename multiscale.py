"""Precondition the CLIP branch before PyTTI's palette decoder backward."""
import math
import torch
from torch.nn import functional as F


def _merge_scales(fine, broad, strength):
    """Adjust the broader update only when a neighborhood agrees on direction."""
    if not strength:
        return fine + broad

    def local_mean(x):
        return F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)

    # Dot the local mean vectors, then divide by the mean energy *before*
    # averaging. Opposing pixels cancel in the numerator only. This keeps a
    # noisy patch close to the fixed blend. One score serves all RGB channels.
    dot = (local_mean(fine) * local_mean(broad)).sum(1, keepdim=True)
    energy = local_mean((fine.square() + broad.square()).sum(1, keepdim=True))
    agreement = (2 * dot / energy.clamp_min(1e-30)).clamp(-1, 1)
    # The broadest signal passes through up to three merges. Limit the
    # boost at each one and never reverse a conflicting update.
    shift = 0.125 * agreement.clamp_min(0) + 0.75 * agreement.clamp_max(0)
    return fine + broad * (1 + strength * shift)


def _multiscale_gradient_raw(grad, adaptive: float = 0.0, decay: float = 0.75):
    """Combine the original RGB gradient with progressively larger neighborhoods.

    Equalize the scales in RGB together to keep chromatic relationships.
    Keep the original norm relative to PyTTI's other losses. This processes
    gradients only, never the generated pixels or the CLIP input. Adaptive
    weighting ranges from zero (original fixed weights) to one.
    """
    g = torch.nan_to_num(grad.float(), nan=0., posinf=0., neginf=0.)
    rms = g.square().mean().sqrt()
    levels = [g]
    for _ in range(3):
        if min(levels[-1].shape[-2:]) < 16:
            break
        levels.append(F.avg_pool2d(levels[-1], 4, 4, ceil_mode=True))
    if len(levels) == 1:
        return grad
    # Reconstruct coarse to fine. Cap the gain of nearly cancelled signals
    # at the RMS ratio for spatially independent noise.
    adaptive = max(0.0, min(1.0, float(adaptive)))
    decay = max(0.25, min(1.35, float(decay)))
    coarse = None
    for k in range(len(levels) - 1, 0, -1):
        field = levels[k]
        gain = (rms / field.square().mean().sqrt().clamp_min(1e-20)).clamp_max(4**k)
        contribution = field * (gain * (decay**k))
        coarse = contribution if coarse is None else _merge_scales(contribution, coarse, adaptive)
        coarse = F.interpolate(coarse, size=levels[k-1].shape[-2:], mode='bilinear', align_corners=False)
    mixed = _merge_scales(g, coarse, adaptive)
    mixed.mul_(rms / mixed.square().mean().sqrt().clamp_min(1e-20))
    return mixed.to(grad.dtype)


_MS_COMPILED = None


@torch.no_grad()
def multiscale_gradient(grad, adaptive=0.0):
    global _MS_COMPILED
    adaptive = max(0.0, min(1.0, float(adaptive)))
    if not grad.is_cuda:
        return _multiscale_gradient_raw(grad, adaptive)
    if _MS_COMPILED is None:
        try:
            _MS_COMPILED = torch.compile(_multiscale_gradient_raw, dynamic=False)
        except Exception:
            _MS_COMPILED = _multiscale_gradient_raw
    if _MS_COMPILED is not _multiscale_gradient_raw:
        try:
            return _MS_COMPILED(grad, adaptive)
        except Exception:
            _MS_COMPILED = _multiscale_gradient_raw
    return _multiscale_gradient_raw(grad, adaptive)


def fuzzy_num_bands(h, w):
    """Exact number of 4x-stride RGB bands used by multiscale_gradient_fuzzy for shape (h, w)."""
    n = 1
    ch, cw = int(h), int(w)
    for _ in range(3):
        if min(ch, cw) < 16:
            break
        ch = (ch + 3) // 4
        cw = (cw + 3) // 4
        n += 1
    return n


def fuzzy_band_schedule(idx, n, step, horizon, overlap=0.5):
    """Return (t0, enter) for band `idx` (0 = coarsest .. n-1 = finest).

    Uses a compact entrance window (capped at ~12 steps at 50% overlap, ~24 steps at 0%)
    and a 0.15 presence floor so coarse bands lead early without burning in 1/64 blocks or
    starving 1/1 fine detail during the high-LR opening steps.
    """
    ov = max(0.0, min(1.0, float(overlap)))
    if idx == 0 or ov >= 0.999 or n <= 1:
        return 0.0, 1.0
    stagger = 1.0 - ov
    H = max(16.0, float(horizon or 120))
    span = max(3.0, min(28.0, 0.20 * H) * stagger)
    fade = max(2.0, span * (0.30 + 0.25 * ov))
    t0 = span * (idx / float(n))
    prog = max(0.0, min(1.0, (float(step) - t0) / fade))
    floor = 0.15 + 0.35 * ov
    enter = floor + (1.0 - floor) * 0.5 * (1.0 - math.cos(math.pi * prog))
    return t0, enter


@torch.no_grad()
def multiscale_gradient_fuzzy(grad, adaptive=0.0, step=0, horizon=120, band_lrs=None, overlap=0.5):
    """Layered-music fuzzy multiscale gradient using multiscale's exact 4x-stride pyramid.

    Uses the exact same crisp 4x-stride RGB pyramid as `multiscale_gradient` (1/1, 1/4, 1/16,
    1/64 with 0.75**k weights, 4**k gain cap, and `_merge_scales` — no blurry 1/2 level),
    adding staggered coarse-to-fine entrances (`overlap`) and per-band LR annealing (`band_lrs`)
    for fast early convergence with full multiscale fine detail.
    """
    g = torch.nan_to_num(grad.float(), nan=0., posinf=0., neginf=0.)
    rms = g.square().mean().sqrt()
    levels = [g]
    for _ in range(3):
        if min(levels[-1].shape[-2:]) < 16:
            break
        levels.append(F.avg_pool2d(levels[-1], 4, 4, ceil_mode=True))
    n = len(levels)
    if n == 1:
        return grad
    adaptive = max(0.0, min(1.0, float(adaptive)))
    st = max(0, int(step))
    acc = None
    for k in range(n - 1, -1, -1):
        idx = (n - 1) - k  # 0 = coarsest, n-1 = finest (1/1)
        _, enter = fuzzy_band_schedule(idx, n, st, horizon, overlap=overlap)
        if acc is not None:
            acc = F.interpolate(acc, size=levels[k].shape[-2:], mode='bilinear', align_corners=False)
        if enter <= 1e-6:
            continue
        bm = float(band_lrs[idx]) if (band_lrs is not None and idx < len(band_lrs)) else 1.0
        field = levels[k]
        if k == 0:
            contrib = field * (enter * bm)
        else:
            gain = (rms / field.square().mean().sqrt().clamp_min(1e-20)).clamp_max(float(4 ** k))
            contrib = field * (gain * (0.75 ** k) * enter * bm)
        acc = contrib if acc is None else _merge_scales(contrib, acc, adaptive)
    if acc is None:
        return grad
    acc.mul_(rms / acc.square().mean().sqrt().clamp_min(1e-20))
    return acc.to(grad.dtype)


class SNRMultiscaleState:
    """Tracks per-band directional SNR (spatial + temporal coherence) for SNR-gated Sobolev multiscale."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.step = 0
        self.shape = None
        self.m = []      # per-band fast gradient direction EMAs
        self.v = []      # per-band mean-squared energy EMAs
        self.open = []   # per-band monotonic openness gates in [floor, 1.0]
        self.snr = []    # last measured per-band coherence in [0, 1]


@torch.no_grad()
def multiscale_gradient_snr(grad, state, adaptive=0.0, step=0, horizon=120, band_lrs=None, scale_balance=0.0, scale_sweep=0.0):
    """Continuous Spectral-Sweep Sobolev Multiscale (`snr`).

    Eliminates discrete frequency bands completely:
      1. Computes exact `multiscale_gradient(grad, adaptive, decay)` with Sobolev slope
         `decay = 0.75 + 0.35 * eff_sb`, where `eff_sb = clamp(scale_balance + scale_sweep * cos(pi * st / H), -1, 1)`:
         lets you stay fixed at any scale balance (`-1` fine .. `+1` broad) OR sweep smoothly from
         monumental broad forms early -> balanced mid-scales -> intricate fine detail late in one image.
      2. Over the opening ~12% of `horizon`, sweeps a C-infinity continuous Butterworth low-pass
         filter smoothly in log-frequency space with spatially asymmetric focus-guided opening.
      3. Once `u >= 1.0`, runs 100% unmodified Sobolev `multiscale` with zero FFT overhead.
    """
    st = max(0, int(step))
    H = max(8.0, float(horizon or 120))
    sb = max(-1.0, min(1.0, float(scale_balance or 0.0)))
    sw = max(0.0, min(1.0, float(scale_sweep or 0.0)))
    if sw > 1e-4:
        p_h = max(0.0, min(1.0, float(st) / H))
        eff_sb = max(-1.0, min(1.0, sb + sw * math.cos(math.pi * p_h)))
    else:
        eff_sb = sb
    decay = 0.75 + 0.35 * eff_sb
    ms = _multiscale_gradient_raw(grad, max(0.0, min(1.0, float(adaptive))), decay=decay)
    # Compact ~12% sweep (~5 steps on 40-step run, ~18 on 200-step run): gives low frequencies
    # extra attention without eating high-LR budget needed for crisp fine detail.
    warm_span = max(3.5, min(18.0, 0.12 * H))
    u = float(st) / warm_span
    if u >= 1.0:
        return ms

    g = ms.float()
    rms = g.square().mean().sqrt()
    h, w = g.shape[-2], g.shape[-1]
    cache_key = (h, w, g.device)
    if getattr(state, "_r_key", None) != cache_key:
        fy = torch.fft.fftfreq(h, device=g.device, dtype=torch.float32)[:, None]
        fx = torch.fft.rfftfreq(w, device=g.device, dtype=torch.float32)[None, :]
        state._r_grid = torch.sqrt(fx * fx + fy * fy)
        state._r_key = cache_key
    r = state._r_grid

    # Scale-weighted convex log-frequency sweep (p = 1.50): lingers on broad global areas early,
    # then opens briskly into mid & fine frequencies.
    u_c = max(0.0, min(1.0, u))
    fc = 0.014 * ((0.50 / 0.014) ** (u_c ** 1.50))
    filt = 1.0 / (1.0 + (r / fc).pow(4))
    spec = torch.fft.rfft2(g, norm="ortho")
    g_lo = torch.fft.irfft2(spec * filt, s=(h, w), norm="ortho")
    g_lo.mul_(rms / g_lo.square().mean().sqrt().clamp_min(1e-20))

    # Spatially asymmetric focus-guided opening: high-salience focal areas unlock crisp multiscale
    # detail slightly ahead of broad background regions (breaks uniform/symmetric scale feel).
    energy = g.square().sum(dim=1, keepdim=True).sqrt()
    k_sm = max(7, min(21, (min(h, w) // 24) | 1))
    pad = k_sm // 2
    sal = F.avg_pool2d(F.pad(energy, (pad, pad, pad, pad), mode="replicate"), k_sm, stride=1)
    sal_ref = sal.mean().clamp_min(1e-20) * 1.6
    sal_norm = (sal / sal_ref).clamp(0.0, 1.0)

    t_end = 0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, (u_c - 0.75) / 0.25)))) if u_c > 0.75 else 0.0
    local_mix = (t_end + (1.0 - t_end) * (0.45 * u_c * sal_norm)).clamp(0.0, 1.0)
    out = torch.lerp(g_lo, g, local_mix)
    out.mul_(rms / out.square().mean().sqrt().clamp_min(1e-20))
    return out.to(grad.dtype)


def nesterov_update(p, g, m, v, lr, bc1, bc2_sqrt, beta1, beta2, eps, bounded, value_plane=False):
    """Nesterov first-moment prediction, corrected for the extra lookahead."""
    m.lerp_(g, 1 - beta1)
    v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
    predicted = torch.lerp(m, g, 1 - beta1)
    step = (predicted / bc1) / (v.sqrt() / bc2_sqrt + eps)
    if value_plane:
        # Project onto the interval between opposite neighbours on each
        # axis. A monotone ramp or straight edge already lies inside both.
        # Fold the residual into the bounded update, before quantization.
        padded = F.pad(p[None, None], (1, 1, 1, 1), 'replicate')[0, 0]
        left, right = padded[1:-1, :-2], padded[1:-1, 2:]
        up, down = padded[:-2, 1:-1], padded[2:, 1:-1]
        horizontal = p.clamp(torch.minimum(left, right), torch.maximum(left, right))
        vertical = p.clamp(torch.minimum(up, down), torch.maximum(up, down))
        step = step + 2.5 * (2 * p - horizontal - vertical)
    p.sub_(lr * (step.clamp(-1, 1) if bounded else step))
