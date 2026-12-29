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


def _multiscale_gradient_raw(grad, adaptive: float = 0.0):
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
    coarse = None
    for k in range(len(levels) - 1, 0, -1):
        field = levels[k]
        gain = (rms / field.square().mean().sqrt().clamp_min(1e-20)).clamp_max(4**k)
        contribution = field * (gain * (0.75**k))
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
def multiscale_gradient_snr(grad, state, adaptive=0.0):
    """SNR-gated Sobolev-Nesterov multiscale gradient (self-tuning spectral continuation).

    Uses multiscale's exact 4x-stride pyramid (1/1, 1/4, 1/16, 1/64, 0.75**k, 4**k, _merge_scales),
    measuring each band's spatial + temporal directional coherence (SNR). Finer bands start quiet
    when their gradients are incoherent noise (step 0 on random noise) and automatically open to
    100% full multiscale strength as soon as coherent structure emerges (fast on init images, ~6-12
    steps on noise, instant on structured 3D motion frames).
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

    shp = tuple(g.shape)
    if state.shape != shp or len(state.m) != n:
        state.reset()
        state.shape = shp
        state.m = [torch.zeros_like(lvl) for lvl in levels]
        state.v = [0.0] * n
        state.open = [1.0 if k == n - 1 else 0.25 for k in range(n)]
        state.snr = [1.0 if k == n - 1 else 0.0 for k in range(n)]

    state.step += 1
    beta = 0.65
    bc = 1.0 - (beta ** state.step)
    alpha_t = min(1.0, float(state.step - 1) / 3.0)

    # Measure per-band coherence (coarse -> fine) and monotonically open bands as SNR rises
    for k in range(n - 1, -1, -1):
        field = levels[k]
        f_rms = field.square().mean().sqrt().clamp_min(1e-20)
        u = field / f_rms
        # Spatial coherence (high on structured edges/init images, ~0.11 on pure white noise)
        loc = F.avg_pool2d(F.pad(u, (1, 1, 1, 1), mode='replicate'), 3, stride=1)
        sp_coh = float(loc.square().mean().item())
        # Temporal directional coherence ||E[u]||^2 / E[||u||^2]
        state.m[k].mul_(beta).add_(u, alpha=1.0 - beta)
        state.v[k] = beta * state.v[k] + (1.0 - beta) * float(u.square().mean().item())
        tmp_coh = float((state.m[k] / bc).square().mean().item()) / max(1e-12, state.v[k] / bc)
        coh = max(0.0, min(1.0, (1.0 - alpha_t) * sp_coh + alpha_t * tmp_coh))
        state.snr[k] = coh
        if k == n - 1:
            state.open[k] = 1.0
        else:
            # Smoothly open once coherence rises above the noise floor; also allow gentle progress floor
            raw = max(0.0, min(1.0, (coh - 0.16) / 0.26))
            s_open = 0.25 + 0.75 * (raw * raw * (3.0 - 2.0 * raw))
            # Soft cascade from parent band + gentle minimum progression so it can never stall
            parent = state.open[k + 1]
            min_prog = min(1.0, 0.25 + 0.75 * max(0.0, (state.step - (n - 1 - k) * 3) / 10.0))
            target_open = max(min(parent, s_open), min_prog * 0.85)
            state.open[k] = max(state.open[k], min(1.0, target_open))

    adaptive = max(0.0, min(1.0, float(adaptive)))
    acc = None
    for k in range(n - 1, -1, -1):
        if acc is not None:
            acc = F.interpolate(acc, size=levels[k].shape[-2:], mode='bilinear', align_corners=False)
        field = levels[k]
        gate = state.open[k]
        if k == 0:
            contrib = field * gate
        else:
            gain = (rms / field.square().mean().sqrt().clamp_min(1e-20)).clamp_max(float(4 ** k))
            contrib = field * (gain * (0.75 ** k) * gate)
        acc = contrib if acc is None else _merge_scales(contrib, acc, adaptive)
    if acc is None:
        return grad
    acc.mul_(rms / acc.square().mean().sqrt().clamp_min(1e-20))
    return acc.to(grad.dtype)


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
