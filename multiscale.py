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
    """Exact number of RGB octave bands used by multiscale_gradient_fuzzy for shape (h, w)."""
    n = 1
    ch, cw = int(h), int(w)
    for _ in range(4):
        if min(ch, cw) < 16:
            break
        ch = (ch + 1) // 2
        cw = (cw + 1) // 2
        n += 1
    return n


def fuzzy_band_schedule(idx, n, step, horizon, overlap=0.5):
    """Return (t0, enter) for octave `idx` (0 = coarsest .. n-1 = finest).

    overlap in [0, 1]:
      - 1.0 (100%): all octaves run together from step 0 (t0 = 0, enter = 1.0).
      - 0.5 (50%, default): layered-music staggered overlap (span = 0.35 * H).
      - 0.0 (0%): sequential coarse -> fine entrances with minimal temporal overlap.
    """
    ov = max(0.0, min(1.0, float(overlap)))
    if idx == 0 or ov >= 0.999 or n <= 1:
        return 0.0, 1.0
    stagger = 1.0 - ov
    H = max(16.0, float(horizon or 120))
    span = max(4.0, (0.70 * stagger) * H)
    frac = 0.45 + 0.40 * stagger
    fade = max(2.0, span * (0.20 + 0.30 * ov))
    t0 = span * (idx / float(n)) * frac
    prog = max(0.0, min(1.0, (float(step) - t0) / fade))
    enter = 0.5 * (1.0 - math.cos(math.pi * prog))
    return t0, enter


@torch.no_grad()
def multiscale_gradient_fuzzy(grad, adaptive=0.0, step=0, horizon=120, band_lrs=None, overlap=0.5):
    """Layered-music RGB multiscale gradient with auto-scaled entrance horizon.

    Coarsest octave enters at step 0, each finer octave fades in smoothly over overlapping
    windows auto-scaled to `horizon` and controlled by `overlap` in [0, 1] (0 = sequential
    coarse->fine, 0.5 = layered-music overlap, 1.0 = all octaves simultaneously from step 0).
    When `band_lrs` is provided (length n, coarse -> fine), each frequency band is weighted
    by its own LR schedule multiplier from [floor_mult, peak_mult].
    """
    g = torch.nan_to_num(grad.float(), nan=0., posinf=0., neginf=0.)
    rms = g.square().mean().sqrt()
    levels = [g]
    for _ in range(4):
        if min(levels[-1].shape[-2:]) < 16:
            break
        levels.append(F.avg_pool2d(levels[-1], 2, 2, ceil_mode=True))
    n = len(levels)
    if n == 1:
        return grad
    adaptive = max(0.0, min(1.0, float(adaptive)))
    st = max(0, int(step))
    acc = None
    for k in range(n - 1, -1, -1):
        idx = (n - 1) - k  # 0 = coarsest, n-1 = finest
        _, enter = fuzzy_band_schedule(idx, n, st, horizon, overlap=overlap)
        if acc is not None:
            acc = F.interpolate(acc, size=levels[k].shape[-2:], mode='bilinear', align_corners=False)
        if enter <= 1e-6:
            continue
        bm = float(band_lrs[idx]) if (band_lrs is not None and idx < len(band_lrs)) else 1.0
        # Balance 2x-stride octaves so coarse bands never drown out 1/1 fine detail (0.58**k),
        # and gently ease coarse octaves into the pocket during late refinement so 1/1 & 1/2 stay razor-sharp.
        base_w = 0.58 ** k
        if k > 0:
            H = max(16.0, float(horizon or 120))
            late = max(0.0, min(1.0, (float(st) / H - 0.35) / 0.65))
            pocket = 1.0 - (0.35 * (k / float(max(1, n - 1)))) * late
            base_w *= pocket
        field = levels[k]
        gain = (rms / field.square().mean().sqrt().clamp_min(1e-20)).clamp_max(float(2 ** k))
        contrib = field * (gain * base_w * enter * bm)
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
