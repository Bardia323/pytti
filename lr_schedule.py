"""Adaptive per-frame learning-rate schedules for PyTTI.

Supports two complementary principles:
  1. Within-frame annealing (Cosine decay, Warmup + Cosine):
     starts each frame with larger steps to move big structure quickly, then
     smoothly reduces the step size below the stochastic cutout noise floor so
     the image refines cleanly up to the exact final step T.
  2. Live loss-plateau adaptation (Plateau adaptive):
     monitors the frame's loss EMA and automatically steps the LR down whenever
     progress stalls, resetting cleanly on each new frame.
"""
import math

LR_SCHEDULES = (
    "Off",
    "Cosine decay",
    "Warmup + Cosine",
    "Plateau adaptive",
)

ANNEAL_SCHEDULES = {"Cosine decay", "Warmup + Cosine", "Plateau adaptive"}


class PlateauTracker:
    """Per-frame loss-EMA plateau detector that reduces LR when convergence stalls."""

    def __init__(self):
        self.reset(1.0)

    def reset(self, start_mult=1.0):
        self.mult = float(start_mult)
        self.ema = None
        self.best = None
        self.stale = 0
        self.last_step = -1

    def update(self, step_idx, total_steps, loss_val, start_mult=1.8, floor_mult=0.2,
               decay=0.72, patience=3, min_delta=2e-3):
        if step_idx <= 0 or step_idx <= self.last_step:
            self.reset(start_mult)
        self.last_step = int(step_idx)
        if loss_val is None or not math.isfinite(loss_val):
            return max(float(floor_mult), self.mult)
        if self.ema is None:
            self.ema = float(loss_val)
            self.best = self.ema
            return max(float(floor_mult), self.mult)
        self.ema = 0.5 * self.ema + 0.5 * float(loss_val)
        if self.ema < self.best - float(min_delta):
            self.best = self.ema
            self.stale = 0
        else:
            self.stale += 1
            eff_patience = max(2, int(round(patience * max(1.0, total_steps / 25.0))))
            if self.stale >= eff_patience:
                self.mult = max(float(floor_mult), self.mult * float(decay))
                self.best = self.ema
                self.stale = 0
        return max(float(floor_mult), self.mult)


def anneal_multiplier(step_idx, total_steps, mode="Cosine decay", peak_mult=1.8, floor_mult=0.2):
    """Within-frame LR multiplier at step ``step_idx`` of ``total_steps``."""
    hi = max(0.05, float(peak_mult))
    lo = max(0.01, min(hi, float(floor_mult)))
    T = max(1.0, float(total_steps))
    if T <= 1.0:
        return 0.5 * (hi + lo)
    u = max(0.0, min(1.0, float(step_idx) / (T - 1.0)))

    if mode == "Cosine decay":
        # Smooth cosine from hi (step 0) -> lo (step T-1); mean = (hi + lo) / 2
        return lo + 0.5 * (hi - lo) * (1.0 + math.cos(math.pi * u))

    if mode == "Warmup + Cosine":
        # 10% warmup from 0.6*hi -> hi (aligns Adam momentum after warp), then cosine -> lo
        warm = 0.10
        if u < warm:
            w = u / warm
            return hi * (0.6 + 0.4 * w)
        u2 = (u - warm) / (1.0 - warm)
        return lo + 0.5 * (hi - lo) * (1.0 + math.cos(math.pi * u2))

    return 1.0


def compute_lr_multiplier(
    mode,
    step_idx,
    total_steps,
    peak_mult=1.8,
    floor_mult=0.2,
    plateau_tracker=None,
    loss_val=None,
):
    """Return the exact multiplicative factor to apply to the base learning rate."""
    if not mode or mode == "Off":
        return 1.0
    if mode == "Plateau adaptive":
        if plateau_tracker is None:
            return anneal_multiplier(step_idx, total_steps, mode="Cosine decay",
                                     peak_mult=peak_mult, floor_mult=floor_mult)
        return plateau_tracker.update(step_idx, total_steps, loss_val,
                                      start_mult=peak_mult, floor_mult=floor_mult)
    return anneal_multiplier(step_idx, total_steps, mode=mode,
                             peak_mult=peak_mult, floor_mult=floor_mult)


def compute_fuzzy_band_lrs(
    mode,
    step,
    horizon,
    n_bands,
    peak_mult=1.8,
    floor_mult=0.2,
    frame_step_idx=None,
    frame_step_total=None,
    is_static=False,
    band_plateaus=None,
    loss_val=None,
):
    """Compute per-band LR multipliers (coarse -> fine) and active-band effective LR multiplier.

    Preserves fuzzy's exact layered-music entrance schedule while letting the adaptive LR
    schedule (`peak_mult` -> `floor_mult`) govern each frequency band's own LR envelope from
    the moment that band enters. Returns ``(band_lrs, eff_mult)``.
    """
    n = max(1, int(n_bands))
    if not mode or mode == "Off":
        return [1.0] * n, 1.0

    hi = max(0.05, float(peak_mult))
    lo = max(0.01, min(hi, float(floor_mult)))
    if n == 1:
        pt = band_plateaus[0] if band_plateaus else None
        st_idx = int(step) if (is_static or frame_step_idx is None) else int(frame_step_idx)
        st_tot = int(horizon or 120) if (is_static or not frame_step_total) else int(frame_step_total)
        m = compute_lr_multiplier(mode, st_idx, st_tot, peak_mult=hi, floor_mult=lo,
                                  plateau_tracker=pt, loss_val=loss_val)
        return [m], m

    st = max(0, int(step))
    H = max(16.0, float(horizon or 120))
    span = max(8.0, 0.35 * H)
    fade = max(2.0, 0.35 * span)

    use_frame = (
        not is_static
        and st >= H
        and frame_step_idx is not None
        and frame_step_total is not None
        and int(frame_step_total) > 1
    )

    band_lrs = []
    w_sum = 0.0
    wm_sum = 0.0

    for idx in range(n):
        k = (n - 1) - idx  # matches multiscale_gradient_fuzzy octave exponent
        if use_frame:
            ftotal = float(max(1, int(frame_step_total)))
            fidx = float(max(0, int(frame_step_idx)))
            t0 = 0.0 if (idx == 0 or ftotal < 5.0) else 0.25 * ftotal * (idx / float(n))
            enter = 1.0
            local_step = max(0.0, fidx - t0)
            local_total = max(1.0, ftotal - t0)
            not_yet = fidx < t0
            reset_now = fidx <= 0.0
        else:
            t0 = 0.0 if idx == 0 else span * (idx / float(n)) * 0.65
            if idx == 0:
                enter = 1.0
            else:
                prog = max(0.0, min(1.0, (float(st) - t0) / fade))
                enter = 0.5 * (1.0 - math.cos(math.pi * prog))
            local_step = max(0.0, float(st) - t0)
            local_total = max(1.0, H - t0)
            not_yet = float(st) < t0
            reset_now = st <= 0

        if mode == "Plateau adaptive":
            pt = band_plateaus[idx] if (band_plateaus is not None and idx < len(band_plateaus)) else None
            if pt is None:
                m = anneal_multiplier(local_step, local_total, mode="Cosine decay",
                                      peak_mult=hi, floor_mult=lo)
            elif not_yet:
                if reset_now:
                    pt.reset(hi)
                m = hi
            else:
                m = pt.update(int(local_step), max(1, int(round(local_total))), loss_val,
                              start_mult=hi, floor_mult=lo)
        else:
            m = anneal_multiplier(local_step, local_total, mode=mode,
                                  peak_mult=hi, floor_mult=lo)

        m = max(lo, min(hi, float(m)))
        band_lrs.append(m)
        w = enter * (0.82 ** k)
        if w > 1e-6:
            w_sum += w
            wm_sum += w * m

    eff_mult = (wm_sum / w_sum) if w_sum > 1e-12 else band_lrs[0]
    eff_mult = max(lo, min(hi, float(eff_mult)))
    return band_lrs, eff_mult


def compute_motion_lr_scale(f_turn, strength=0.0, ref_turnover=0.05):
    """Scale per-frame LR smoothly from measured 2D/3D/Fractal warp turnover `f_turn`.

    - Slow motion (`f_turn < 5%`): lowers LR (< 1.0x) to preserve fine detail without churn.
    - Fast motion (`f_turn > 5%`): boosts LR (> 1.0x) so newly exposed structure converges fast.
    Returns `(peak_scale, floor_scale, flat_scale)`. When `strength <= 0`, returns `(1.0, 1.0, 1.0)`.
    """
    s = max(0.0, min(1.0, float(strength or 0.0)))
    if s <= 1e-4 or f_turn is None:
        return 1.0, 1.0, 1.0
    f = max(0.005, min(1.0, float(f_turn)))
    raw = max(0.55, min(1.85, (f / float(ref_turnover)) ** 0.35))
    peak_scale = 1.0 + s * (raw - 1.0)
    floor_scale = peak_scale ** 0.40
    return peak_scale, floor_scale, peak_scale
