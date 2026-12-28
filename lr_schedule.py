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
    T = max(1, int(total_steps))
    if T <= 1:
        return 0.5 * (hi + lo)
    u = max(0.0, min(1.0, float(step_idx) / float(T - 1)))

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
