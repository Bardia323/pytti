"""Spatially-structured, gradient-RMS-calibrated RGB noise injection for PyTTI optimization.

Supports multiple noise types (Pink 1/f, Brown 1/f², Blue, Pyramid, Curl, White) with
scale, temporal persistence (AR(1) coherent drift), channel mode (RGB / Luma / Chroma),
and optional step-horizon fade-out.
"""
import math
import torch
import torch.nn.functional as F

NOISE_MODES = (
    "Off",
    "Pink (1/f)",
    "Brown (1/f²)",
    "Blue (high-freq)",
    "Pyramid (multiscale)",
    "Curl (swirl)",
    "White (Gaussian)",
)

_FREQ_CACHE = {}
_PREV_NOISE = {}  # (mode, shape, color) -> unit-RMS tensor for temporal persistence


def _freq_radius(h: int, w: int, device: torch.device) -> torch.Tensor:
    key = (h, w, device)
    r = _FREQ_CACHE.get(key)
    if r is None:
        fy = torch.fft.fftfreq(h, device=device).view(-1, 1)
        fx = torch.fft.rfftfreq(w, device=device).view(1, -1)
        r = torch.sqrt(fy * fy + fx * fx).clamp_min(1.0 / max(h, w))
        if len(_FREQ_CACHE) > 16:
            _FREQ_CACHE.clear()
        _FREQ_CACHE[key] = r
    return r


def _spectral_noise(shape, device, exponent: float, scale: float = 1.0) -> torch.Tensor:
    """Generate unit-RMS 2D noise with radial amplitude spectrum ~ f^exponent, shifted by `scale`."""
    B, C, H, W = shape
    white = torch.randn(B, C, H, W, device=device, dtype=torch.float32)
    spec = torch.fft.rfft2(white)
    r = _freq_radius(H, W, device)
    s = max(0.25, min(4.0, float(scale)))
    filt = r.pow(exponent)
    if s > 1.01:
        # Larger scale -> attenuate higher frequencies smoothly (broader features)
        f_cut = 0.5 / s
        filt = filt * torch.exp(-0.5 * (r / f_cut).square())
    elif s < 0.99:
        # Smaller scale -> attenuate lower frequencies smoothly (finer features)
        f_cut = 0.08 / s
        filt = filt * (1.0 - torch.exp(-0.5 * (r / f_cut).square()))
    filt[0, 0] = 0.0  # zero DC so noise never shifts overall brightness/color
    out = torch.fft.irfft2(spec * filt[None, None], s=(H, W))
    return out / out.square().mean().sqrt().clamp_min(1e-8)


def _pyramid_noise(shape, device, scale: float = 1.0) -> torch.Tensor:
    """Multi-octave bilinear spatial pyramid noise (Perlin-like organic texture)."""
    B, C, H, W = shape
    s = max(0.25, min(4.0, float(scale)))
    acc = torch.zeros(B, C, H, W, device=device, dtype=torch.float32)
    weight = 1.0
    for base_stride in (16, 8, 4, 2, 1):
        stride = max(1, int(round(base_stride * s)))
        hs, ws = max(2, -(-H // stride)), max(2, -(-W // stride))
        n = torch.randn(B, C, hs, ws, device=device, dtype=torch.float32)
        if hs != H or ws != W:
            n = F.interpolate(n, size=(H, W), mode="bilinear", align_corners=False)
        acc.add_(n, alpha=weight)
        weight *= 0.65
    acc.sub_(acc.mean(dim=(-2, -1), keepdim=True))
    return acc / acc.square().mean().sqrt().clamp_min(1e-8)


def _curl_noise(shape, device, scale: float = 1.0) -> torch.Tensor:
    """Divergence-free 2D curl noise derived from a smooth 1/f^1.5 streamfunction."""
    B, C, H, W = shape
    psi = _spectral_noise((B, C, H, W), device, exponent=-1.5, scale=scale)
    dpsi_dy = torch.roll(psi, -1, dims=-2) - torch.roll(psi, 1, dims=-2)
    dpsi_dx = torch.roll(psi, -1, dims=-1) - torch.roll(psi, 1, dims=-1)
    ang = torch.rand(B, C, 1, 1, device=device) * (2.0 * math.pi)
    out = dpsi_dy * torch.cos(ang) - dpsi_dx * torch.sin(ang)
    out.sub_(out.mean(dim=(-2, -1), keepdim=True))
    return out / out.square().mean().sqrt().clamp_min(1e-8)


def _shape_channels(n: torch.Tensor, color: str) -> torch.Tensor:
    if n.shape[1] != 3:
        return n
    if color == "Luma":
        luma = n.mean(dim=1, keepdim=True).expand_as(n)
        return luma / luma.square().mean().sqrt().clamp_min(1e-8)
    if color == "Chroma":
        ch = n - n.mean(dim=1, keepdim=True)
        return ch / ch.square().mean().sqrt().clamp_min(1e-8)
    return n


@torch.no_grad()
def apply_gradient_noise(
    grad: torch.Tensor,
    mode: str,
    strength: float,
    scale: float = 1.0,
    persist: float = 0.0,
    color: str = "RGB",
    decay: float = 0.0,
    step: int = 0,
    horizon: int = 120,
) -> torch.Tensor:
    """Inject structured RGB noise calibrated to `eff_strength * rms(grad)`."""
    if not mode or mode == "Off" or strength <= 0.0:
        return grad
    eff_strength = float(strength)
    dec = max(0.0, min(1.0, float(decay or 0.0)))
    if dec > 0.0:
        prog = max(0.0, min(1.0, float(max(0, int(step))) / max(1.0, float(horizon or 120))))
        # Smooth cosine taper down to (1 - dec) * strength over the horizon
        taper = 1.0 - dec * (0.5 * (1.0 - math.cos(math.pi * prog)))
        eff_strength *= taper
        if eff_strength <= 1e-6:
            return grad
    g = grad.float()
    rms = g.square().mean().sqrt()
    if rms < 1e-12:
        return grad
    shape, dev = g.shape, g.device
    if mode == "Pink (1/f)":
        n = _spectral_noise(shape, dev, exponent=-1.0, scale=scale)
    elif mode == "Brown (1/f²)":
        n = _spectral_noise(shape, dev, exponent=-2.0, scale=scale)
    elif mode == "Blue (high-freq)":
        n = _spectral_noise(shape, dev, exponent=1.0, scale=scale)
    elif mode == "Pyramid (multiscale)":
        n = _pyramid_noise(shape, dev, scale=scale)
    elif mode == "Curl (swirl)":
        n = _curl_noise(shape, dev, scale=scale)
    else:  # "White (Gaussian)"
        n = torch.randn(shape, device=dev, dtype=torch.float32)

    n = _shape_channels(n, str(color or "RGB"))

    rho = max(0.0, min(0.98, float(persist or 0.0)))
    if rho > 0.0:
        key = (mode, tuple(shape), str(color or "RGB"), dev)
        prev = _PREV_NOISE.get(key)
        if prev is not None and prev.shape == n.shape and prev.device == dev:
            # Variance-preserving AR(1) temporal blend so RMS stays exactly 1.0
            n = prev * rho + n * math.sqrt(max(1e-6, 1.0 - rho * rho))
            n = n / n.square().mean().sqrt().clamp_min(1e-8)
        if len(_PREV_NOISE) > 8:
            _PREV_NOISE.clear()
        _PREV_NOISE[key] = n.detach()
    else:
        _PREV_NOISE.clear()

    out = g + n * (rms * eff_strength)
    return out.to(grad.dtype)
