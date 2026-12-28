"""Spatially-structured, gradient-RMS-calibrated RGB noise injection for PyTTI optimization.

Replaces unscaled pixel-white SGLD noise (which Adam either drowns out or turns into static)
with structured 2D noise fields scaled directly to the active RGB gradient's RMS energy so
the strength control works predictably at any learning rate, resolution, or optimizer.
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


def _spectral_noise(shape, device, exponent: float) -> torch.Tensor:
    """Generate unit-RMS 2D noise with radial amplitude spectrum ~ f^exponent."""
    B, C, H, W = shape
    white = torch.randn(B, C, H, W, device=device, dtype=torch.float32)
    spec = torch.fft.rfft2(white)
    r = _freq_radius(H, W, device)
    filt = r.pow(exponent)
    filt[0, 0] = 0.0  # zero DC so noise never shifts overall brightness/color
    out = torch.fft.irfft2(spec * filt[None, None], s=(H, W))
    return out / out.square().mean().sqrt().clamp_min(1e-8)


def _pyramid_noise(shape, device) -> torch.Tensor:
    """Multi-octave bilinear spatial pyramid noise (Perlin-like organic texture)."""
    B, C, H, W = shape
    acc = torch.zeros(B, C, H, W, device=device, dtype=torch.float32)
    weight = 1.0
    for stride in (16, 8, 4, 2, 1):
        hs, ws = max(2, -(-H // stride)), max(2, -(-W // stride))
        n = torch.randn(B, C, hs, ws, device=device, dtype=torch.float32)
        if stride > 1:
            n = F.interpolate(n, size=(H, W), mode="bilinear", align_corners=False)
        acc.add_(n, alpha=weight)
        weight *= 0.65
    acc.sub_(acc.mean(dim=(-2, -1), keepdim=True))
    return acc / acc.square().mean().sqrt().clamp_min(1e-8)


def _curl_noise(shape, device) -> torch.Tensor:
    """Divergence-free 2D curl noise derived from a smooth 1/f^1.5 streamfunction."""
    B, C, H, W = shape
    psi = _spectral_noise((B, C, H, W), device, exponent=-1.5)
    # Central differences for (dpsi/dy, -dpsi/dx)
    dpsi_dy = torch.roll(psi, -1, dims=-2) - torch.roll(psi, 1, dims=-2)
    dpsi_dx = torch.roll(psi, -1, dims=-1) - torch.roll(psi, 1, dims=-1)
    # Project onto a random unit angle per channel so eddies swirl isotropically across RGB
    ang = torch.rand(B, C, 1, 1, device=device) * (2.0 * math.pi)
    out = dpsi_dy * torch.cos(ang) - dpsi_dx * torch.sin(ang)
    out.sub_(out.mean(dim=(-2, -1), keepdim=True))
    return out / out.square().mean().sqrt().clamp_min(1e-8)


@torch.no_grad()
def apply_gradient_noise(grad: torch.Tensor, mode: str, strength: float) -> torch.Tensor:
    """Inject structured RGB noise calibrated to `strength * rms(grad)`."""
    if not mode or mode == "Off" or strength <= 0.0:
        return grad
    g = grad.float()
    rms = g.square().mean().sqrt()
    if rms < 1e-12:
        return grad
    shape, dev = g.shape, g.device
    if mode == "Pink (1/f)":
        n = _spectral_noise(shape, dev, exponent=-1.0)
    elif mode == "Brown (1/f²)":
        n = _spectral_noise(shape, dev, exponent=-2.0)
    elif mode == "Blue (high-freq)":
        n = _spectral_noise(shape, dev, exponent=1.0)
    elif mode == "Pyramid (multiscale)":
        n = _pyramid_noise(shape, dev)
    elif mode == "Curl (swirl)":
        n = _curl_noise(shape, dev)
    else:  # "White (Gaussian)"
        n = torch.randn(shape, device=dev, dtype=torch.float32)
    out = g + n * (rms * float(strength))
    return out.to(grad.dtype)
