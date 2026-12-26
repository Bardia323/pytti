# Changelog

All notable changes to **PyTTI** are tracked here between releases.

## [Unreleased]
### Added
- **Draft Mode kernel/engine support** (`Pytti_7.ipynb` Cell 11): added `_draft_cutn` cutout cap override and `_draft_lr_mult` learning-rate multiplier for fast static draft previews.

## [1.0.0] - 2026-12-26 (First Patreon Release)
### Added
- **Image-Driven Inspiration Mixer** (`image_inspiration.py`): multi-image CLIP/SigLIP guidance with `Image-only` mode, scale-matched 3-tier motif banks, per-image `All / Subject / Style` roles, aspect-preserving global encoding, coherence-first macro routing, exact per-model `clip_normalize`, and 4 live mix modes (`Creative Mix`, `Style + Motif Collage`, `Smooth Blend`, `Morph / Cycle`).
- **Auto Optimal Steps & Cutouts** (`auto_budget.py`): live motion-adaptive step count and per-model cutout sizing based on canvas geometry, `Balanced` R3 stratification, and real-time GPU warp turnover.
- **Cutout Sampling Suite** (`cutout_sampling.py`): 10 cutout geometries, live pattern modifiers (`overview`, `native_detail`, `Temporal R3`, `coarse_to_fine`, `aspect_jitter`, `radial_blend`, `spiral_angle`, `model_split`), and 4 adaptive spatial focus modes.
- **Adaptive Per-Frame LR Schedules** (`lr_schedule.py`): `Cosine decay`, `Warmup + Cosine`, and `Plateau adaptive`.
- **Native CUDA Acceleration** (`_cuda_ops.py`): persistent `.so`-cached CUDA kernels for `fast_decode` backward (`1–64` palettes), 1-pass FP32 `PalletNorm`, warp-coalesced `trilinear_cutouts` backward, and vectorized `float4` fused `FastAdam`.
- **Long-Run Palette Stabilization**: `0.35×` palette LR damping and branchless constant-luminance soft chroma guard in `PixelImage.update()`.
