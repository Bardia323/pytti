# Changelog

All notable changes to **PyTTI** are tracked here between releases.

## [Unreleased]
### Added
- **10×–30× Faster Video Source & Rotoscoping (`pytti/Notebook.py`, `pytti/LossAug/OpticalFlowLoss.py`)**:
  - Replaced `imageio` FFmpeg pipe + `_converted.mp4` re-encode with **`FastVideoReader`** (direct OpenCV decoding, 64-frame LRU RAM ring buffer, background prefetch thread, and fast `cv2.resize` — drops frame reads from ~150–600 ms to `< 1 ms` with zero disk bloat).
  - Optimized **`OpticalFlowLoss`**: removed per-frame `gc.collect()` / `torch.cuda.empty_cache()` stalls and thread-unsafe `os.chdir`, batched forward + backward flow into a single `batch=2` FP16 GPU call (`get_flow_bidir`), capped flow resolution at `≤ 768 px` with exact vector upscaling, and eliminated redundant CPU/PIL round-trips.
- **7 Topological Cutout Patterns (`pytti/cutout_sampling.py`, `pytti/test_cutout_topologies.py`, `Pytti_7.ipynb`)**: added `Hyperbolic Disk` (Poincaré shrinking rim), `Dipole Vortex` (twin-pole figure-8 flow), `Möbius Twist` (smooth 0°→180° half-twist), `Counter-Rotating Rings` (alternating ±twist interlocking bands), `Torus Wrap` (borderless modular wrap across opposite edges), `Voronoi Shards` (9-cell faceted local gravities), and `Depth-Contour Aligned` (aligns cutouts along 3D depth ridges / luma contours), with shared `topology_angles_and_scales()` so Diffusion matches PyTTI automatically.
- **Motion-Tracked & Orientation-Matched Cutouts (`pytti/cutout_sampling.py`, `pytti/test_cutout_tracking.py`, `Pytti_7.ipynb`)**: added `MotionCutoutTracker` + `oriented_affine_theta`, using the exact backward warp grid (`_MOTION["grid"]`) and polar decomposition of its 2×2 Jacobian to rotate, translate, and scale tracked cutouts with camera motion so subjects (like faces) stay upright and intact; cutouts exiting the frame or over/under-zooming respawn automatically in newly disoccluded / stretched / smeared regions. Controlled via `cut_motion_track` (`OPT["cut_motion_track"]`).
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
