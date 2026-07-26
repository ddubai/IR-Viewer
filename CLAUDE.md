# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

This repository currently contains only planning documents (`README.md`, `PLAN.md`) — no source code, `pyproject.toml`, or directory scaffolding exists yet. `PLAN.md` (written in Korean) is the authoritative spec: it defines the product, tech stack, target directory layout, and a phased sequence of Claude Code build prompts. Until the project is scaffolded, there are no build/lint/test commands to run — creating them (starting with `uv init` / `pyproject.toml`) is itself the first task described in `PLAN.md`.

When picking up work here, read `PLAN.md` in full first — it is short and contains the concrete spec for whatever phase is being implemented.

## Project overview

**IR-Viewer** (Image Restoration Viewer) is a desktop application for comparing, analyzing, and aligning large (3000x3000) 16-bit grayscale SEM `.tif` images, built to support development of Denoising and Super-Resolution models. Core value props:

- Perfectly synchronized N-way split image viewing (A/B toggle, curtain/wipe view).
- Deep-learning-based precision image registration (ROMA, MatchAnything) plus manual sub-pixel correction.
- SEM metrology: quantitative image-quality metrics and line-profile analysis.

### Architecture direction: desktop-first, server-ready

Discussed with the user (2026-07-26) — this refines `PLAN.md`, it isn't in the original spec. The user is considering eventually running the compute/model side on a remote Linux or Windows server with the viewer accessed from a local PC. Decision: **stay desktop-first with PyQt6**, not web-first — the app's core value (frame-perfect synced multi-panel pan/zoom, A/B flicker, curtain view, sub-pixel keyboard nudging) is close to free in PyQt6/QGraphicsView but requires building tiled/WebGL rendering infrastructure from scratch on the web for large 16-bit TIFs, multiplying effort before a usable viewer even exists.

To keep the remote/server path open without a future rewrite: `src/matching/` and `src/analysis/` (and any model-inference code) must stay UI-agnostic — no PyQt imports, no dependency on the Qt event loop for their core logic. `QThread` workers there should be thin wrappers around plain-Python functions/classes, so that logic can later be wrapped behind a FastAPI (or similar) service and called remotely, by a future web frontend or by this same PyQt6 client pointed at a remote host.

### Planned tech stack

- Python 3.10+, managed with `uv` (no pip/poetry)
- GUI: PyQt6 — UI thread and compute must be separated via `QThread` workers (never block the UI thread with matching/inference/metric work)
- Image I/O/processing: OpenCV, `tifffile` (large TIF I/O), NumPy
- Deep learning: PyTorch, Torchvision
- Logging: Loguru, writing dated log files under `logs/`

### Planned directory structure

```
ir_viewer/
├── pyproject.toml         # uv dependencies + project metadata
├── main.py                # entry point
├── src/
│   ├── ui/                # PyQt6 widgets, main window, dialogs (incl. QDockWidget panels)
│   ├── viewer/             # QGraphicsView-based synchronized viewer, curtain view, 1D profile view
│   ├── core/                # TIF I/O, QSettings-based state persistence, logging manager
│   ├── matching/           # OpenCV template matching + ROMA/MatchAnything wrappers (QThread workers)
│   └── analysis/           # PSNR/SSIM computation, LER (line edge roughness) math
├── samples/                # test 3000x3000 TIF images (HQ/LQ pairs)
└── logs/                   # dated .log run logs
```

### Key functional requirements from the spec

- **Split viewer**: up to 3 panels (HQ/LQ/DN/SR), switchable via number keys `1`/`2`/`3`; pan/zoom must stay perfectly synced across all active panels.
- **LR upscaling**: low-res images are upscaled in real time to match HQ (3000x3000) resolution on load.
- **A/B flicker mode**: holding `Tab` swaps the displayed image (e.g. HQ ↔ DN) for fast difference-spotting.
- **Curtain view**: a mouse-draggable slider overlay reveals one image vs. another within a single panel.
- **Capture/export**: `C` = drag-to-crop ROI capture and save; `Ctrl+Shift+S` = merge visible panels side-by-side and save; also support saving the full original-resolution image.
- **Matching pipeline**: load `LQ`/`HQ` folders → choose algorithm (OpenCV Template Matching, ROMA, MatchAnything) → run in a `QThread` worker → write aligned output to `LQ_{algorithm}/` with matching filenames → refresh the UI file list. Manual sub-pixel correction via arrow keys after matching.
- **Metrology**: real-time PSNR/SSIM/LPIPS/SNR over the current on-screen ROI shown in the status bar; a Jet/Inferno-colormapped difference map (`|HQ - DN|`); a 1D line-profile tool (draw a line → intensity plot in a bottom dock, overlaying profiles from multiple panels) with basic LER analysis.
- **Optional live inference**: load a `.pt`/`.onnx` model and run denoising/SR inference on a selected ROI directly in the viewer.
- **State persistence**: dock/window layout must survive restarts via `QSettings`.
