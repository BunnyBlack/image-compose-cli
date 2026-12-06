# image-compose-cli

A lightweight, **Photoshop-free CLI + Agent Skill** for deterministic image compositing and curved-surface decal placement — built specifically for AI Agents to drive in a 1–3 round visual closed loop.

Wrap transparent PNG decals (logos on bottles/packaging, emblems on apparel, tattoos/markings on curved surfaces) onto illustrations or photographs with accurate 3D elliptical-cylinder perspective, premultiplied-alpha supersampling, adaptive highlight knockout (Photoshop Blend-If equivalent), explicit occlusion clipping, and **byte-exact lossless preservation** of every pixel outside the decal's effective alpha.

## Why CLI + Skill?

- **Zero heavy GUI dependencies**: Pure `NumPy + Pillow`. No Photoshop, ImageMagick, GIMP, or GPU diffusion re-rendering required.
- **Deterministic & pixel-lossless**: Only pixels touched by the decal's final alpha are modified (`full_pixels_changed_outside_alpha == 0` is enforced as a hard invariant).
- **Agent-native visual feedback loop**: `preview` outputs a 2×2 diagnostic sheet (ROI rulers & surface mask, projected UV curvature grid, effective ink alpha, zoomed lossless composite) plus structured JSON metrics and adjustment suggestions.
- **Extensible subcommand architecture**: Starts with `decal` (`preview` / `render`), structured to grow additional deterministic compositing modules (`through-cloth`, `color-match`, `blender-decal`, etc.).

## Repository Layout

```text
image-compose-cli/
├── pyproject.toml
├── skills/
│   └── image-compose-cli/
│       ├── SKILL.md                                  # Standalone Agent Skill specification
│       ├── scripts/
│       │   └── image_compose.py                      # Self-contained CLI script
│       └── references/
│           └── decal-perspective-and-blending.md     # Coordinate conventions, presets & troubleshooting
├── LICENSE
└── README.md
```

## Installation

### Option 1: Install as a CLI (`image-compose`)

```bash
pip install -e .
image-compose decal --help
```

### Option 2: Run directly as a zero-install Skill script

```bash
pip install numpy Pillow
python skills/image-compose-cli/scripts/image_compose.py decal --help
```

To use as an Agent Skill, copy or link `skills/image-compose-cli/` into your agent's skills directory.

## Quick Start

### 1. Diagnostic preview (2×2 visual sheet + JSON metrics)

```bash
image-compose decal preview \
  --original temp/work/base.png \
  --decal temp/work/logo.png \
  --surface generic \
  --roi 200 300 600 700 \
  --yaw -18 --pitch 5 --roll -3 --bulge 0.40 \
  --ink multiply --opacity 0.90 --highlight-knockout 0.35 \
  --out temp/work/round1_preview.png
```

### 2. Full-resolution lossless render from the verified recipe JSON

```bash
image-compose decal render \
  --recipe temp/work/round1_preview.json \
  --out temp/work/final.png \
  --mask-out temp/work/final_mask.png \
  --crop-out temp/work/final_crop.png
```

See [skills/image-compose-cli/SKILL.md](skills/image-compose-cli/SKILL.md) and [skills/image-compose-cli/references/decal-perspective-and-blending.md](skills/image-compose-cli/references/decal-perspective-and-blending.md) for the full 3-round Agent workflow, coordinate conventions, pose gate rules, and surface presets.

## Maintenance & Generality Policy

This repository ships **CLI + Skill only** and is intentionally kept domain-neutral and reusable:

- **Do not commit any image or media assets** (tests must synthesize inputs at runtime under gitignored `temp/`).
- **Do not introduce downstream project-specific descriptions, local paths, character/IP references, or bespoke workflow rules** into the CLI, `SKILL.md`, or `references/`. Keep project-specific presets and wrappers in downstream repositories.
- See [AGENTS.md](AGENTS.md) for the full maintenance checklist.

## License

MIT — see [LICENSE](LICENSE).
