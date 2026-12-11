# image-compose-cli

A lightweight, **Photoshop-free CLI + Agent Skill** for deterministic image compositing and curved-surface decal placement — built specifically for AI Agents to drive in a 1–3 round visual closed loop.

Wrap transparent PNG decals (logos on bottles/packaging, emblems on apparel, tattoos/markings on curved surfaces) onto illustrations or photographs with a horizontal circular arc and a parabolic vertical bulge, or stage multiple gradient-backdrop subjects together with color-unmixed alpha matting, Z-order overlap, and seamless backdrop reconstruction. The decal renderer projects the surface through a perspective camera, filters premultiplied color with mipmaps and tiled supersampling, and applies highlight and visibility masks. Every decal render reopens the full-resolution PNG, verifies every channel against the in-memory composite and checks zero-coverage pixels against the original. Exporting the coverage mask is optional.

## Why CLI + Skill?

- **Zero heavy GUI dependencies**: Pure `NumPy + Pillow`. No Photoshop, ImageMagick, GIMP, or GPU diffusion re-rendering required.
- **Deterministic & pixel-lossless**: Only pixels touched by the decal's final alpha are modified (`full_pixels_changed_outside_alpha == 0` is enforced as a hard invariant).
- **Agent-native visual feedback loop**: `preview` outputs a 2×2 diagnostic sheet (ROI rulers & surface mask, projected UV curvature grid, effective ink alpha, zoomed lossless composite) plus structured JSON metrics and adjustment suggestions.
- **Color and transparency**: Choose sRGB or linear-light filtering and blending. RGBA inputs default to Porter–Duff source-over. Use `--base-alpha-mode preserve` to retain the original alpha channel.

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
│           └── decal-perspective-and-blending.md     # Options, metrics, presets & troubleshooting
├── tests/test_image_compose.py                       # Synthetic unittest suite
├── LICENSE
└── README.md
```

## Installation

### Option 1: Install as a CLI (`image-compose`)

```bash
pip install -e .
image-compose decal render --help
```

### Option 2: Run directly as a zero-install Skill script

```bash
pip install "numpy>=1.24" "Pillow>=10.0"
python skills/image-compose-cli/scripts/image_compose.py decal preview --help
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

### 3. Multi-subject gradient matting & Z-order overlap staging (`stage`)

Combine separately rendered subjects standing on smooth gradient backdrops onto one unified high-resolution canvas with bilinear background estimation, flat interior-hole matting, edge color unmixing (de-fringe), Z-order overlap layering, and optional soft contact drop-shadows:

```bash
image-compose stage \
  --layer temp/work/right_subject.png:840:120:0.90:1 \
  --layer temp/work/left_subject.png:0:0:1.0:2 \
  --canvas-size 2320 2480 \
  --crop 120 0 2160 2440 \
  --overlap-shadow 0.22 --overlap-shadow-radius 24 \
  --out temp/work/staged_group.png \
  --json-out temp/work/staged_group.json
```

Supply single-frame, 8-bit RGB or RGBA images for the original and decal. PNG is the recommended interchange format. Visibility masks must also be single-frame. Preview sheets use the raw decoded pixel orientation without EXIF rotation and display transparency over a checkerboard. Both `--supersample` and `--preview-scale` accept integers from 1 through 16.

The PNG render retains the decoded dimensions, channel count and available ICC, DPI and EXIF metadata. PNG stores resolution as integer pixels per meter in its `pHYs` chunk, so DPI read back from a JPEG-to-PNG render can differ slightly through rounding. Set `--blend-space linear` for linear sRGB math. The CLI copies ICC metadata and assumes sRGB channel values for this math.

A command returns one JSON object on stdout. Exit code `0` indicates success, `1` indicates a validation or I/O error, and `2` indicates a pose outside the configured gate. Unknown recipe keys produce a validation error. An empty projection produces a valid unchanged render and a suggestion. Every output path, including the default JSON sidecar, must be distinct from the inputs and other outputs. If an output write or the render audit fails, the CLI restores the files it touched.

See [skills/image-compose-cli/SKILL.md](skills/image-compose-cli/SKILL.md) and [skills/image-compose-cli/references/decal-perspective-and-blending.md](skills/image-compose-cli/references/decal-perspective-and-blending.md) for the full 3-round Agent workflow, coordinate conventions, pose gate rules, and surface presets.

## Tests

Run the synthetic regression suite from the repository root with `python -m unittest discover -s tests -v`. It creates its image fixtures in disposable directories under `temp/`.

## Maintenance & Generality Policy

This repository ships **CLI + Skill only** and is intentionally kept domain-neutral and reusable:

- **Do not commit any image or media assets** (tests must synthesize inputs at runtime under gitignored `temp/`).
- **Do not introduce downstream project-specific descriptions, local paths, character/IP references, or bespoke workflow rules** into the CLI, `SKILL.md`, or `references/`. Keep project-specific presets and wrappers in downstream repositories.
- See [AGENTS.md](AGENTS.md) for the full maintenance checklist.

## License

MIT — see [LICENSE](LICENSE).
