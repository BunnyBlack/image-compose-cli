# image-compose-cli

A lightweight, **Photoshop-free CLI + Agent Skill** for deterministic image compositing, curved-surface decal placement, lossless Gaussian blur, and typography — built specifically for AI Agents to drive in a 1–3 round visual closed loop.

Wrap transparent PNG decals (logos on bottles/packaging, emblems on apparel, markings on curved surfaces) onto illustrations or photographs with a horizontal circular arc and a parabolic vertical bulge, stage multiple gradient-backdrop subjects together with color-unmixed alpha matting and Z-order overlap, apply full-canvas or masked/ROI Gaussian blur (in sRGB or linear light, with premultiplied RGBA handling), or composite crisp multi-line/vertical typography onto images or transparent PNG decals using local system fonts plus on-demand open-source Google Fonts. Every lossless `render` reopens the full-resolution PNG, verifies every channel against the in-memory composite, and asserts zero modifications outside the effective alpha/coverage mask.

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
│       │   ├── image_compose.py                      # Main CLI (decal, stage, blur, text, fonts)
│       │   └── install_fonts.py                      # Local font scanner & on-demand Google Fonts installer
│       └── references/
│           ├── decal-perspective-and-blending.md     # Decal options, metrics, presets & troubleshooting
│           ├── blur-and-text-guide.md                # Blur, typography & font workflow reference
│           └── open-source-fonts.json                # Curated Google Fonts metadata & GitHub links (no binaries)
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

### 4. Lossless Gaussian blur (`blur preview` / `blur render`)

Blur the full canvas, a rounded ROI, polygon regions, or an external mask (use `--invert-mask` to keep a foreground subject sharp while blurring the background):

```bash
image-compose blur preview \
  --original temp/work/base.png \
  --roi 120 80 680 420 --corner-radius 16 --feather 12 --radius 18 \
  --out temp/work/blur_preview.png

image-compose blur render \
  --recipe temp/work/blur_preview.json \
  --out temp/work/blur_final.png \
  --mask-out temp/work/blur_mask.png
```

### 5. Local + open-source Google Fonts check & typography (`fonts` / `text`)

No font binaries are vendored in this repository. Inspect local system fonts and curated Google Fonts (`https://github.com/google/fonts`, SIL OFL 1.1) before installing on demand (with optional `--mirror` support if GitHub is slow):

```bash
# Check local system fonts & curated open-source font status (no network calls)
image-compose fonts check --lang all

# Install the lightweight quick preset (~19.6 MB, Noto Sans SC + 6 EN variable fonts)
python skills/image-compose-cli/scripts/install_fonts.py --preset quick
# Or via a user-provided mirror prefix:
python skills/image-compose-cli/scripts/install_fonts.py --preset quick --mirror https://your-mirror.example/

# Preview typography with coordinate rulers, anchor crosshair, and tight bbox
image-compose text preview \
  --original temp/work/base.png \
  --text "Hello World" --font inter --font-size 64 --weight 700 \
  --color "#FFFFFF" --shadow-offset 0 4 --shadow-blur 8 \
  --pos-frac 0.5 0.85 --anchor mb \
  --out temp/work/text_preview.png

# Full-resolution lossless render (or omit --original and use --auto-fit for a transparent decal PNG)
image-compose text render \
  --recipe temp/work/text_preview.json \
  --out temp/work/text_final.png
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
