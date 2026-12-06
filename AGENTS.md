# Maintenance Rules (`image-compose-cli`)

This repository is a **public, general-purpose `CLI + Skill`** for deterministic image compositing and curved-surface decal placement. Any contributor or AI Agent modifying this repository **MUST** obey the following boundaries:

## 1. Strict Generality & Zero Project-Specific Content

- **No project-specific assets or media**: Never commit images, sample decals, reference photos, masks, PSD/XCF files, or any binary media assets. Automated tests must generate synthetic images in memory or under gitignored `temp/` at runtime and delete them afterward.
- **No downstream or private-project descriptions**: Never introduce downstream repository names, private local paths, character/IP names, domain-specific niche jargon, or bespoke business-workflow instructions into code, CLI help strings, `SKILL.md`, `references/`, or `README.md`.
- **Keep CLI interfaces domain-neutral**: New subcommands, flags, surface modes, presets, and documentation examples must stay generic and reusable across photography, product packaging, apparel, and stylized illustration workflows.
- **Keep project-specific glue in downstream repos**: Any workflow-specific wrappers, asset catalogs, or domain presets belong strictly in the downstream consumer repository, never here.

## 2. Code & Encoding Hygiene

- Text files use **UTF-8 (no BOM)** and **CRLF** line endings.
- Keep runtime dependencies minimal (`numpy` and `Pillow` only for core deterministic modules).
- Preserve the hard lossless invariant (`full_pixels_changed_outside_alpha == 0`) on all `render` outputs.
- Before committing, verify `git status` and `git diff` contain **only CLI code, Skill docs, and repo metadata**—zero media files and zero downstream project references.
