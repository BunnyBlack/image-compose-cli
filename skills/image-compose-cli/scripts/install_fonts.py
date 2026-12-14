"""Cross-platform font discovery, catalog check, and on-demand open-source font installer.

Zero third-party dependencies (Python standard library only). No font binaries are
stored in this repository; fonts are fetched on demand from official Google Fonts
GitHub URLs (with optional user-supplied mirror prefix) into a user-level directory.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import sys
import tempfile
from typing import Any
import urllib.error
import urllib.parse
import urllib.request


FONT_EXTENSIONS = (".ttf", ".otf", ".ttc")
VALID_FONT_MAGICS = (b"\x00\x01\x00\x00", b"OTTO", b"ttcf", b"true")
MAX_FONT_DOWNLOAD_BYTES = 128 * 1024 * 1024
_STYLE_SUFFIX_RE = re.compile(
    r"(?:[\[\(][^\]\)]*[\]\)])|(?:[-_\s]+(?:vf|var|variable|regular|bold|italic|light|medium|semibold|demibold|extrabold|ultrabold|extralight|ultralight|thin|black|heavy|truetype))+$",
    re.IGNORECASE,
)

WEIGHT_ALIASES = {
    "thin": 100,
    "hairline": 100,
    "extralight": 200,
    "ultralight": 200,
    "light": 300,
    "regular": 400,
    "normal": 400,
    "medium": 500,
    "semibold": 600,
    "demibold": 600,
    "bold": 700,
    "extrabold": 800,
    "ultrabold": 800,
    "black": 900,
    "heavy": 900,
}

# Fallback copy kept in sync with skills/image-compose-cli/references/open-source-fonts.json
# so wheel/editable installs without package-data still work cleanly.
BUILTIN_CATALOG: dict[str, Any] = {
    "schema_version": 1,
    "description": "Curated Google Fonts open-source catalog (SIL OFL 1.1) for image-compose-cli. No binary font files are vendored in this repository.",
    "source_repo": "https://github.com/google/fonts",
    "cjk_release_repo": "https://github.com/notofonts/noto-cjk/releases",
    "presets": {
        "quick": {
            "label": "Quick Essential Pack (ZH Sans + 6 EN Variable Fonts)",
            "description": "Covers Chinese sans-serif (all weights 100-900) plus 6 English sans/serif/display/mono variable fonts (~19.6 MB, typically 15-45s).",
            "fonts": [
                "noto-sans-sc",
                "inter",
                "roboto",
                "montserrat",
                "playfair-display",
                "oswald",
                "jetbrains-mono",
            ],
        },
        "en": {
            "label": "English Core Pack (6 Variable Fonts)",
            "description": "Compact Latin variable fonts covering sans, serif, display, and monospace (~2.7 MB, typically 2-5s).",
            "fonts": [
                "inter",
                "roboto",
                "montserrat",
                "playfair-display",
                "oswald",
                "jetbrains-mono",
            ],
        },
        "zh-light": {
            "label": "Chinese Versatile Pack (Sans + Elegant Serif + Brush)",
            "description": "Noto Sans SC variable font plus lightweight Chinese serif and calligraphy display fonts (~28.6 MB, typically 30-60s).",
            "fonts": ["noto-sans-sc", "zcool-xiaowei", "ma-shan-zheng"],
        },
        "all": {
            "label": "Full Curated Pack (All 10 Fonts)",
            "description": "All 10 curated Google Fonts including Noto Serif SC variable font (~55.2 MB, typically 1-2 min).",
            "fonts": [
                "noto-sans-sc",
                "noto-serif-sc",
                "zcool-xiaowei",
                "ma-shan-zheng",
                "inter",
                "roboto",
                "montserrat",
                "playfair-display",
                "oswald",
                "jetbrains-mono",
            ],
        },
    },
    "fonts": [
        {
            "id": "noto-sans-sc",
            "name": "Noto Sans SC",
            "display_name": "Noto Sans SC (思源黑体)",
            "aliases": ["notosanssc", "思源黑体", "noto-sans-cjk"],
            "category": "sans",
            "scripts": ["CJK-SC", "Latin"],
            "license": "OFL-1.1",
            "variable": True,
            "axes": ["wght"],
            "filename": "NotoSansSC[wght].ttf",
            "size_bytes": 17772300,
            "approx_size_mb": 16.95,
            "repo_url": "https://github.com/google/fonts/tree/main/ofl/notosanssc",
            "download_url": "https://raw.githubusercontent.com/google/fonts/main/ofl/notosanssc/NotoSansSC%5Bwght%5D.ttf",
            "notes": "Clean modern Simplified Chinese + Latin sans-serif variable font (weights 100-900).",
        },
        {
            "id": "noto-serif-sc",
            "name": "Noto Serif SC",
            "display_name": "Noto Serif SC (思源宋体)",
            "aliases": ["notoserifsc", "思源宋体", "noto-serif-cjk"],
            "category": "serif",
            "scripts": ["CJK-SC", "Latin"],
            "license": "OFL-1.1",
            "variable": True,
            "axes": ["wght"],
            "filename": "NotoSerifSC[wght].ttf",
            "size_bytes": 25125512,
            "approx_size_mb": 23.96,
            "repo_url": "https://github.com/google/fonts/tree/main/ofl/notoserifsc",
            "download_url": "https://raw.githubusercontent.com/google/fonts/main/ofl/notoserifsc/NotoSerifSC%5Bwght%5D.ttf",
            "notes": "Editorial Simplified Chinese + Latin serif variable font (weights 200-900).",
        },
        {
            "id": "zcool-xiaowei",
            "name": "ZCOOL XiaoWei",
            "display_name": "ZCOOL XiaoWei (站酷小薇体)",
            "aliases": ["zcoolxiaowei", "站酷小薇体", "小薇体"],
            "category": "serif",
            "scripts": ["CJK-SC", "Latin"],
            "license": "OFL-1.1",
            "variable": False,
            "axes": [],
            "filename": "ZCOOLXiaoWei-Regular.ttf",
            "size_bytes": 6313808,
            "approx_size_mb": 6.02,
            "repo_url": "https://github.com/google/fonts/tree/main/ofl/zcoolxiaowei",
            "download_url": "https://raw.githubusercontent.com/google/fonts/main/ofl/zcoolxiaowei/ZCOOLXiaoWei-Regular.ttf",
            "notes": "Lightweight refined Chinese serif display font for posters and titles.",
        },
        {
            "id": "ma-shan-zheng",
            "name": "Ma Shan Zheng",
            "display_name": "Ma Shan Zheng (马善政毛笔楷书)",
            "aliases": ["mashanzheng", "马善政", "毛笔楷书"],
            "category": "handwriting",
            "scripts": ["CJK-SC", "Latin"],
            "license": "OFL-1.1",
            "variable": False,
            "axes": [],
            "filename": "MaShanZheng-Regular.ttf",
            "size_bytes": 5857936,
            "approx_size_mb": 5.59,
            "repo_url": "https://github.com/google/fonts/tree/main/ofl/mashanzheng",
            "download_url": "https://raw.githubusercontent.com/google/fonts/main/ofl/mashanzheng/MaShanZheng-Regular.ttf",
            "notes": "Lightweight Chinese brush-calligraphy style font for stylized headings.",
        },
        {
            "id": "inter",
            "name": "Inter",
            "display_name": "Inter",
            "aliases": ["inter-var"],
            "category": "sans",
            "scripts": ["Latin"],
            "license": "OFL-1.1",
            "variable": True,
            "axes": ["opsz", "wght"],
            "filename": "Inter[opsz,wght].ttf",
            "size_bytes": 876576,
            "approx_size_mb": 0.84,
            "repo_url": "https://github.com/google/fonts/tree/main/ofl/inter",
            "download_url": "https://raw.githubusercontent.com/google/fonts/main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf",
            "notes": "Crisp geometric UI and graphic-design Latin sans-serif variable font.",
        },
        {
            "id": "roboto",
            "name": "Roboto",
            "display_name": "Roboto",
            "aliases": ["roboto-var"],
            "category": "sans",
            "scripts": ["Latin"],
            "license": "OFL-1.1",
            "variable": True,
            "axes": ["wdth", "wght"],
            "filename": "Roboto[wdth,wght].ttf",
            "size_bytes": 488584,
            "approx_size_mb": 0.47,
            "repo_url": "https://github.com/google/fonts/tree/main/ofl/roboto",
            "download_url": "https://raw.githubusercontent.com/google/fonts/main/ofl/roboto/Roboto%5Bwdth%2Cwght%5D.ttf",
            "notes": "Google's neutral Latin sans-serif variable font with width and weight axes.",
        },
        {
            "id": "montserrat",
            "name": "Montserrat",
            "display_name": "Montserrat",
            "aliases": ["montserrat-var"],
            "category": "sans",
            "scripts": ["Latin"],
            "license": "OFL-1.1",
            "variable": True,
            "axes": ["wght"],
            "filename": "Montserrat[wght].ttf",
            "size_bytes": 744936,
            "approx_size_mb": 0.71,
            "repo_url": "https://github.com/google/fonts/tree/main/ofl/montserrat",
            "download_url": "https://raw.githubusercontent.com/google/fonts/main/ofl/montserrat/Montserrat%5Bwght%5D.ttf",
            "notes": "Bold geometric sans-serif great for headlines, product labels, and posters.",
        },
        {
            "id": "playfair-display",
            "name": "Playfair Display",
            "display_name": "Playfair Display",
            "aliases": ["playfair", "playfairdisplay"],
            "category": "serif",
            "scripts": ["Latin"],
            "license": "OFL-1.1",
            "variable": True,
            "axes": ["wght"],
            "filename": "PlayfairDisplay[wght].ttf",
            "size_bytes": 300724,
            "approx_size_mb": 0.29,
            "repo_url": "https://github.com/google/fonts/tree/main/ofl/playfairdisplay",
            "download_url": "https://raw.githubusercontent.com/google/fonts/main/ofl/playfairdisplay/PlayfairDisplay%5Bwght%5D.ttf",
            "notes": "High-contrast editorial Latin serif variable font for luxury and magazine titles.",
        },
        {
            "id": "oswald",
            "name": "Oswald",
            "display_name": "Oswald",
            "aliases": ["oswald-var"],
            "category": "display",
            "scripts": ["Latin"],
            "license": "OFL-1.1",
            "variable": True,
            "axes": ["wght"],
            "filename": "Oswald[wght].ttf",
            "size_bytes": 172088,
            "approx_size_mb": 0.16,
            "repo_url": "https://github.com/google/fonts/tree/main/ofl/oswald",
            "download_url": "https://raw.githubusercontent.com/google/fonts/main/ofl/oswald/Oswald%5Bwght%5D.ttf",
            "notes": "Condensed grotesque display variable font for posters, badges, and banners.",
        },
        {
            "id": "jetbrains-mono",
            "name": "JetBrains Mono",
            "display_name": "JetBrains Mono",
            "aliases": ["jetbrainsmono", "jbmono"],
            "category": "mono",
            "scripts": ["Latin"],
            "license": "OFL-1.1",
            "variable": True,
            "axes": ["wght"],
            "filename": "JetBrainsMono[wght].ttf",
            "size_bytes": 187208,
            "approx_size_mb": 0.18,
            "repo_url": "https://github.com/google/fonts/tree/main/ofl/jetbrainsmono",
            "download_url": "https://raw.githubusercontent.com/google/fonts/main/ofl/jetbrainsmono/JetBrainsMono%5Bwght%5D.ttf",
            "notes": "Clean technical monospace variable font for specs, watermarks, and code overlays.",
        },
    ],
}

COMMON_CJK_PATTERNS = (
    "yahei", "msyh", "simhei", "simsun", "nsimsun", "kaiti", "fangsong", "dengxian",
    "pingfang", "hiragino", "heiti", "songti", "stheit", "stsong", "stkaiti",
    "noto sans cjk", "noto serif cjk", "noto sans sc", "noto serif sc",
    "source han", "思源", "微软雅黑", "黑体", "宋体", "楷体", "仿宋", "等线",
    "zcool", "ma shan", "wenquanyi", "wqy", "sarasa", "lxgw", "yu gothic", "meiryo",
    "malgun", "mingliu", "jhenghei",
)

PREFERRED_SYSTEM_CJK_STEMS = (
    "sourcehanserif", "sourcehansans", "notoserifsc", "notosanssc",
    "msyh", "msyhbd", "stxinwei", "stxingkai", "sthupo", "stzhongsong",
    "deng", "simhei", "simsun", "simkai", "simfang",
    "pingfang", "hiragino", "stheiti", "stsong", "notosanscjk", "notoserifcjk",
    "wqy-zenhei", "wqy-microhei",
)

PREFERRED_SYSTEM_LATIN_STEMS = (
    "segoeui", "arial", "calibri", "georgia", "consola", "verdana", "tahoma",
    "helvetica", "sfpro", "avenir", "dejavusans", "liberationsans", "ubuntu",
)


def _normalize(text: str) -> str:
    return "".join(ch.lower() for ch in text if ch.isalnum() or ord(ch) > 127)


def load_catalog() -> dict[str, Any]:
    """Load the curated open-source font catalog from references JSON (with builtin fallback)."""
    ref_path = Path(__file__).resolve().parent.parent / "references" / "open-source-fonts.json"
    if ref_path.is_file():
        return json.loads(ref_path.read_text(encoding="utf-8"))
    return json.loads(json.dumps(BUILTIN_CATALOG))


def is_valid_font_bytes(header: bytes) -> bool:
    return len(header) >= 4 and header[:4] in VALID_FONT_MAGICS


def _inspect_sfnt_file(path: Path) -> dict[str, Any] | None:
    """Validate SFNT/TTC table directory bounds and extract family, style, CJK, and fvar info."""
    try:
        file_size = path.stat().st_size
        if file_size < 1024:
            return None
        with path.open("rb") as f:
            head = f.read(12)
            if len(head) < 12:
                return None
            tag = head[:4]
            if tag == b"ttcf":
                _, _, num_fonts = struct.unpack(">4sII", head)
                if num_fonts < 1 or num_fonts > 512:
                    return None
                offset_bytes = f.read(4)
                if len(offset_bytes) < 4:
                    return None
                sfnt_offset = struct.unpack(">I", offset_bytes)[0]
                if sfnt_offset + 12 > file_size:
                    return None
                f.seek(sfnt_offset)
                sfnt_head = f.read(12)
                if len(sfnt_head) < 12 or sfnt_head[:4] not in (b"\x00\x01\x00\x00", b"OTTO", b"true"):
                    return None
                num_tables = struct.unpack(">H", sfnt_head[4:6])[0]
            elif tag in (b"\x00\x01\x00\x00", b"OTTO", b"true"):
                num_tables = struct.unpack(">H", head[4:6])[0]
            else:
                return None

            if num_tables < 4 or num_tables > 256:
                return None
            entries = f.read(16 * num_tables)
            if len(entries) < 16 * num_tables:
                return None

            tables: dict[bytes, tuple[int, int]] = {}
            for i in range(0, len(entries), 16):
                t_tag, _, t_off, t_len = struct.unpack(">4sIII", entries[i : i + 16])
                if t_off + t_len > file_size:
                    return None
                tables[t_tag] = (t_off, t_len)

            # Minimal required tables for a usable OpenType/TrueType font.
            if not {b"head", b"name", b"cmap"}.issubset(tables.keys()):
                return None

            cjk_codepage = False
            if b"OS/2" in tables:
                os2_offset, os2_length = tables[b"OS/2"]
                if os2_length >= 86:
                    f.seek(os2_offset + 78)
                    cp_bytes = f.read(8)
                    if len(cp_bytes) == 8:
                        ul_cp1, _ = struct.unpack(">II", cp_bytes)
                        cjk_codepage = bool(ul_cp1 & ((1 << 17) | (1 << 18) | (1 << 19) | (1 << 20)))

            family = subfamily = None
            name_offset, name_length = tables[b"name"]
            if name_length >= 6:
                f.seek(name_offset)
                name_blob = f.read(min(name_length, 65536))
                if len(name_blob) >= 6:
                    _, count, str_offset = struct.unpack(">HHH", name_blob[:6])
                    best: dict[int, tuple[int, str]] = {}
                    for i in range(min(count, 256)):
                        rec_start = 6 + i * 12
                        if rec_start + 12 > len(name_blob):
                            break
                        plat_id, enc_id, lang_id, name_id, length, offset = struct.unpack(
                            ">HHHHHH", name_blob[rec_start : rec_start + 12]
                        )
                        if name_id not in (1, 2, 16, 17):
                            continue
                        raw_start = str_offset + offset
                        raw_end = raw_start + length
                        if raw_end > len(name_blob):
                            continue
                        raw = name_blob[raw_start:raw_end]
                        if plat_id == 3 or (plat_id == 0):
                            try:
                                text = raw.decode("utf-16-be").strip("\x00 ").strip()
                            except UnicodeDecodeError:
                                continue
                            prio = 3 if (plat_id == 3 and lang_id == 0x0409) else 2
                        elif plat_id == 1 and enc_id == 0:
                            text = raw.decode("latin-1", errors="ignore").strip("\x00 ").strip()
                            prio = 1
                        else:
                            continue
                        if text and (name_id not in best or prio > best[name_id][0]):
                            best[name_id] = (prio, text)
                    family = (best.get(16) or best.get(1) or (0, None))[1]
                    subfamily = (best.get(17) or best.get(2) or (0, None))[1]
            return {
                "family": family,
                "style": subfamily,
                "cjk_codepage": cjk_codepage,
                "is_variable": b"fvar" in tables,
            }
    except OSError:
        return None


def is_valid_font_file(path: Path, *, verify_freetype: bool = False) -> bool:
    if not path.is_file():
        return False
    info = _inspect_sfnt_file(path)
    if info is None:
        return False
    if verify_freetype:
        try:
            from PIL import ImageFont
        except ImportError:
            return True
        try:
            font = ImageFont.truetype(str(path), size=16)
            font.getmetrics()
        except (OSError, ValueError):
            return False
    return True


def get_open_source_font_dir(custom_dir: str | Path | None = None) -> Path:
    """Return user-level directory where downloaded open-source fonts are stored."""
    if custom_dir is not None and str(custom_dir).strip():
        return Path(custom_dir).expanduser().resolve()
    env_dir = os.environ.get("IMAGE_COMPOSE_FONT_DIR")
    if env_dir and env_dir.strip():
        return Path(env_dir).expanduser().resolve()
    system = platform.system()
    if system == "Windows":
        local_app = os.environ.get("LOCALAPPDATA")
        base = Path(local_app) if local_app else Path.home() / "AppData" / "Local"
        return (base / "image-compose-cli" / "fonts").resolve()
    if system == "Darwin":
        return (Path.home() / "Library" / "Fonts" / "image-compose-cli").resolve()
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data) if xdg_data else Path.home() / ".local" / "share"
    return (base / "fonts" / "image-compose-cli").resolve()


def get_system_font_dirs() -> list[Path]:
    """Return standard platform system font directories that currently exist."""
    system = platform.system()
    candidates: list[Path] = []
    if system == "Windows":
        windir = os.environ.get("WINDIR", r"C:\Windows")
        candidates.append(Path(windir) / "Fonts")
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            candidates.append(Path(local_app) / "Microsoft" / "Windows" / "Fonts")
    elif system == "Darwin":
        candidates.extend([
            Path("/System/Library/Fonts"),
            Path("/Library/Fonts"),
            Path.home() / "Library" / "Fonts",
        ])
    else:
        candidates.extend([
            Path("/usr/share/fonts"),
            Path("/usr/local/share/fonts"),
            Path.home() / ".local" / "share" / "fonts",
            Path.home() / ".fonts",
        ])
    seen: set[Path] = set()
    existing: list[Path] = []
    for directory in candidates:
        try:
            resolved = directory.resolve()
        except OSError:
            continue
        if resolved.is_dir() and resolved not in seen:
            seen.add(resolved)
            existing.append(resolved)
    return existing


def _read_sfnt_names(path: Path) -> tuple[str | None, str | None, bool, bool]:
    """Fast pure-Python reader for TTF/OTF/TTC family, subfamily, CJK hint, and variable-font flag."""
    info = _inspect_sfnt_file(path)
    if info is None:
        return None, None, False, False
    return info["family"], info["style"], info["cjk_codepage"], info["is_variable"]


def _looks_cjk(name: str, stem: str, codepage_cjk: bool) -> bool:
    if codepage_cjk:
        return True
    combined = f"{name} {stem}".lower()
    return any(pat in combined for pat in COMMON_CJK_PATTERNS)


def discover_fonts_in_dirs(
    dirs: list[Path],
    *,
    source: str,
    search: str | None = None,
) -> list[dict[str, Any]]:
    """Scan directories recursively for TTF/OTF/TTC fonts and extract metadata."""
    needle = search.lower().strip() if search else None
    results: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    for root in dirs:
        if not root.is_dir():
            continue
        for dirpath, _, filenames in os.walk(root):
            for fname in sorted(filenames):
                if not fname.lower().endswith(FONT_EXTENSIONS):
                    continue
                path = Path(dirpath) / fname
                try:
                    resolved = path.resolve()
                except OSError:
                    continue
                if resolved in seen_paths:
                    continue
                info = _inspect_sfnt_file(resolved)
                if info is None:
                    continue
                seen_paths.add(resolved)
                family_name = info["family"] or resolved.stem
                style_name = info["style"] or "Regular"
                is_cjk = _looks_cjk(family_name, resolved.stem, info["cjk_codepage"])
                if needle:
                    haystack = f"{family_name} {style_name} {resolved.name}".lower()
                    if needle not in haystack:
                        continue
                results.append({
                    "family": family_name,
                    "style": style_name,
                    "filename": resolved.name,
                    "path": str(resolved),
                    "source": source,
                    "cjk_capable": is_cjk,
                    "is_variable": info["is_variable"],
                })
    results.sort(key=lambda item: (item["family"].lower(), item["style"].lower(), item["filename"].lower()))
    return results


def parse_weight(weight: int | str | None) -> int | None:
    if weight is None:
        return None
    if isinstance(weight, bool):
        raise ValueError("weight must be an integer (100-900) or weight name")
    if isinstance(weight, int):
        if not 100 <= weight <= 900:
            raise ValueError(f"weight must be within [100, 900], got {weight}")
        return weight
    stripped = str(weight).strip().lower()
    if stripped.startswith(("+", "-")) or stripped.isdigit():
        try:
            val = int(stripped)
        except ValueError as exc:
            raise ValueError(f"Invalid font weight '{weight}'; use 100-900 or thin/light/regular/medium/semibold/bold/black") from exc
        if not 100 <= val <= 900:
            raise ValueError(f"weight must be within [100, 900], got {val}")
        return val
    alias_key = stripped.replace("-", "").replace("_", "").replace(" ", "")
    if alias_key in WEIGHT_ALIASES:
        return WEIGHT_ALIASES[alias_key]
    raise ValueError(f"Invalid font weight '{weight}'; use 100-900 or thin/light/regular/medium/semibold/bold/black")


def _style_weight_score(style: str, filename: str, target_weight: int) -> int:
    combined = f"{style} {filename}".lower()
    inferred = 400
    for key, w in (
        ("thin", 100), ("hairline", 100),
        ("extralight", 200), ("ultralight", 200),
        ("light", 300),
        ("medium", 500),
        ("semibold", 600), ("demibold", 600),
        ("extrabold", 800), ("ultrabold", 800),
        ("black", 900), ("heavy", 900),
        ("bold", 700), ("bd", 700),
    ):
        if key in combined:
            inferred = w
            break
    italic_penalty = 50 if ("italic" in combined or "oblique" in combined) else 0
    return abs(inferred - target_weight) + italic_penalty


def has_cjk_chars(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if (0x4E00 <= code <= 0x9FFF) or (0x3400 <= code <= 0x4DBF) or (0x3000 <= code <= 0x30FF) or (0xAC00 <= code <= 0xD7AF):
            return True
    return False


def _validate_http_url(url: str, label: str = "URL") -> str:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"{label} must use http:// or https:// with a valid host, got {url!r}")
    return url


def _redact_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    netloc = parsed.hostname or ""
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))


def apply_mirror_url(url: str, mirror: str | None) -> str:
    """Transform an official GitHub download URL using an optional user-supplied http(s) mirror."""
    _validate_http_url(url, "download URL")
    if not mirror or not mirror.strip():
        return url
    m = mirror.strip()
    if "{url}" in m and "{path}" in m:
        raise ValueError("Mirror template cannot contain both {url} and {path}")
    if "{url}" in m:
        result = m.replace("{url}", url)
    elif "{path}" in m:
        raw_prefix = "https://raw.githubusercontent.com/"
        if not url.startswith(raw_prefix):
            raise ValueError(f"Mirror template with {{path}} only supports raw.githubusercontent.com URLs: {url}")
        result = m.replace("{path}", url[len(raw_prefix) :])
    else:
        result = m.rstrip("/") + "/" + url
    return _validate_http_url(result, "mirror URL")


def _base_stem_key(filename: str) -> str:
    stem = Path(filename).stem
    stripped = _STYLE_SUFFIX_RE.sub("", stem).strip(" -_")
    return _normalize(stripped or stem)


def _catalog_entry_keys(entry: dict[str, Any]) -> set[str]:
    keys = {_normalize(entry["id"]), _normalize(entry["name"])}
    keys.update(_normalize(a) for a in entry.get("aliases", []))
    return keys


def _match_catalog_entry_in_system(
    entry: dict[str, Any],
    system_fonts: list[dict[str, Any]],
    *,
    desired_weight: int | None = None,
) -> dict[str, Any] | None:
    keys = _catalog_entry_keys(entry)
    matches = [
        sf for sf in system_fonts
        if _normalize(sf["family"]) in keys or _base_stem_key(sf["filename"]) in keys
    ]
    if not matches:
        return None
    w = desired_weight if desired_weight is not None else 400
    prefer_var = bool(entry.get("variable")) and (desired_weight is not None or any(m.get("is_variable") for m in matches))
    matches.sort(
        key=lambda sf: (
            0 if (prefer_var and sf.get("is_variable")) else 1,
            _style_weight_score(sf["style"], sf["filename"], w),
        )
    )
    return matches[0]


def _install_script_path() -> str:
    return str(Path(__file__).resolve())


def build_font_check_report(
    *,
    lang: str = "all",
    font_dir: str | Path | None = None,
    search: str | None = None,
    include_all_system: bool = False,
) -> dict[str, Any]:
    """Inspect system fonts and curated open-source font installation status."""
    if lang not in ("all", "zh", "en"):
        raise ValueError(f"lang must be one of ('all', 'zh', 'en'), got {lang!r}")
    catalog = load_catalog()
    os_dir = get_open_source_font_dir(font_dir)
    sys_dirs = get_system_font_dirs()
    all_system_fonts = discover_fonts_in_dirs(sys_dirs, source="system")
    if search:
        needle_sys = search.lower().strip()
        filtered_system_fonts = [
            f for f in all_system_fonts
            if needle_sys in f"{f['family']} {f['style']} {f['filename']}".lower()
        ]
    else:
        filtered_system_fonts = all_system_fonts

    # Deduplicate representative system families, preferring Regular style over Bold/Italic.
    sys_cjk_map: dict[str, tuple[int, dict[str, Any]]] = {}
    sys_latin_map: dict[str, tuple[int, dict[str, Any]]] = {}
    for item in filtered_system_fonts:
        key = item["family"].lower()
        score = _style_weight_score(item["style"], item["filename"], 400)
        entry = {"family": item["family"], "style": item["style"], "path": item["path"]}
        target_map = sys_cjk_map if item["cjk_capable"] else sys_latin_map
        if key not in target_map or score < target_map[key][0]:
            target_map[key] = (score, entry)
    sys_cjk_families = [v[1] for v in sys_cjk_map.values()]
    sys_latin_families = [v[1] for v in sys_latin_map.values()]

    # Prioritize widely recognized readable system fonts at the top of summaries.
    def _rank_summary(entries: list[dict[str, Any]], preferred: tuple[str, ...]) -> list[dict[str, Any]]:
        def score(entry: dict[str, Any]) -> tuple[int, str]:
            stem = Path(entry["path"]).stem.lower()
            fam = entry["family"].lower()
            for idx, pat in enumerate(preferred):
                if pat in stem or pat in fam:
                    return (idx, fam)
            return (len(preferred) + 1, fam)
        return sorted(entries, key=score)

    sys_cjk_ranked = _rank_summary(sys_cjk_families, PREFERRED_SYSTEM_CJK_STEMS)
    sys_latin_ranked = _rank_summary(sys_latin_families, PREFERRED_SYSTEM_LATIN_STEMS)

    os_status_list: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for entry in catalog["fonts"]:
        scripts = entry.get("scripts", [])
        local_path = os_dir / entry["filename"]
        managed_info = _inspect_sfnt_file(local_path) if local_path.is_file() else None
        managed_ok = managed_info is not None
        sys_match = None if managed_ok else _match_catalog_entry_in_system(entry, all_system_fonts)
        installed = managed_ok or (sys_match is not None)
        installed_source = "managed_dir" if managed_ok else ("system" if sys_match is not None else None)
        installed_path = str(local_path) if managed_ok else (sys_match["path"] if sys_match is not None else None)
        installed_is_variable = (
            bool(managed_info["is_variable"]) if managed_ok
            else (bool(sys_match.get("is_variable")) if sys_match is not None else False)
        )
        item = {
            "id": entry["id"],
            "name": entry["name"],
            "display_name": entry.get("display_name", entry["name"]),
            "category": entry["category"],
            "scripts": scripts,
            "license": entry["license"],
            "variable": entry["variable"],
            "axes": entry.get("axes", []),
            "approx_size_mb": entry["approx_size_mb"],
            "size_bytes": entry["size_bytes"],
            "installed": installed,
            "installed_source": installed_source,
            "installed_path": installed_path,
            "installed_is_variable": installed_is_variable,
            "repo_url": entry["repo_url"],
            "download_url": entry["download_url"],
            "notes": entry.get("notes", ""),
        }
        by_id[entry["id"]] = item
        if lang == "all":
            os_status_list.append(item)
        elif lang == "zh" and any(s.startswith("CJK") for s in scripts):
            os_status_list.append(item)
        elif lang == "en" and "Latin" in scripts and not any(s.startswith("CJK") for s in scripts):
            os_status_list.append(item)

    if search:
        needle = search.lower().strip()
        os_status_list = [
            f for f in os_status_list
            if needle in f["id"].lower() or needle in f["name"].lower() or needle in f["display_name"].lower()
            or needle in f["category"].lower()
        ]

    # Compute preset summaries (total size and remaining size to download).
    preset_summary: dict[str, Any] = {}
    for pid, pinfo in catalog.get("presets", {}).items():
        fids = pinfo["fonts"]
        total_mb = round(sum(by_id[fid]["approx_size_mb"] for fid in fids if fid in by_id), 2)
        missing = [fid for fid in fids if fid in by_id and not by_id[fid]["installed"]]
        missing_mb = round(sum(by_id[fid]["approx_size_mb"] for fid in missing), 2)
        preset_summary[pid] = {
            "label": pinfo["label"],
            "description": pinfo["description"],
            "fonts": fids,
            "total_size_mb": total_mb,
            "missing_fonts": missing,
            "missing_size_mb": missing_mb,
            "fully_installed": len(missing) == 0,
        }

    recommended_preset = "en" if lang == "en" else "quick"
    missing_recommended = preset_summary.get(recommended_preset, {}).get("missing_fonts", [])
    script_path = _install_script_path()

    report: dict[str, Any] = {
        "status": "ok",
        "command": "fonts check",
        "lang": lang,
        "platform": platform.system(),
        "open_source_font_dir": str(os_dir),
        "system_font_dirs": [str(d) for d in sys_dirs],
        "source_repo": catalog["source_repo"],
        "cjk_release_repo": catalog.get("cjk_release_repo"),
        "install_script": script_path,
        "system_fonts_summary": {
            "total_files": len(filtered_system_fonts),
            "cjk_family_count": len(sys_cjk_ranked),
            "latin_family_count": len(sys_latin_ranked),
            "cjk_highlights": sys_cjk_ranked[:12],
            "latin_highlights": sys_latin_ranked[:12],
        },
        "open_source_fonts": os_status_list,
        "open_source_installed_count": sum(1 for f in by_id.values() if f["installed"]),
        "open_source_total_count": len(by_id),
        "presets": preset_summary,
        "recommended_preset": recommended_preset,
        "missing_recommended": missing_recommended,
        "install_commands": {
            "direct_preset": f'python "{script_path}" --preset {recommended_preset}',
            "mirror_preset": f'python "{script_path}" --preset {recommended_preset} --mirror <MIRROR_PREFIX_OR_TEMPLATE>',
            "direct_selected": f'python "{script_path}" --install <font-id-1> <font-id-2>',
            "cli_equivalent": f"image-compose fonts install --preset {recommended_preset}",
        },
        "agent_guidance": (
            "Before downloading any open-source font, present the detected local system fonts and the "
            "open-source font catalog (with GitHub links, sizes, and preset options) to the user. "
            "Ask explicitly: (1) whether to use an existing local system font or install open-source fonts "
            "(and which preset/IDs), and (2) whether to download directly from GitHub or use a custom "
            "--mirror prefix / proxy. Never silently download fonts without user confirmation."
        ),
    }
    if include_all_system or search:
        report["system_fonts"] = filtered_system_fonts
    return report


def _validate_downloaded_font(part_path: Path, entry: dict[str, Any], content_length: int | None) -> int:
    actual_size = part_path.stat().st_size
    if actual_size < 1024:
        raise ValueError(f"Downloaded font file is unexpectedly small ({actual_size} bytes)")
    if content_length is not None and actual_size != content_length:
        raise ValueError(f"Truncated font download: expected {content_length} bytes, got {actual_size}")
    info = _inspect_sfnt_file(part_path)
    if info is None:
        raise ValueError("Downloaded font failed SFNT table structure verification")
    if not is_valid_font_file(part_path, verify_freetype=True):
        raise ValueError("Downloaded font could not be loaded by FreeType")
    if info["family"]:
        fam_norm = _normalize(info["family"])
        expected_keys = _catalog_entry_keys(entry)
        if fam_norm not in expected_keys and not any(k in fam_norm or fam_norm in k for k in expected_keys if len(k) >= 4):
            raise ValueError(
                f"Downloaded font family '{info['family']}' does not match expected '{entry['name']}'"
            )
    return actual_size


def install_open_source_fonts(
    *,
    font_ids: list[str] | None = None,
    preset: str | None = None,
    font_dir: str | Path | None = None,
    mirror: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    timeout: float = 45.0,
    register_user_fonts: bool = False,
) -> dict[str, Any]:
    """Download selected curated open-source fonts from GitHub (or mirror) into user font dir."""
    catalog = load_catalog()
    by_id = {entry["id"]: entry for entry in catalog["fonts"]}
    presets = catalog.get("presets", {})

    selected_ids: list[str] = []
    if preset:
        if preset not in presets:
            raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(presets.keys())}")
        selected_ids.extend(presets[preset]["fonts"])
    if font_ids:
        for fid in font_ids:
            if fid not in by_id:
                raise ValueError(f"Unknown open-source font id {fid!r}; available: {sorted(by_id.keys())}")
            if fid not in selected_ids:
                selected_ids.append(fid)
    if not selected_ids:
        raise ValueError("Specify at least one font via --install <id...> or --preset <quick|en|zh-light|all>")

    target_dir = get_open_source_font_dir(font_dir)
    if not dry_run:
        target_dir.mkdir(parents=True, exist_ok=True)
    all_system_fonts = [] if force else discover_fonts_in_dirs(get_system_font_dirs(), source="system")

    installed: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    planned: list[dict[str, Any]] = []

    for fid in selected_ids:
        entry = by_id[fid]
        dest = target_dir / entry["filename"]
        official_url = entry["download_url"]
        effective_url = apply_mirror_url(official_url, mirror)
        safe_url = _redact_url(effective_url)

        if not force and is_valid_font_file(dest, verify_freetype=True):
            skipped.append({
                "id": fid,
                "name": entry["name"],
                "path": str(dest),
                "reason": "already_installed",
            })
            continue
        if not force:
            sys_match = _match_catalog_entry_in_system(entry, all_system_fonts)
            if sys_match is not None and (not entry.get("variable") or sys_match.get("is_variable")):
                skipped.append({
                    "id": fid,
                    "name": entry["name"],
                    "path": sys_match["path"],
                    "reason": "already_installed_in_system",
                })
                continue

        if dry_run:
            planned.append({
                "id": fid,
                "name": entry["name"],
                "approx_size_mb": entry["approx_size_mb"],
                "official_url": official_url,
                "effective_url": safe_url,
                "target_path": str(dest),
            })
            continue

        part_path: Path | None = None
        try:
            req = urllib.request.Request(
                effective_url,
                headers={"User-Agent": "image-compose-cli-font-installer/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                final_url = getattr(resp, "geturl", lambda: effective_url)()
                if final_url:
                    _validate_http_url(final_url, "redirected URL")
                status_code = getattr(resp, "status", 200)
                if status_code and int(status_code) >= 400:
                    raise OSError(f"HTTP {status_code}")
                cl_hdr = getattr(resp, "headers", None)
                content_length: int | None = None
                if cl_hdr is not None:
                    raw_cl = cl_hdr.get("Content-Length")
                    if raw_cl is not None:
                        content_length = int(raw_cl)
                        if content_length > MAX_FONT_DOWNLOAD_BYTES:
                            raise ValueError(f"Remote font exceeds maximum size limit ({content_length} bytes)")
                first_chunk = resp.read(65536)
                if not is_valid_font_bytes(first_chunk[:4]):
                    raise ValueError(
                        "Downloaded response is not a valid TTF/OTF/TTC font file "
                        "(check mirror URL or network interception)"
                    )
                bytes_written = 0
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=target_dir,
                    prefix=f".{entry['id']}-",
                    suffix=".part",
                    delete=False,
                ) as out_f:
                    part_path = Path(out_f.name)
                    out_f.write(first_chunk)
                    bytes_written += len(first_chunk)
                    while True:
                        chunk = resp.read(1 << 17)
                        if not chunk:
                            break
                        bytes_written += len(chunk)
                        if bytes_written > MAX_FONT_DOWNLOAD_BYTES:
                            raise ValueError(f"Download exceeded maximum size limit ({MAX_FONT_DOWNLOAD_BYTES} bytes)")
                        out_f.write(chunk)
            _validate_downloaded_font(part_path, entry, content_length)
            os.replace(part_path, dest)
            part_path = None
            extra_registered = None
            if register_user_fonts and platform.system() == "Windows":
                local_app = os.environ.get("LOCALAPPDATA")
                if local_app:
                    win_user_fonts = Path(local_app) / "Microsoft" / "Windows" / "Fonts"
                    if win_user_fonts.is_dir():
                        copy_target = win_user_fonts / entry["filename"]
                        shutil.copy2(dest, copy_target)
                        extra_registered = str(copy_target)
            installed.append({
                "id": fid,
                "name": entry["name"],
                "path": str(dest),
                "bytes": bytes_written,
                "url": safe_url,
                "registered_copy": extra_registered,
            })
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            ValueError,
        ) as exc:
            failed.append({
                "id": fid,
                "name": entry["name"],
                "error": str(exc),
                "official_url": official_url,
                "repo_url": entry["repo_url"],
                "attempted_url": safe_url,
                "target_path": str(dest),
            })
        finally:
            if part_path is not None:
                try:
                    part_path.unlink(missing_ok=True)
                except OSError:
                    pass

    if dry_run:
        status = "dry_run"
    elif not failed:
        status = "ok"
    elif installed or skipped:
        status = "partial_error"
    else:
        status = "error"

    report: dict[str, Any] = {
        "status": status,
        "command": "fonts install",
        "target_dir": str(target_dir),
        "mirror_used": _redact_url(mirror) if (mirror and "://" in mirror) else (mirror or None),
        "installed": installed,
        "skipped": skipped,
        "failed": failed,
    }
    if dry_run:
        report["planned"] = planned
        report["planned_total_mb"] = round(sum(p["approx_size_mb"] for p in planned), 2)
    if failed:
        failed_ids = " ".join(item["id"] for item in failed)
        script_path = _install_script_path()
        report["suggest_mirror"] = True
        report["network_failure_hint"] = (
            "One or more fonts failed to download. Ask the user whether to retry using a GitHub mirror "
            "(--mirror <prefix-or-template>), configure HTTP_PROXY/HTTPS_PROXY, manually download the "
            "official_url into target_dir, or fall back to an existing local system font."
        )
        report["retry_with_mirror_command"] = (
            f'python "{script_path}" --install {failed_ids} --mirror <MIRROR_PREFIX_OR_TEMPLATE>'
        )
    return report


def resolve_font_spec(
    font_spec: str | None,
    *,
    weight: int | str | None = None,
    text: str = "",
    font_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve a font path, open-source ID, or system family name into a concrete font file."""
    target_weight = parse_weight(weight)
    catalog = load_catalog()
    os_dir = get_open_source_font_dir(font_dir)

    # 1. Explicit file path.
    if font_spec:
        if not isinstance(font_spec, (str, Path)):
            raise ValueError("font must be a string path, open-source ID, or family name")
        font_spec = str(font_spec)
        candidate = Path(font_spec).expanduser()
        if candidate.is_file():
            if not is_valid_font_file(candidate):
                raise ValueError(f"Font file is not a valid TTF/OTF/TTC font: {candidate}")
            family, style, cp_cjk, is_var = _read_sfnt_names(candidate)
            return {
                "path": str(candidate.resolve()),
                "family": family or candidate.stem,
                "style": style or "Regular",
                "source": "explicit_path",
                "requested": font_spec,
                "weight": target_weight,
                "is_variable": is_var,
                "cjk_capable": _looks_cjk(family or "", candidate.stem, cp_cjk),
            }
        # If it looks like a path with separators or font extension, fail clearly.
        if any(sep in font_spec for sep in ("/", "\\")) or font_spec.lower().endswith(FONT_EXTENSIONS):
            raise ValueError(f"Font file not found: {font_spec}")

    # 2. Match curated open-source font catalog by id / name / alias (managed dir first, then system fonts).
    sys_fonts_cache: list[dict[str, Any]] | None = None
    if font_spec:
        norm_req = _normalize(font_spec)
        for entry in catalog["fonts"]:
            keys = _catalog_entry_keys(entry)
            if norm_req in keys:
                local_path = os_dir / entry["filename"]
                if is_valid_font_file(local_path):
                    _, _, _, is_var = _read_sfnt_names(local_path)
                    return {
                        "path": str(local_path.resolve()),
                        "family": entry["name"],
                        "style": "Variable" if is_var else "Regular",
                        "source": "open_source_catalog",
                        "font_id": entry["id"],
                        "requested": font_spec,
                        "weight": target_weight,
                        "is_variable": is_var,
                        "cjk_capable": any(s.startswith("CJK") for s in entry.get("scripts", [])),
                    }
                sys_fonts_cache = discover_fonts_in_dirs(get_system_font_dirs(), source="system")
                chosen = _match_catalog_entry_in_system(entry, sys_fonts_cache, desired_weight=target_weight)
                if chosen is not None:
                    return {
                        **chosen,
                        "source": "system_matching_catalog",
                        "font_id": entry["id"],
                        "requested": font_spec,
                        "weight": target_weight,
                    }
                script_path = _install_script_path()
                raise ValueError(
                    f"Open-source font '{entry['display_name']}' (id={entry['id']}, ~{entry['approx_size_mb']} MB) "
                    f"is not installed yet. Ask the user before downloading. "
                    f"Official link: {entry['download_url']} | "
                    f"Install command: python \"{script_path}\" --install {entry['id']} "
                    f"(add --mirror <prefix> if GitHub is slow)"
                )

    # 3. Search installed open-source directory first, then system font directories.
    os_fonts = discover_fonts_in_dirs([os_dir], source="open_source")
    sys_fonts = sys_fonts_cache if sys_fonts_cache is not None else discover_fonts_in_dirs(get_system_font_dirs(), source="system")
    all_fonts = os_fonts + sys_fonts

    if font_spec:
        norm_req = _normalize(font_spec)
        exact = [
            f for f in all_fonts
            if _normalize(f["family"]) == norm_req or _normalize(Path(f["filename"]).stem) == norm_req
        ]
        matches = exact or [
            f for f in all_fonts
            if norm_req in _normalize(f["family"]) or norm_req in _normalize(Path(f["filename"]).stem)
        ]
        if matches:
            desired_w = target_weight if target_weight is not None else 400
            matches.sort(
                key=lambda f: (
                    0 if f["source"] == "open_source" else 1,
                    _style_weight_score(f["style"], f["filename"], desired_w),
                    len(f["family"]),
                )
            )
            chosen = matches[0]
            return {
                **chosen,
                "requested": font_spec,
                "weight": target_weight,
            }
        raise ValueError(
            f"Font '{font_spec}' was not found in installed open-source fonts ({os_dir}) or system fonts. "
            "Run 'image-compose fonts check' to inspect available local and open-source fonts."
        )

    # 4. Auto-select when font_spec is omitted.
    need_cjk = has_cjk_chars(text)
    desired_w = target_weight if target_weight is not None else 400
    if need_cjk:
        for pref_id in ("noto-sans-sc", "noto-serif-sc", "zcool-xiaowei", "ma-shan-zheng"):
            entry = next((e for e in catalog["fonts"] if e["id"] == pref_id), None)
            if entry:
                local_path = os_dir / entry["filename"]
                if is_valid_font_file(local_path):
                    return {
                        "path": str(local_path.resolve()),
                        "family": entry["name"],
                        "style": "Variable" if entry["variable"] else "Regular",
                        "source": "open_source_auto",
                        "font_id": entry["id"],
                        "requested": None,
                        "weight": target_weight,
                        "cjk_capable": True,
                    }
        cjk_sys = [f for f in sys_fonts if f["cjk_capable"]]
        if cjk_sys:
            def _cjk_rank(item: dict[str, Any]) -> tuple[int, int]:
                stem = Path(item["filename"]).stem.lower()
                pref_idx = len(PREFERRED_SYSTEM_CJK_STEMS)
                for idx, pat in enumerate(PREFERRED_SYSTEM_CJK_STEMS):
                    if pat in stem:
                        pref_idx = idx
                        break
                return (pref_idx, _style_weight_score(item["style"], item["filename"], desired_w))
            cjk_sys.sort(key=_cjk_rank)
            return {**cjk_sys[0], "source": "system_auto", "requested": None, "weight": target_weight}
        raise ValueError(
            "Text contains CJK characters, but no CJK-capable local or open-source font was found. "
            "Run 'image-compose fonts check --lang zh' and ask the user whether to install Noto Sans SC."
        )

    # Latin auto-select.
    for pref_id in ("inter", "roboto", "montserrat", "noto-sans-sc"):
        entry = next((e for e in catalog["fonts"] if e["id"] == pref_id), None)
        if entry:
            local_path = os_dir / entry["filename"]
            if is_valid_font_file(local_path):
                return {
                    "path": str(local_path.resolve()),
                    "family": entry["name"],
                    "style": "Variable" if entry["variable"] else "Regular",
                    "source": "open_source_auto",
                    "font_id": entry["id"],
                    "requested": None,
                    "weight": target_weight,
                    "cjk_capable": any(s.startswith("CJK") for s in entry.get("scripts", [])),
                }
    if sys_fonts:
        def _latin_rank(item: dict[str, Any]) -> tuple[int, int]:
            stem = Path(item["filename"]).stem.lower()
            pref_idx = len(PREFERRED_SYSTEM_LATIN_STEMS)
            for idx, pat in enumerate(PREFERRED_SYSTEM_LATIN_STEMS):
                if pat in stem:
                    pref_idx = idx
                    break
            return (pref_idx, _style_weight_score(item["style"], item["filename"], desired_w))
        sys_fonts.sort(key=_latin_rank)
        return {**sys_fonts[0], "source": "system_auto", "requested": None, "weight": target_weight}
    raise ValueError(
        "No usable system or open-source fonts were found. "
        "Run 'image-compose fonts check' to install curated open-source fonts."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check local/open-source fonts and optionally download curated Google Fonts from GitHub.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Inspect local system fonts and open-source font status")
    mode.add_argument("--list", action="store_true", help="List curated open-source fonts, sizes, and GitHub links")
    mode.add_argument("--preset", choices=("quick", "en", "zh-light", "all"),
                      help="Install a curated open-source font preset")
    mode.add_argument("--install", nargs="+", metavar="FONT_ID",
                      help="Install one or more specific open-source font IDs")
    parser.add_argument("--lang", choices=("all", "zh", "en"), default="all",
                        help="Language filter for --check / --list (default: all)")
    parser.add_argument("--search", help="Substring filter for font names")
    parser.add_argument("--all-system", action="store_true",
                        help="Include full system font list in --check output")
    parser.add_argument("--dir", dest="font_dir", help="Custom open-source font directory (default: user app dir)")
    parser.add_argument("--mirror", help="Optional mirror prefix or template containing {url} or {path}")
    parser.add_argument("--force", action="store_true", help="Re-download even if already installed")
    parser.add_argument("--dry-run", action="store_true", help="Show planned downloads and URLs without downloading")
    parser.add_argument("--timeout", type=float, default=45.0, help="Per-file network timeout in seconds (default: 45)")
    parser.add_argument("--register-user-fonts", action="store_true",
                        help="On Windows, also copy installed fonts into the user Windows Fonts folder")
    return parser


def emit_json(report: dict[str, Any], stream: Any = None) -> None:
    """Print JSON safely even when stdout uses a narrow legacy Windows encoding (e.g. cp1252)."""
    out = sys.stdout if stream is None else stream
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    enc = getattr(out, "encoding", None) or "utf-8"
    try:
        text.encode(enc)
    except (UnicodeEncodeError, LookupError):
        text = json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False)
    print(text, file=out)


def main(argv: list[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
        if args.check:
            report = build_font_check_report(
                lang=args.lang,
                font_dir=args.font_dir,
                search=args.search,
                include_all_system=args.all_system,
            )
            code = 0
        elif args.list:
            check = build_font_check_report(lang=args.lang, font_dir=args.font_dir, search=args.search)
            report = {
                "status": "ok",
                "command": "fonts list",
                "open_source_font_dir": check["open_source_font_dir"],
                "source_repo": check["source_repo"],
                "cjk_release_repo": check["cjk_release_repo"],
                "presets": check["presets"],
                "open_source_fonts": check["open_source_fonts"],
            }
            code = 0
        else:
            report = install_open_source_fonts(
                font_ids=args.install,
                preset=args.preset,
                font_dir=args.font_dir,
                mirror=args.mirror,
                force=args.force,
                dry_run=args.dry_run,
                timeout=args.timeout,
                register_user_fonts=args.register_user_fonts,
            )
            code = 0 if report["status"] in ("ok", "dry_run") else 1
    except (ValueError, OSError) as exc:
        report, code = {"status": "error", "error": str(exc)}, 1
    emit_json(report)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
