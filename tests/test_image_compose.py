import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills" / "image-compose-cli" / "scripts"
sys.path.insert(0, str(SCRIPTS))
import image_compose as cli


def pixels(path):
    with Image.open(path) as im:
        return np.array(im)


class RenderCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = ROOT / "temp"
        if not cls.scratch.exists():
            cls.scratch.mkdir()
            cls.addClassCleanup(cls.scratch.rmdir)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=self.scratch)
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.base = self.dir / "base.png"
        self.ink = self.dir / "decal.png"
        self.out = self.dir / "out.png"
        self.mask = self.dir / "mask.png"
        self.crop = self.dir / "crop.png"
        Image.new("RGB", (128, 96), (20, 30, 40)).save(self.base)
        Image.new("RGBA", (40, 20), (250, 180, 75, 255)).save(self.ink)
        self.params = dict(original=str(self.base), decal=str(self.ink), out=str(self.out),
                           center=[64, 48], width_px=40, bulge=0, v_bulge=0, ink="normal",
                           opacity=1, highlight_knockout=0, supersample=1)

    def render(self, **kwargs):
        return cli.run_decal(self.params | kwargs, "render")

    def invoke(self, args, code):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            status = cli.main(list(map(str, args)))
        self.assertEqual(status, code, stdout.getvalue())
        return json.loads(stdout.getvalue(), parse_constant=self.fail)

    def recipe(self, options):
        path = self.dir / "recipe.json"
        path.write_text(json.dumps(options), encoding="utf-8")
        return path

    def test_tight_bbox_alignment_on_each_source_edge(self):
        for x, y in [(0, 0), (4, 8), (20, 16)]:
            with self.subTest(offset=(x, y)):
                im = Image.new("RGBA", (60, 36))
                im.paste((255, 255, 255, 255), (x, y, x + 40, y + 20))
                im.save(self.ink)
                r = self.render(width_px=100, mask_out=self.mask)
                self.assertEqual(r["metrics"]["rendered_bbox"], [14, 23, 114, 73])
                self.assertTrue(np.all(pixels(self.mask)[23:73, 14:114] == 255))
                self.assertEqual(r["decal_meta"]["uv_mirror_error"], 0)

    def test_ultratall_aspect(self):
        Image.new("RGBA", (1, 24001), "white").save(self.ink)
        r = self.render(width_px=2)
        self.assertEqual(r["metrics"]["rendered_wh"], [2, 96])

    def test_grazing_front_facing_pixel_survives_inverse_projection(self):
        Image.new("RGBA", (100, 400), "white").save(self.ink)
        kw = dict(w_half=50, h_half=200, bulge=.65, v_bulge=.12, focal_mult=4,
                  yaw_rad=math.radians(35), pitch_rad=math.radians(25), roll_rad=0, cx=0, cy=0)
        x, y, cosine = cli.forward_project(np.float32(.67985), np.float32(-.4), **kw)
        self.assertAlmostEqual(float(cosine), .1083, places=4)
        for ss in (1, 4):
            with self.subTest(supersample=ss):
                r = self.render(roi=[60, 44, 69, 53], center=[64.5-float(x), 48.5-float(y)],
                                width_px=100, yaw=35, pitch=25, bulge=.65, v_bulge=.12,
                                focal_mult=4, supersample=ss, mask_out=self.mask)
                self.assertGreater(pixels(self.mask)[48, 64], 0)
                self.assertEqual(r["metrics"]["full_pixels_changed_outside_alpha"], 0)

    def test_native_flat_sampling_hits_source_pixel_centers(self):
        texture = np.random.default_rng(4).integers(0, 256, (20, 40, 4), dtype=np.uint8)
        texture[..., 3] = 255
        Image.fromarray(texture).save(self.ink)
        self.render()
        np.testing.assert_array_equal(pixels(self.out)[38:58, 44:84], texture[..., :3])

    def test_extreme_aspect_front_facing_coverage(self):
        Image.new("RGB", (640, 450)).save(self.base)
        Image.new("RGBA", (100, 2000), "white").save(self.ink)
        for ss in (1, 4):
            with self.subTest(supersample=ss):
                r = self.render(roi=[620, 420, 640, 450], center=[500.42703247, 500.35760498],
                                width_px=100, yaw=35, pitch=25, roll=30, bulge=.65, v_bulge=.12,
                                focal_mult=4, supersample=ss, mask_out=self.mask)
                self.assertGreater(pixels(self.mask)[433, 626], 0)
                self.assertEqual(r["metrics"]["full_pixels_changed_outside_alpha"], 0)

    def test_validation_before_creating_output(self):
        cases = dict(opacity=[-0.01, 1.1, math.nan], highlight_knockout=[-1, 2],
                     highlight_span=[0], bulge=[-1], focal_mult=[0, 1e6+1], supersample=[0, 1.5, 17],
                     preview_scale=[0, 17], width_px=[0], width_frac=[0], halo_strength=[-1],
                     halo_radius=[-1, 513], emissive_glow=[-1], emissive_glow_radius=[-0.1, 513],
                     occluder_feather=[-1, 513], anchor_index=[-1], yaw=[math.inf],
                     v_bulge=[math.nan], pitch=[math.nan], roll=[math.nan], dx_frac=[math.inf],
                     dy_frac=[math.nan], highlight_offset=[math.inf],
                     center=[[1, math.nan], [1]], roi=[[0, 0, 4, math.inf], [0, 1, 1, 0],
                     [0, 0, 0, 1], [-1, 0, 8, 8], [0, 0, 129, 2], [1.5, 2, 4, 5]],
                     occluders=[[[[0, 0], [0, 1], [1, math.inf]]], [[[1, 2]]]],
                     halo_color=[[0.2, -1, 0.5], [1, 1, math.nan], [1, 1, 2]],
                     surface=["unknown"], ink=["unknown"], blend_space=["unknown"],
                     base_alpha_mode=["unknown"], clip_to_surface=["false"])
        target = self.dir / "new" / "out.png"
        for key, values in cases.items():
            for value in values:
                with self.subTest(key=key, value=value):
                    with self.assertRaises(ValueError):
                        self.render(out=target, **{key: value})
                    self.assertFalse(target.parent.exists())
        limits = dict(supersample=16, preview_scale=16, focal_mult=1e6, halo_radius=512,
                      emissive_glow_radius=512, occluder_feather=512)
        accepted = cli.validate_options(limits)
        self.assertEqual({k: accepted[k] for k in limits}, limits)

    def test_focal_multiplier_lower_bound(self):
        target = self.dir / "new" / "out.png"
        args = ["decal", "render", "--recipe", self.recipe(self.params), "--out", target, "--focal-mult"]
        for value in ("1e-50", "0.05"):
            with self.subTest(value=value):
                self.assertIn("focal_mult", self.invoke(args + [value], 1)["error"])
                self.assertFalse(target.parent.exists())
        report = self.invoke(args + ["0.1"], 0)
        self.assertEqual(report["metrics"]["rendered_wh"], [40, 20])
        self.assertEqual(report["metrics"]["full_pixels_changed_outside_alpha"], 0)

    def test_unknown_keys_in_raw_and_report_recipes(self):
        out = self.dir / "new" / "out.png"
        opts = self.params | dict(out=str(out), opactiy=0, unk=1)
        for recipe in (opts, {"recipe": opts, "metrics": {}}):
            error = self.invoke(["decal", "render", "--recipe", self.recipe(recipe)], 1)["error"]
            self.assertIn("opactiy", error)
            self.assertIn("unk", error)
            self.assertFalse(out.parent.exists())

    def test_paths_protect_inputs_and_outputs(self):
        hardlink = self.dir / "alias.png"
        os.link(self.base, hardlink)
        mask_input = self.dir / "visible.png"
        Image.new("L", (128, 96), 255).save(mask_input)
        for extra in [dict(out=self.base), dict(mask_out=self.ink), dict(crop_out=hardlink),
                      dict(visible_mask=mask_input, out=mask_input),
                      dict(json_out=self.out), dict(mask_out=self.crop, crop_out=self.crop),
                      dict(out=self.dir / "absent" / ".." / "base.png")]:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.render(**extra)
        path = self.recipe(self.params)
        msg = self.invoke(["decal", "render", "--recipe", path, "--json-out", path], 1)
        self.assertEqual(msg["status"], "error")
        self.assertEqual(json.loads(path.read_bytes()), self.params)
        self.assertFalse(self.out.exists())

    def test_default_report_cannot_alias_uncreated_render(self):
        sidecar = self.out.with_suffix(".json")
        try:
            sidecar.symlink_to(self.out)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"Cannot create symlinks: {exc}")
        with self.assertRaisesRegex(ValueError, "aliases"):
            self.render()
        self.assertTrue(sidecar.is_symlink())
        self.assertFalse(self.out.exists())

    @unittest.skipUnless(os.name == "nt", "Windows filename aliases")
    def test_windows_special_output_components(self):
        recipe = self.recipe(self.params)
        self.mask.write_bytes(b"previous mask")
        inputs = (recipe, self.base, self.ink, self.mask)
        before = {p: p.read_bytes() for p in inputs}
        for existing in (False, True):
            if existing:
                self.out.write_bytes(b"previous render")
            for name in ("out.png.", "out.png ", "out.png::$DATA", "reports./result.json"):
                with self.subTest(name=name, existing=existing):
                    self.invoke(["decal", "render", "--recipe", recipe, "--json-out", self.dir / name,
                                 "--mask-out", self.mask, "--crop-out", self.crop], 1)
                    self.assertEqual({p: p.read_bytes() for p in inputs}, before)
                    self.assertEqual(set(self.dir.iterdir()), set(inputs) | ({self.out} if existing else set()))
                    if existing:
                        self.assertEqual(self.out.read_bytes(), b"previous render")

    def test_prepare_rechecks_file_identity_after_path_resolution(self):
        recipe = self.recipe(self.params)
        visible = self.dir / "visible.png"
        Image.new("L", (128, 96), 255).save(visible)
        self.out.write_bytes(b"previous render")
        json_path = self.out.with_suffix(".json")
        resolve_paths = cli.resolve_paths
        for alias in (self.out, self.base, self.ink, visible, recipe):
            with self.subTest(alias=alias):
                before = alias.read_bytes()

                def link_after_validation(*args):
                    paths = resolve_paths(*args)
                    os.link(alias, json_path)
                    return paths

                with patch.object(cli, "resolve_paths", link_after_validation):
                    self.assertIn("alias", self.invoke(["decal", "render", "--recipe", recipe,
                                  "--visible-mask", visible, "--mask-out", self.mask], 1)["error"])
                self.assertEqual(alias.read_bytes(), before)
                self.assertEqual(json_path.read_bytes(), before)
                self.assertEqual(self.out.read_bytes(), b"previous render")
                self.assertFalse(self.mask.exists())
                json_path.unlink()

    def test_preview_rejects_monochrome_encoder_before_creating_directory(self):
        target = self.dir / "new" / "sheet.xbm"
        with self.assertRaisesRegex(ValueError, "(?i)preview"):
            cli.run_decal(self.params | dict(out=target), "preview")
        self.assertFalse(target.parent.exists())

    def test_png_only_and_hashes(self):
        for ext in [".jpg", ".jpeg", ".webp"]:
            with self.subTest(ext=ext), self.assertRaises(ValueError):
                self.render(out=self.out.with_suffix(ext))
        report = self.render()
        for key, path in [("original", self.base), ("decal", self.ink), ("output", self.out)]:
            self.assertEqual(report["hashes"][key + "_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_input_hashes_identify_the_bytes_decoded(self):
        self.render()
        expected = pixels(self.out)
        inputs = {path: path.read_bytes() for path in (self.base, self.ink)}
        reads = []
        read_bytes = Path.read_bytes

        def replace_after_read(path):
            content = read_bytes(path)
            if path in inputs:
                reads.append(path)
                path.write_bytes(b"replaced after snapshot")
            return content

        with patch.object(Path, "read_bytes", replace_after_read):
            hashes = self.render()["hashes"]
        self.assertCountEqual(reads, inputs.keys())
        for role, path in (("original", self.base), ("decal", self.ink)):
            self.assertEqual(hashes[role + "_sha256"], hashlib.sha256(inputs[path]).hexdigest())
        np.testing.assert_array_equal(pixels(self.out), expected)

    def test_audit_detects_disk_alpha_corruption(self):
        Image.new("RGBA", (128, 96), (10, 20, 30, 40)).save(self.base)
        save = Image.Image.save

        def corrupt(image, file, *args, **kwargs):
            copy = image.copy()
            if Path(file) == self.out:
                copy.putpixel(point, (10, 20, 30, 41))
            return save(copy, file, *args, **kwargs)

        previous = self.base.read_bytes()
        for point in ((0, 0), (64, 48)):
            for previous_exists in [False, True]:
                with self.subTest(point=point, previous_exists=previous_exists):
                    if previous_exists:
                        self.out.write_bytes(previous)
                    else:
                        self.out.unlink(missing_ok=True)
                    with patch.object(Image.Image, "save", corrupt):
                        with self.assertRaisesRegex((ValueError, RuntimeError), "(?i)lossless|audit"):
                            self.render()
                    if previous_exists:
                        self.assertEqual(self.out.read_bytes(), previous)
                    else:
                        self.assertFalse(self.out.exists())
        self.assertFalse(self.out.with_suffix(".json").exists())

    def test_partial_sidecar_writes_roll_back_the_entire_output_set(self):
        sidecar = self.out.with_suffix(".json")
        outputs = [self.out, self.mask, self.crop, sidecar]
        save, write_text = Image.Image.save, Path.write_text
        for mode, failures in (("render", outputs[1:]), ("preview", [sidecar])):
            for failed_path in failures:
                for parity in (0, 1):
                    with self.subTest(mode=mode, failure=failed_path.name, parity=parity):
                        before = {}
                        for i, path in enumerate(outputs):
                            if i % 2 == parity:
                                before[path] = (path.name + " previous").encode()
                                path.write_bytes(before[path])
                            else:
                                path.unlink(missing_ok=True)

                        def partial_write(path):
                            if path == failed_path:
                                path.write_bytes(b"partial write")
                                raise OSError("injected write failure")

                        def save_image(image, file, *args, **kwargs):
                            partial_write(file)
                            return save(image, file, *args, **kwargs)

                        def save_json(path, *args, **kwargs):
                            partial_write(path)
                            return write_text(path, *args, **kwargs)

                        with patch.object(Image.Image, "save", save_image), patch.object(Path, "write_text", save_json):
                            with self.assertRaisesRegex(OSError, "injected write failure"):
                                cli.run_decal(self.params | dict(mask_out=self.mask, crop_out=self.crop), mode)
                        self.assertEqual({p: p.read_bytes() for p in outputs if p.exists()}, before)

    def test_final_png_audit_rolls_back_changes_after_json_write(self):
        json_path = self.out.with_suffix(".json")
        self.out.write_bytes(b"previous render")
        json_path.write_bytes(b"previous report")
        before = {p: p.read_bytes() for p in self.dir.iterdir()}
        write_text = Path.write_text
        for fault in ("changed PNG", "report linked to PNG", "PNG linked to input"):
            with self.subTest(fault=fault):
                def corrupt_after_report(path, *args, **kwargs):
                    write_text(path, *args, **kwargs)
                    if fault == "changed PNG":
                        self.out.write_bytes(b"corrupted")
                    elif fault == "report linked to PNG":
                        path.unlink()
                        os.link(self.out, path)
                    else:
                        self.out.unlink()
                        os.link(self.base, self.out)

                with patch.object(Path, "write_text", corrupt_after_report):
                    with self.assertRaises(ValueError):
                        self.render(mask_out=self.dir / "new" / "masks" / "mask.png", crop_out=self.crop)
                self.assertEqual({p: p.read_bytes() for p in self.dir.iterdir()}, before)
                self.assertFalse(self.out.samefile(json_path))
                self.assertFalse(self.out.samefile(self.base))

    def test_multiframe_inputs_are_rejected(self):
        for ext in (".png", ".tiff", ".webp"):
            if ext not in Image.registered_extensions():
                continue
            path = self.dir / ("animated" + ext)
            frames = [Image.new("RGB", (8, 8), color) for color in ("red", "blue")]
            frames[0].save(path, save_all=True, append_images=frames[1:], duration=20)
            for key in ("original", "decal", "visible_mask"):
                with self.subTest(ext=ext, key=key), self.assertRaisesRegex(ValueError, "single-frame"):
                    self.render(**{key: path})
        self.assertFalse(self.out.exists())

    def test_rejects_unsupported_original_and_decal(self):
        for key in ["original", "decal"]:
            for mode in ["I;16", "I", "F", "P", "L", "LA", "tRNS"]:
                with self.subTest(key=key, mode=mode):
                    path = self.dir / ("bad.tif" if mode in ["F", "I"] else "bad.png")
                    im = Image.new("RGB" if mode == "tRNS" else mode, (3, 3))
                    opts = {"transparency": (0, 0, 0)} if mode == "tRNS" else {}
                    im.save(path, **opts)
                    with self.assertRaises(ValueError):
                        self.render(**{key: path})
                    path.unlink()

    def test_high_depth_rgb_pixmap(self):
        path = self.dir / "source.ppm"
        path.write_bytes(b"P6\n2 2\n65535\n" + b"\xff\x0f" * 12)
        with self.assertRaises(ValueError):
            self.render(original=path)

    def test_native_eight_bit_raw_decoder(self):
        path = self.dir / "original.tga"
        Image.new("RGBA", (128, 96), (10, 20, 50, 40)).save(path)
        self.render(original=path, opacity=0)
        np.testing.assert_array_equal(pixels(path), pixels(self.out))

    def test_rejects_16bit_truecolor_disguised_as_rgb(self):
        def chunk(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

        for color_type, channels in [(2, 3), (6, 4)]:
            header = struct.pack(">2I5B", 1, 1, 16, color_type, 0, 0, 0)
            self.base.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
                                  chunk(b"IDAT", zlib.compress(bytes(1 + 2 * channels))) + chunk(b"IEND", b""))
            with self.subTest(color_type=color_type), self.assertRaises(ValueError):
                self.render()

    def test_metadata(self):
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (128, 96)).save(self.base, icc_profile=b"sample profile", dpi=(144, 96), exif=exif)
        report = self.render()
        self.assertEqual(report["orig_mode"], "RGB")
        self.assertTrue(report["has_icc_profile"])
        self.assertEqual(report["exif_orientation"], 6)
        with Image.open(self.base) as src, Image.open(self.out) as dst:
            for key in ["icc_profile", "dpi", "exif"]:
                self.assertEqual(src.info[key], dst.info[key])

    def test_jpeg_dpi_quantization_and_raw_preview_orientation(self):
        jpeg = self.dir / "oriented.jpg"
        im = Image.new("RGB", (50, 32), "blue")
        im.paste("red", (0, 0, 20, 10))
        exif = Image.Exif()
        exif[274] = 6
        im.save(jpeg, exif=exif, dpi=(97, 121))
        self.render(original=jpeg, opacity=0)
        with Image.open(self.out) as im:
            expected = tuple(round(d / .0254) * .0254 for d in (97, 121))
            np.testing.assert_allclose(im.info["dpi"], expected)
            self.assertEqual(im.getexif()[274], 6)
        cli.run_decal(self.params | dict(original=jpeg, opacity=0, preview_scale=1), "preview")
        panel = pixels(self.out)
        top, left = 32 + 2*24 + 2*8, 50 + 2*8
        np.testing.assert_array_equal(panel[top:top+32, left:left+50], pixels(jpeg))

    def test_source_over_and_preserve_and_external_mask(self):
        base = np.full((96, 128, 4), [0, 0, 255, 128], np.uint8)
        base[:, :57, 3] = 0
        base[:, 70:, 3] = 255
        Image.fromarray(base).save(self.base)
        Image.new("RGBA", (40, 20), (255, 0, 0, 128)).save(self.ink)
        for mode, middle in [("source-over", [170, 0, 85, 192]), ("preserve", [128, 0, 127, 128])]:
            r = self.render(base_alpha_mode=mode, roi=[16, 8, 110, 90], mask_out=self.mask, crop_out=self.crop)
            out = pixels(self.out)
            self.assertEqual(out[48, 64].tolist(), middle)
            self.assertEqual(out[48, 72].tolist(), [128, 0, 127, 255])
            if mode == "source-over":
                self.assertEqual(out[48, 50].tolist(), [255, 0, 0, 128])
            np.testing.assert_array_equal(pixels(self.crop), out[8:90, 16:110])
            np.testing.assert_array_equal(out[pixels(self.mask) == 0], base[pixels(self.mask) == 0])
            self.assertEqual(r["metrics"]["full_pixels_changed_outside_alpha"], 0)

    def test_low_alpha_mask_support(self):
        Image.new("RGBA", (128, 96), (255, 0, 0, 0)).save(self.base)
        self.render(mask_out=self.mask, opacity=0.001)
        changed = np.any(pixels(self.out) != pixels(self.base), axis=2)
        self.assertTrue(changed[48, 64])
        self.assertTrue(np.all(pixels(self.mask)[changed] > 0))

    def test_hidden_rgb_has_no_effect_on_highlights_or_visible_output(self):
        outputs = []
        for hidden in (0, 255):
            base = np.full((96, 128, 4), (hidden, hidden, hidden, 0), np.uint8)
            base[38:58, 44:49] = (64, 64, 64, 255)
            base[38:58, 49] = (255, 255, 255, 128)
            Image.fromarray(base).save(self.base)
            r = self.render(highlight_knockout=1, mask_out=self.mask)
            self.assertAlmostEqual(r["metrics"]["highlight_reference_luma"], 64/255, places=5)
            out = pixels(self.out)
            self.assertEqual(out[48, 64].tolist(), [250, 180, 75, 255])
            self.assertEqual(pixels(self.mask)[48, 49], 127)
            outputs.append(out)
            # With no surface under the shifted footprint, use visible ROI pixels.
            r = self.render(center=[98, 48], highlight_knockout=1)
            self.assertAlmostEqual(r["metrics"]["highlight_reference_luma"], 64/255, places=5)
        np.testing.assert_array_equal(outputs[0][..., 3], outputs[1][..., 3])
        visible = outputs[0][..., 3] > 0
        np.testing.assert_array_equal(outputs[0][visible], outputs[1][visible])

    def test_halo_cannot_create_coverage_on_an_empty_surface(self):
        Image.new("RGBA", (128, 96), (255, 255, 255, 0)).save(self.base)
        self.render(halo_strength=0, mask_out=self.mask)
        plain, coverage = pixels(self.out), pixels(self.mask)
        self.render(halo_strength=2, halo_radius=4, mask_out=self.mask)
        np.testing.assert_array_equal(pixels(self.mask), coverage)
        np.testing.assert_array_equal(pixels(self.out), plain)

    def test_skin_analysis_excludes_transparent_surround(self):
        results = []
        for hidden in ((0, 0, 0, 0), (120, 70, 50, 0)):
            base = np.full((32, 32, 4), hidden, np.uint8)
            base[10:22, 10:22] = (165, 125, 105, 255)
            base[15, 15] = (181, 145, 120, 255)
            Image.fromarray(base).save(self.base)
            r = self.render(surface="skin", center=[16, 16], width_px=12,
                            highlight_knockout=1, mask_out=self.mask)
            info = r["surface_info"]
            self.assertTrue(info["skin_detected"])
            self.assertEqual(info["surface_luma_median"], .5282)
            self.assertEqual(r["metrics"]["highlight_reference_luma"], .5282)
            mask = pixels(self.mask)
            self.assertEqual(mask[15, 15], 168)
            results.append((info, r["metrics"], mask, pixels(self.out)[10:22, 10:22]))
        self.assertEqual(results[0][:2], results[1][:2])
        for a, b in zip(results[0][2:], results[1][2:]):
            np.testing.assert_array_equal(a, b)

    def test_fully_transparent_generic_roi_uses_zero_luma(self):
        results = []
        for hidden in (0, 255):
            base = np.full((32, 32, 4), 255, np.uint8)
            base[4:28, 4:28] = (hidden, hidden, hidden, 0)
            Image.fromarray(base).save(self.base)
            r = self.render(roi=[4, 4, 28, 28], center=[16, 16], width_px=48,
                            highlight_knockout=1, mask_out=self.mask)
            for key in ("roi_luma_median", "surface_luma_median", "surface_luma_p85", "surface_luma_p95",
                        "highlight_reference_luma"):
                self.assertEqual(r["surface_info"][key], 0, key)
            self.assertEqual(r["metrics"]["highlight_reference_luma"], 0)
            self.assertEqual(r["metrics"]["full_pixels_changed_outside_alpha"], 0)
            np.testing.assert_array_equal(pixels(self.mask)[4:28, 4:28], 255)
            results.append((r["metrics"], pixels(self.out), pixels(self.mask)))
        self.assertEqual(results[0][0], results[1][0])
        np.testing.assert_array_equal(results[0][1], results[1][1])
        np.testing.assert_array_equal(results[0][2], results[1][2])

    def test_preview_composites_rgba_over_checkerboard(self):
        sheets = []
        for hidden in (0, 255):
            base = np.full((96, 128, 4), (hidden, hidden, hidden, 0), np.uint8)
            base[0:8, 0:8] = (100, 100, 100, 128)
            Image.fromarray(base).save(self.base)
            cli.run_decal(self.params | dict(preview_scale=1, highlight_knockout=1), "preview")
            sheets.append(pixels(self.out))
        np.testing.assert_array_equal(*sheets)
        # Panel 4 begins after two pads, headers, and the first row/column.
        panel = sheets[0][96 + 2*24 + 2*8:, 128 + 2*8:]
        a, b = int(panel[16, 0, 0]), int(panel[16, 8, 0])
        self.assertTrue(0 < a < 255 and 0 < b < 255 and a != b)
        self.assertEqual(int(panel[0, 0, 0]), round((100*128 + a*127) / 255))

    def test_recipe_replay_and_switches(self):
        center = [61.987654321, 41.123456789]
        r = self.render(center=center, width_px=37.987654321, yaw=40, allow_out_of_range=True,
                        clip_to_surface=True, halo_color=[0.2, 0.4, 0.5], emissive_glow_radius=2.25,
                        base_alpha_mode="preserve")
        self.assertEqual(r["recipe"]["center"], center)
        self.assertEqual(r["recipe"]["width_px"], 37.987654321)
        path = self.out.with_suffix(".json")
        saved = pixels(self.out)
        replay = self.dir / "replay.png"
        args = ["decal", "render", "--recipe", path, "--out", replay]
        r2 = self.invoke(args, 0)
        np.testing.assert_array_equal(pixels(replay), saved)
        self.assertEqual(r2["recipe"], r["recipe"])
        self.assertEqual(json.loads(replay.with_suffix(".json").read_bytes()), r2)
        r3 = self.invoke(args + ["--width-frac", 0.8, "--anchor-index", 0, "--no-clip-to-surface"], 0)
        self.assertAlmostEqual(r3["recipe"]["width_px"], 89.6 * 0.8)
        self.assertFalse(r3["recipe"]["clip_to_surface"])
        self.assertEqual(r3["center_source"], "roi_center")
        self.assertEqual(self.invoke(args + ["--no-allow-out-of-range"], 2)["status"], "pose_out_of_range")
        self.assertEqual(self.invoke(["decal", "render", "--recipe", self.recipe(self.params)], 0)["status"], "ok")

    def test_empty_projection(self):
        for opts in [dict(yaw=180, allow_out_of_range=True), dict(center=[-100, -100])]:
            for mode in ["preview", "render"]:
                with self.subTest(opts=opts, mode=mode):
                    r = cli.run_decal(self.params | opts, mode)
                    self.assertIsNone(r["metrics"]["rendered_bbox"])
                    self.assertTrue(any("projection" in s.lower() for s in r["suggest"]))
                    if mode == "render":
                        np.testing.assert_array_equal(pixels(self.out), pixels(self.base))

    def test_minification_and_linear_filtering(self):
        stripes = np.zeros((257, 257, 4), np.uint8)
        stripes[:, ::2, :3] = 255
        stripes[..., 3] = 255
        Image.fromarray(stripes).save(self.ink)
        for space, expected in [("srgb", 128), ("linear", 188)]:
            for ss in [1, 4]:
                with self.subTest(space=space, ss=ss):
                    self.render(width_px=8, center=[40.25, 40], blend_space=space, supersample=ss)
                    core = pixels(self.out)[37:43, 37:43, 0].astype(float)
                    self.assertLess(np.max(np.abs(core - expected)), 4)

    def test_minified_transparent_texels_do_not_bleed_color(self):
        Image.new("RGBA", (128, 96), (0, 0, 0, 0)).save(self.base)
        stripes = np.full((65, 65, 4), (0, 255, 255, 0), dtype=np.uint8)
        stripes[:, ::2] = (128, 0, 0, 255)
        Image.fromarray(stripes).save(self.ink)
        self.render(width_px=8, blend_space="linear")
        center = pixels(self.out)[48, 64]
        self.assertEqual(center[:3].tolist(), [128, 0, 0])
        self.assertTrue(120 <= center[3] <= 136)

    def test_cli_preview_recipe_replays_all_effects_and_polygon(self):
        def call(action, target, flags):
            return self.invoke(["decal", action, "--out", target] + flags, 0)
        mask = self.mask
        options = ["--original", self.base, "--decal", self.ink, "--ink", "emissive",
                   "--blend-space", "linear", "--center", 64.35353, 47.22222,
                   "--width-px", 56.1234567, "--yaw", 12.5, "--supersample", 2,
                   "--opacity", .71, "--halo-color", "0.8,0.2,0.4", "--halo-strength", .6,
                   "--emissive-glow-radius", 2.5, "--occluder", "0,0;64,0;64,95;0,95",
                   "--occluder-feather", 0, "--allow-out-of-range"]
        prev = call("preview", self.dir / "preview.png", options + ["--preview-scale", 2])
        self.assertEqual(prev["recipe"]["halo_color"], [.8, .2, .4])
        self.assertEqual(prev["recipe"]["emissive_glow_radius"], 2.5)
        self.assertEqual(prev["recipe"]["occluders"][0][2], [64., 95.])
        direct = call("render", self.out, options + ["--mask-out", mask])
        actual = call("render", self.dir / "replay.png", ["--recipe", prev["json_out"]])
        self.assertEqual(actual["hashes"]["output_sha256"], direct["hashes"]["output_sha256"])
        np.testing.assert_array_equal(pixels(mask)[:, :64], 0)
        self.assertTrue(pixels(mask)[:, 65:].any())

    def test_fully_opaque_rgba_matches_rgb_for_all_inks(self):
        opaque = self.dir / "opaque.png"
        with Image.open(self.base) as im:
            im.convert("RGBA").save(opaque)
        for ink in ("multiply", "softlight", "normal", "emissive"):
            for space in ("linear", "srgb"):
                with self.subTest(ink=ink, space=space):
                    opts = dict(ink=ink, blend_space=space, opacity=.42, supersample=2, yaw=20,
                                halo_strength=.8, halo_color=[.8, .2, .3])
                    self.render(**opts)
                    rgb = pixels(self.out)
                    self.render(**opts, original=opaque)
                    rgba = pixels(self.out)
                    np.testing.assert_array_equal(rgba[..., :3], rgb)
                    self.assertTrue(np.all(rgba[..., 3] == 255))

    def test_highlights_use_projected_footprint_on_dark_surface(self):
        array = np.full((96, 128, 3), 250, np.uint8)
        array[38:58, 44:84] = 48
        array[38:58, 68:73] = 108
        Image.fromarray(array).save(self.base)
        def draw(roi):
            r = self.render(roi=roi, highlight_knockout=1)
            return r, pixels(self.out)
        tight, image = draw([42, 36, 86, 60])
        loose, image2 = draw([0, 0, 128, 96])
        np.testing.assert_array_equal(image, image2)
        self.assertEqual(image[48, 70, 0], 108)
        self.assertEqual(image[48, 60, 0], 250)
        self.assertNotEqual(tight["surface_info"]["roi_luma_median"], loose["surface_info"]["roi_luma_median"])
        self.assertAlmostEqual(loose["metrics"]["highlight_reference_luma"], 48 / 255, places=3)

    def test_emissive_halo_and_zero_opacity(self):
        Image.new("RGB", (128, 96), "black").save(self.base)
        self.render(ink="emissive", emissive_glow=0)
        self.assertEqual(pixels(self.out)[48, 64, 0], 250)
        self.render(ink="emissive", emissive_glow=1, emissive_glow_radius=4)
        self.assertGreater(pixels(self.out)[48, 85, 0], 0)
        Image.new("RGB", (128, 96), "white").save(self.base)
        opts = dict(ink="emissive", halo_strength=1, halo_radius=3, halo_color=[0, 1, 0])
        self.render(**opts, emissive_glow=0)
        self.assertLess(pixels(self.out)[48, 84, 0], pixels(self.out)[48, 84, 1])
        r = self.render(**opts, opacity=0, mask_out=self.mask)
        self.assertEqual(r["metrics"]["total_pixels_modified"], 0)
        self.assertFalse(pixels(self.mask).any())

    def test_visible_mask_channels_and_feather(self):
        values = np.zeros((96, 128), np.uint8)
        values[:, :64] = 255
        for mode in ["L", "1", "RGB", "RGBA", "LA"]:
            for black in ([False, True] if "A" in mode else [False]):
                with self.subTest(mode=mode, black=black):
                    path = self.dir / "visibility.png"
                    im = Image.fromarray(values).convert(mode)
                    if "A" in mode:
                        im = Image.new(mode, im.size, "black" if black else (128,) * len(mode))
                        im.putalpha(Image.fromarray(values))
                    im.save(path)
                    self.render(visible_mask=str(path), occluder_feather=2, mask_out=self.mask)
                    mask = pixels(self.mask)
                    self.assertEqual(mask[48, 50], 128 if "A" in mode and not black else 255)
                    self.assertGreater(mask[48, 64], 0)
                    self.assertEqual(mask[48, 78], 0)

    def test_black_rgba_visible_mask_ignores_transparent_white(self):
        path = self.dir / "cutout.png"
        im = Image.new("RGBA", (128, 96), (255, 255, 255, 0))
        im.paste((0, 0, 0, 255), (0, 0, 64, 96))
        im.save(path)
        self.render(visible_mask=path, occluder_feather=0, mask_out=self.mask)
        self.assertEqual(pixels(self.mask)[48, 63:65].tolist(), [255, 0])

    def test_large_occluders_clip_to_the_roi(self):
        roi = [33, 19, 101, 84]
        for size in (1e10, 1e308):
            square = [[-size, -size], [size, -size], [size, size], [-size, size]]
            triangle = [square[0], square[2], square[3]]
            for feather in (0, 2):
                with self.subTest(size=size, feather=feather):
                    vis = cli.rasterize_occluders((96, 128), roi, [square], None, feather)
                    self.assertFalse(vis.any())
                    vis = cli.rasterize_occluders((96, 128), roi, [triangle], None, feather)
                    expected = [[-200, -200], [200, 200], [-200, 200]]
                    control = cli.rasterize_occluders((96, 128), roi, [expected], None, feather)
                    np.testing.assert_array_equal(vis, control)
                    self.assertEqual(vis[55, 10], 0)
                    self.assertEqual(vis[10, 55], 1)
            report = cli.run_decal(self.params | dict(occluders=[square], roi=roi), "preview")
            self.assertIsNone(report["metrics"]["rendered_bbox"])

    def test_skin_seed_fallback_finds_off_center_component(self):
        base = np.full((96, 128, 3), (30, 50, 150), np.uint8)
        base[18:82, 3:24] = (165, 125, 105)
        info = cli.analyze_surface(base, [0, 0, 128, 96], "skin")
        self.assertTrue(info["skin_detected"])
        np.testing.assert_array_equal(info["surface_mask"], base[..., 0] == 165)

    def test_skin_anchor_translation_and_fallback(self):
        array = np.full((160, 100, 3), [100, 75, 65], np.uint8)
        for y in [21, 91]:
            array[y:y + 2, 43:45] = [72, 47, 37]
        Image.fromarray(array).save(self.base)
        centers = []
        for y in [0, 70]:
            r = self.render(surface="skin", roi=[0, y, 100, y + 70], center=None)
            self.assertTrue(r["surface_info"]["skin_detected"])
            self.assertEqual(r["center_source"], "auto_anchor_0")
            anchor = r["surface_info"]["anchor_candidates"][0]["y"]
            self.assertAlmostEqual(r["recipe"]["center"][1], anchor + 0.52 * (y + 70 - anchor))
            centers.append(r["recipe"]["center"][1])
        self.assertAlmostEqual(centers[1] - centers[0], 70)
        Image.new("RGB", (128, 96), (26, 26, 26)).save(self.base)
        r = self.render(surface="skin")
        self.assertFalse(r["surface_info"]["skin_detected"])
        self.assertAlmostEqual(r["surface_info"]["surface_luma_median"], 26 / 255, places=3)
        self.assertTrue(any("skin" in s.lower() for s in r["suggest"]))

    def test_skin_anchor_override_selects_second_candidate(self):
        array = np.full((96, 128, 3), [165, 125, 105], np.uint8)
        array[24:27, 40:43] -= 42
        array[38:41, 78:81] -= 35
        # The short gap ends within ten rows of the first dip.
        array[30:33, 39:44] = [100, 135, 160]
        array[74:, 70:90] = [100, 135, 160]
        Image.fromarray(array).save(self.base)
        r = self.render(surface="skin", center=None)
        candidates = r["surface_info"]["anchor_candidates"]
        self.assertEqual(len(candidates), 2)
        self.assertEqual([c["lower_edge_y"] for c in candidates], [30, 74])
        replay = self.invoke(["decal", "render", "--recipe", r["json_out"], "--anchor-index", 1,
                              "--out", self.dir / "next.png"], 0)
        self.assertEqual(replay["center_source"], "auto_anchor_1")
        for result, cand in zip((r, replay), candidates):
            edge = cand["lower_edge_y"]
            self.assertEqual(result["surface_info"]["lower_edge_y"], edge)
            self.assertEqual(result["recipe"]["center"], [cand["x"], cand["y"] + .52*(edge - cand["y"])])
            bottom = result["metrics"]["rendered_bbox"][3] - 1
            self.assertEqual(result["metrics"]["lower_clearance_px"], edge - bottom)

    def test_skin_clipping_can_be_disabled_during_replay(self):
        array = np.full((96, 128, 3), [30, 50, 150], np.uint8)
        array[:, :64] = [165, 125, 105]
        Image.fromarray(array).save(self.base)
        r = self.render(surface="skin", clip_to_surface=True, occluder_feather=0)
        clipped = pixels(self.out)
        np.testing.assert_array_equal(clipped[:, 64:], array[:, 64:])
        self.assertFalse(np.array_equal(clipped[48, 60], array[48, 60]))
        unclip = self.dir / "unclipped.png"
        self.invoke(["decal", "render", "--recipe", r["json_out"], "--no-clip-to-surface",
                     "--out", unclip], 0)
        self.assertFalse(np.array_equal(pixels(unclip)[48, 70], array[48, 70]))

    def test_cli_errors_and_pose_leave_no_outputs(self):
        args = ["decal", "render", "--original", self.base, "--decal", self.ink,
                "--out", self.dir / "unused" / "out.png"]
        for extra in [ ["--opacity", "nan"], ["--surface", "abdomen"], ["--roi", "oops"],
                       ["--decal", self.dir / "missing.png"], ["--halo-color", "0,2,0"] ]:
            with self.subTest(extra=extra):
                self.assertEqual(self.invoke(args + extra, 1)["status"], "error")
        self.assertEqual(self.invoke(args + ["--yaw", 36], 2)["status"], "pose_out_of_range")
        self.assertFalse((self.dir / "unused").exists())
        self.ink.write_bytes(b"broken image")
        self.assertEqual(self.invoke(args, 1)["status"], "error")
        self.assertEqual(self.invoke(["decal", "render", "--recipe", self.ink], 1)["status"], "error")
        cmd = [sys.executable, "-B", str(SCRIPTS / "image_compose.py"), "decal", "render"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["status"], "error")

    def test_nonfinite_mask_cannot_claim_lossless(self):
        with patch.object(cli, "rasterize_occluders", return_value=np.full((96, 128), np.nan, np.float32)):
            with self.assertRaisesRegex(ValueError, "(?i)mask|alpha"):
                self.render()
        self.assertFalse(self.out.exists())


class GeometryTests(unittest.TestCase):
    kw = dict(w_half=30, h_half=18, bulge=0.64, v_bulge=0.28, yaw_rad=0.42,
              pitch_rad=0.30, roll_rad=-0.23, focal_mult=3.7, cx=44, cy=29)

    def test_subnormal_bulge_is_flat_and_projection_is_float32(self):
        u, v = np.float32(.4), np.float32(-.2)
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            flat = cli.project_geometry(u, v, **(self.kw | dict(bulge=0)))
            tiny = cli.project_geometry(u, v, **(self.kw | dict(bulge=1e-320)))
        for a, b in zip((*flat[:3], *flat[3]), (*tiny[:3], *tiny[3])):
            self.assertEqual(b.dtype, np.float32)
            np.testing.assert_array_equal(a, b)

    def test_inverse_handles_small_determinants_and_large_screen_coordinates(self):
        flat = self.kw | dict(bulge=0, v_bulge=0, yaw_rad=0, pitch_rad=0, roll_rad=0)
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            tiny = flat | dict(w_half=1e-19, h_half=1e-20, cx=0, cy=0)
            self.assertFalse(cli.invert_project([1.], [0.], **tiny)[2].any())
            self.assertFalse(cli.invert_project([0.], [0.], **tiny)[2].any())
            far = flat | dict(cx=10_000_000)
            x, y = np.array([10_000_002.25]), np.array([29.])
            u, v, valid = cli.invert_project(x, y, **far)
            self.assertTrue(valid[0])
            fx, fy, _ = cli.forward_project(u, v, **far)
            self.assertLess(np.hypot(fx-x, fy-y)[0], 1)

    def test_jacobian_matches_central_differences(self):
        u = np.array([-.7, .1, .8], np.float32)
        v = np.array([.4, -.6, .8], np.float32)
        _, _, _, (xu, xv, yu, yv) = cli.project_geometry(u, v, **self.kw)
        for du, dv, gx, gy in [(0.002, 0, xu, yu), (0, 0.002, xv, yv)]:
            plus = cli.forward_project(u + du, v + dv, **self.kw)
            minus = cli.forward_project(u - du, v - dv, **self.kw)
            for actual, a, b in [(gx, plus[0], minus[0]), (gy, plus[1], minus[1])]:
                np.testing.assert_allclose(actual, (a - b) / (2 * (du + dv)), atol=.003, rtol=.0005)
                self.assertEqual(actual.dtype, np.float32)

    def test_view_cosine_and_fold_rejection(self):
        kw = self.kw | dict(bulge=0, yaw_rad=0, pitch_rad=0, roll_rad=0, v_bulge=.5)
        u, v = np.array([0.5], np.float32), np.array([1.0], np.float32)
        _, _, cosine = cli.forward_project(u, v, **kw)
        # At v=1 the local normal is (0,1,1), P=(15,18,0), camera=(0,0,111).
        self.assertAlmostEqual(float(cosine[0]), 93 / math.sqrt(2 * (15**2 + 18**2 + 111**2)), places=5)
        kw.update(pitch_rad=math.pi, v_bulge=0)
        x, y, cosine = cli.forward_project(u, v, **kw)
        self.assertLess(cosine[0], 0)
        self.assertFalse(cli.invert_project(x, y, **kw)[2].any())

    def test_folded_arc_inverse_returns_the_visible_sheet(self):
        kw = self.kw | dict(bulge=1.4, yaw_rad=0, pitch_rad=0, roll_rad=0, v_bulge=0)
        near_edge = np.array([.97], dtype=np.float32)
        x, y, back = cli.forward_project(near_edge, near_edge * 0, **kw)
        self.assertLess(back[0], 0)
        u, v, valid = cli.invert_project(x, y, **kw)
        self.assertTrue(valid[0])
        fx, fy, front = cli.forward_project(u, v, **kw)
        self.assertGreater(front[0], 0)
        np.testing.assert_allclose([fx, fy], [x, y], atol=.001)

    def test_tiled_sampling_equivalence(self):
        rng = np.random.default_rng(17)
        pre = np.pad(rng.random((113, 151, 4), dtype=np.float32), ((2, 2), (2, 2), (0, 0)))
        roi = [3, 5, 84, 61]
        single = cli.project_texture(pre, roi, self.kw, 3, tile_size=128)
        tiled = cli.project_texture(pre, roi, self.kw, 3, tile_size=11)
        self.assertEqual(single.dtype, np.float32)
        np.testing.assert_allclose(tiled, single, atol=1e-6, rtol=0)


class StageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _make_gradient_subject(self, path: Path, top_rgb, bot_rgb, rect_rgb, rect_box, hole_box=None):
        w, h = 160, 200
        t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        ramp = np.array(top_rgb, dtype=np.float32)[None, :] * (1.0 - t) + np.array(bot_rgb, dtype=np.float32)[None, :] * t
        img = np.broadcast_to(ramp[:, None, :], (h, w, 3)).copy()
        x0, y0, x1, y1 = rect_box
        img[y0:y1, x0:x1] = np.array(rect_rgb, dtype=np.float32)
        if hole_box is not None:
            hx0, hy0, hx1, hy1 = hole_box
            img[hy0:hy1, hx0:hx1] = ramp[hy0:hy1, None, :]
        Image.fromarray(np.rint(np.clip(img, 0, 255)).astype(np.uint8), mode="RGB").save(path, "PNG")

    def test_stage_gradient_matting_z_overlap_and_contact_shadow(self):
        left = self.dir / "left.png"
        right = self.dir / "right.png"
        out = self.dir / "staged.png"
        rep_p = self.dir / "staged.json"
        # Two different smooth gradient backdrops (purple-tinted vs slate-tinted) + interior hole on left subject
        self._make_gradient_subject(left, (40, 38, 68), (118, 110, 152), (220, 80, 90), (45, 30, 125, 175), hole_box=(75, 80, 95, 110))
        self._make_gradient_subject(right, (52, 54, 70), (110, 108, 140), (80, 180, 220), (35, 40, 120, 180))

        with io.StringIO() as buf, contextlib.redirect_stdout(buf):
            rc = cli.main([
                "stage",
                "--layer", f"{right}:70:10:1.0:1",
                "--layer", f"{left}:0:0:1.0:2",
                "--canvas-size", "240", "220",
                "--overlap-shadow", "0.35",
                "--overlap-shadow-radius", "8",
                "--overlap-shadow-offset", "6", "0",
                "--out", str(out),
                "--json-out", str(rep_p),
            ])
        self.assertEqual(rc, 0)
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        self.assertEqual(rep["status"], "ok")
        self.assertEqual(rep["output_size"], [240, 220])
        self.assertGreater(rep["overlap_pixels_total"], 500)

        with Image.open(out) as im_out:
            arr = np.asarray(im_out.convert("RGB"), dtype=np.float32)
        # Background seam check: left margin vs right margin at same row should match within dither noise (<3)
        self.assertLess(np.linalg.norm(arr[20, 10] - arr[20, 230]), 3.0)
        # Interior hole on left subject should match unified background at y=95
        self.assertLess(np.linalg.norm(arr[95, 85] - arr[95, 10]), 3.5)
        # Overlap check: at (x=115, y=100), left layer (z=2, red) sits cleanly in front of right layer (z=1, cyan)
        self.assertGreater(arr[100, 115, 0], 190.0)
        self.assertLess(arr[100, 115, 2], 120.0)
        # Contact shadow check: just right of left layer's edge (x=130, y=100) on right layer should be darkened vs unshadowed x=170
        self.assertLess(arr[100, 130].mean(), arr[100, 170].mean() - 10.0)

    def test_stage_spec_crop_and_path_collision_guard(self):
        subj = self.dir / "subj.png"
        self._make_gradient_subject(subj, (45, 45, 65), (95, 95, 125), (210, 190, 160), (40, 30, 120, 170))
        spec = self.dir / "spec.json"
        out = self.dir / "cropped.png"
        spec.write_text(json.dumps({
            "canvas_size": [180, 200],
            "crop": [20, 10, 160, 190],
            "layers": [{"path": str(subj), "x": 10, "y": 0, "scale": 1.0, "z": 1}],
        }), encoding="utf-8")
        with io.StringIO() as buf, contextlib.redirect_stdout(buf):
            self.assertEqual(cli.main(["stage", "--spec", str(spec), "--out", str(out)]), 0)
        with Image.open(out) as im_out:
            self.assertEqual(im_out.size, (140, 180))
        # Path collision with input must fail cleanly with exit code 1
        with io.StringIO() as buf, contextlib.redirect_stdout(buf):
            self.assertEqual(cli.main(["stage", "--spec", str(spec), "--out", str(subj)]), 1)


class BlurTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = ROOT / "temp"
        if not cls.scratch.exists():
            cls.scratch.mkdir()
            cls.addClassCleanup(cls.scratch.rmdir)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=self.scratch)
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.base = self.dir / "base.png"
        self.out = self.dir / "out.png"
        self.mask_out = self.dir / "mask.png"
        stripes = np.zeros((96, 128, 3), dtype=np.uint8)
        stripes[:, ::2] = 255
        Image.fromarray(stripes).save(self.base)

    def invoke(self, args, code):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            status = cli.main(list(map(str, args)))
        self.assertEqual(status, code, stdout.getvalue())
        return json.loads(stdout.getvalue(), parse_constant=self.fail)

    def test_blur_full_canvas_srgb_linear_and_zero_noop(self):
        for space, expected in (("srgb", 128), ("linear", 188)):
            with self.subTest(space=space):
                out = self.dir / f"blur_{space}.png"
                rep = self.invoke([
                    "blur", "render", "--original", self.base, "--radius", "6",
                    "--blend-space", space, "--out", out,
                ], 0)
                self.assertEqual(rep["metrics"]["full_pixels_changed_outside_alpha"], 0)
                center = pixels(out)[48, 64, 0]
                self.assertLess(abs(int(center) - expected), 4)

        for flag, val in (("--radius", "0"), ("--strength", "0")):
            with self.subTest(flag=flag):
                out = self.dir / f"noop_{flag.strip('-')}.png"
                rep = self.invoke(["blur", "render", "--original", self.base, flag, val, "--out", out], 0)
                self.assertEqual(rep["metrics"]["total_pixels_modified"], 0)
                self.assertIsNone(rep["metrics"]["affected_bbox"])
                np.testing.assert_array_equal(pixels(out), pixels(self.base))

    def test_blur_roi_rounded_polygon_preview_replay_and_lossless(self):
        prev = self.dir / "preview.png"
        r_prev = self.invoke([
            "blur", "preview", "--original", self.base,
            "--roi", "24", "16", "104", "80", "--corner-radius", "12",
            "--region", "20,10;110,10;110,85;20,85",
            "--feather", "3", "--radius", "8", "--strength", "0.85",
            "--out", prev,
        ], 0)
        self.assertTrue(prev.is_file())
        self.assertEqual(r_prev["command"], "blur preview")

        r_ren = self.invoke([
            "blur", "render", "--recipe", r_prev["json_out"],
            "--out", self.out, "--mask-out", self.mask_out,
        ], 0)
        self.assertEqual(r_ren["metrics"]["full_pixels_changed_outside_alpha"], 0)
        self.assertGreater(r_ren["metrics"]["total_pixels_modified"], 100)
        out_arr = pixels(self.out)
        base_arr = pixels(self.base)
        mask_arr = pixels(self.mask_out)
        np.testing.assert_array_equal(out_arr[mask_arr == 0], base_arr[mask_arr == 0])
        # Corner outside feathered ROI must remain untouched.
        np.testing.assert_array_equal(out_arr[0, 0], base_arr[0, 0])

    def test_blur_invert_mask_and_rgba_premul_no_bleed(self):
        # Foreground white square on RGBA transparent canvas with hidden black RGB outside alpha.
        rgba = np.zeros((64, 64, 4), dtype=np.uint8)
        rgba[16:48, 16:48] = (240, 200, 120, 255)
        rgba_path = self.dir / "rgba.png"
        Image.fromarray(rgba).save(rgba_path)

        subj_mask = np.zeros((64, 64), dtype=np.uint8)
        subj_mask[20:44, 20:44] = 255
        mask_in = self.dir / "subject_mask.png"
        Image.fromarray(subj_mask, mode="L").save(mask_in)

        rep = self.invoke([
            "blur", "render", "--original", rgba_path,
            "--mask", mask_in, "--invert-mask", "--radius", "5",
            "--out", self.out, "--mask-out", self.mask_out,
        ], 0)
        self.assertEqual(rep["metrics"]["full_pixels_changed_outside_alpha"], 0)
        out_arr = pixels(self.out)
        # Protected subject core must be bit-identical.
        np.testing.assert_array_equal(out_arr[20:44, 20:44], rgba[20:44, 20:44])
        # Semi-transparent blurred halo outside the square should retain warm RGB, not bleed black.
        halo_px = out_arr[14, 32]
        self.assertGreater(int(halo_px[3]), 10)
        self.assertGreater(int(halo_px[0]), 220)

        # Preserve alpha mode leaves alpha untouched and ignores hidden RGB behind transparent pixels.
        rgba_alt = rgba.copy()
        rgba_alt[rgba_alt[..., 3] == 0, :3] = 255
        rgba_alt_path = self.dir / "rgba_alt.png"
        Image.fromarray(rgba_alt).save(rgba_alt_path)
        out_pres1 = self.dir / "preserve1.png"
        out_pres2 = self.dir / "preserve2.png"
        self.invoke([
            "blur", "render", "--original", rgba_path,
            "--base-alpha-mode", "preserve", "--radius", "4", "--out", out_pres1,
        ], 0)
        self.invoke([
            "blur", "render", "--original", rgba_alt_path,
            "--base-alpha-mode", "preserve", "--radius", "4", "--out", out_pres2,
        ], 0)
        p1, p2 = pixels(out_pres1), pixels(out_pres2)
        np.testing.assert_array_equal(p1[..., 3], rgba[..., 3])
        visible = rgba[..., 3] > 0
        np.testing.assert_array_equal(p1[visible], p2[visible])

    def test_blur_opaque_black_rgba_mask_selects_nothing(self):
        # Opaque black RGBA/LA mask must select 0% (not 100%), while transparent black cutout selects cutout.
        for mode, fill in (("RGBA", (0, 0, 0, 255)), ("LA", (0, 255))):
            with self.subTest(mode=mode):
                m_path = self.dir / f"black_{mode}.png"
                Image.new(mode, (128, 96), fill).save(m_path)
                out = self.dir / f"out_{mode}.png"
                rep = self.invoke([
                    "blur", "render", "--original", self.base,
                    "--mask", m_path, "--radius", "6", "--out", out,
                ], 0)
                self.assertEqual(rep["metrics"]["total_pixels_modified"], 0)
                self.assertIsNone(rep["metrics"]["affected_bbox"])
                np.testing.assert_array_equal(pixels(out), pixels(self.base))

        # Black silhouette on transparent background (alpha-only mask) still selects the silhouette.
        cutout = np.zeros((96, 128, 4), dtype=np.uint8)
        cutout[20:70, 30:90, 3] = 255
        cut_path = self.dir / "black_cutout.png"
        Image.fromarray(cutout).save(cut_path)
        out_cut = self.dir / "out_cut.png"
        rep_cut = self.invoke([
            "blur", "render", "--original", self.base,
            "--mask", cut_path, "--radius", "6", "--out", out_cut,
        ], 0)
        self.assertGreater(rep_cut["metrics"]["total_pixels_modified"], 500)
        self.assertEqual(rep_cut["metrics"]["full_pixels_changed_outside_alpha"], 0)

    def test_blur_validation_and_unknown_recipe_key(self):
        target = self.dir / "unused" / "out.png"
        for bad in (["--radius", "-1"], ["--strength", "1.5"], ["--roi", "10", "10", "5", "20"]):
            with self.subTest(bad=bad):
                res = self.invoke(["blur", "render", "--original", self.base, "--out", target] + bad, 1)
                self.assertEqual(res["status"], "error")
                self.assertFalse(target.parent.exists())
        bad_recipe = self.dir / "bad.json"
        bad_recipe.write_text(json.dumps({"original": str(self.base), "out": str(target), "bogus": 1}), encoding="utf-8")
        res = self.invoke(["blur", "render", "--recipe", bad_recipe], 1)
        self.assertIn("bogus", res["error"])
        self.assertFalse(target.parent.exists())


class TextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = ROOT / "temp"
        if not cls.scratch.exists():
            cls.scratch.mkdir()
            cls.addClassCleanup(cls.scratch.rmdir)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=self.scratch)
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.base = self.dir / "base.png"
        self.out = self.dir / "out.png"
        self.mask_out = self.dir / "mask.png"
        Image.new("RGB", (320, 200), (30, 45, 70)).save(self.base)

    def invoke(self, args, code):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            status = cli.main(list(map(str, args)))
        self.assertEqual(status, code, stdout.getvalue())
        return json.loads(stdout.getvalue(), parse_constant=self.fail)

    def test_text_overlay_preview_render_effects_and_lossless_audit(self):
        prev = self.dir / "text_prev.png"
        r_prev = self.invoke([
            "text", "preview", "--original", self.base,
            "--text", "HELLO\nWORLD", "--font-size", "32",
            "--color", "#FFEE55", "--stroke-width", "2", "--stroke-color", "#111111",
            "--shadow-offset", "3", "3", "--shadow-blur", "4", "--shadow-color", "#00000099",
            "--glow-radius", "3", "--glow-strength", "0.5", "--glow-color", "#FFFFFFAA",
            "--box-color", "#00000066", "--box-padding", "12", "8", "--box-radius", "8",
            "--letter-spacing", "2", "--rotate", "5",
            "--pos-frac", "0.5", "0.5", "--anchor", "mm",
            "--out", prev,
        ], 0)
        self.assertTrue(prev.is_file())
        self.assertEqual(r_prev["layers"][0]["line_count"], 2)
        self.assertFalse(r_prev["metrics"]["any_clipped"])

        # Replay via recipe and verify lossless invariant outside alpha mask.
        r_ren = self.invoke([
            "text", "render", "--recipe", r_prev["json_out"],
            "--out", self.out, "--mask-out", self.mask_out,
        ], 0)
        self.assertEqual(r_ren["metrics"]["full_pixels_changed_outside_alpha"], 0)
        self.assertGreater(r_ren["metrics"]["total_pixels_modified"], 200)
        out_arr, base_arr, mask_arr = pixels(self.out), pixels(self.base), pixels(self.mask_out)
        np.testing.assert_array_equal(out_arr[mask_arr == 0], base_arr[mask_arr == 0])

        # Override position during recipe replay.
        shifted = self.dir / "shifted.png"
        r_shift = self.invoke([
            "text", "render", "--recipe", r_prev["json_out"],
            "--pos", "120", "90", "--out", shifted,
        ], 0)
        self.assertEqual(r_shift["layers"][0]["anchor_xy"], [120.0, 90.0])

    def test_text_auto_fit_transparent_feeds_decal_render(self):
        sticker = self.dir / "text_sticker.png"
        rep = self.invoke([
            "text", "render", "--auto-fit", "--auto-fit-padding", "12",
            "--text", "BADGE", "--font-size", "40", "--color", "#FFFFFF",
            "--stroke-width", "2", "--stroke-color", "#202020",
            "--out", sticker,
        ], 0)
        self.assertEqual(rep["orig_mode"], "RGBA")
        arr = pixels(sticker)
        self.assertEqual(arr.shape[2], 4)
        # Corners of auto-fit padding must be transparent.
        self.assertEqual(int(arr[0, 0, 3]), 0)
        self.assertGreater(int(arr[..., 3].max()), 200)

        # Feed the generated transparent text sticker directly into decal render.
        decal_out = self.dir / "decal_on_base.png"
        d_rep = self.invoke([
            "decal", "render", "--original", self.base, "--decal", sticker,
            "--ink", "normal", "--center", "160", "100", "--width-px", "140",
            "--yaw", "-12", "--bulge", "0.3", "--out", decal_out,
        ], 0)
        self.assertEqual(d_rep["metrics"]["full_pixels_changed_outside_alpha"], 0)
        self.assertGreater(d_rep["metrics"]["total_pixels_modified"], 100)

    def test_text_wrap_vertical_spec_file_and_clip_warning(self):
        tf = self.dir / "copy.txt"
        tf.write_text("One two three four five six seven", encoding="utf-8")
        wrapped = self.dir / "wrapped.png"
        r_wrap = self.invoke([
            "text", "render", "--original", self.base, "--text-file", tf,
            "--font-size", "24", "--max-width", "120", "--align", "left",
            "--out", wrapped,
        ], 0)
        self.assertGreaterEqual(r_wrap["layers"][0]["line_count"], 2)

        # Multi-layer spec combining horizontal + vertical text and testing clipping suggestion.
        spec = self.dir / "layout.json"
        spec.write_text(json.dumps({
            "original": str(self.base),
            "layers": [
                {"text": "TOP", "font_size": 24, "pos": [160, 20], "anchor": "mt", "color": "#FFFFFF"},
                {"text": "VERT", "font_size": 22, "direction": "vertical", "pos": [315, 100], "anchor": "lm", "color": "#FFDD44"},
            ],
        }), encoding="utf-8")
        multi_out = self.dir / "multi.png"
        r_multi = self.invoke(["text", "render", "--spec", spec, "--out", multi_out], 0)
        self.assertEqual(len(r_multi["layers"]), 2)
        self.assertTrue(r_multi["metrics"]["any_clipped"])
        self.assertTrue(any("outside" in s.lower() for s in r_multi["suggest"]))
        self.assertEqual(r_multi["metrics"]["full_pixels_changed_outside_alpha"], 0)

    def test_text_uninstalled_open_source_font_never_downloads_silently(self):
        import install_fonts as fm
        empty_font_dir = self.dir / "empty_fonts"
        empty_font_dir.mkdir()
        with patch.object(fm, "get_system_font_dirs", return_value=[]):
            res = self.invoke([
                "text", "render", "--original", self.base,
                "--text", "Test", "--font", "noto-sans-sc", "--font-dir", empty_font_dir,
                "--out", self.out,
            ], 1)
        self.assertEqual(res["status"], "error")
        self.assertIn("not installed", res["error"].lower())
        self.assertIn("raw.githubusercontent.com", res["error"])
        self.assertIn("--mirror", res["error"])
        self.assertFalse(self.out.exists())

    def test_text_protects_spec_text_file_and_font_from_overwrite(self):
        import install_fonts as fm
        tf = self.dir / "msg.txt"
        tf.write_text("SAFE", encoding="utf-8")
        spec = self.dir / "layout.json"
        spec.write_text(json.dumps({
            "auto_fit": True,
            "layers": [{"text_file": str(tf), "font_size": 28}],
        }), encoding="utf-8")
        # Default JSON sidecar for layout.png would be layout.json (same as --spec) -> must reject!
        res = self.invoke(["text", "render", "--spec", spec, "--out", self.dir / "layout.png"], 1)
        self.assertIn("alias", res["error"].lower())
        self.assertEqual(json.loads(spec.read_text(encoding="utf-8"))["auto_fit"], True)

        # Explicit --json-out colliding with --text-file -> must reject!
        res2 = self.invoke(["text", "render", "--spec", spec, "--out", self.out, "--json-out", tf], 1)
        self.assertIn("alias", res2["error"].lower())
        self.assertEqual(tf.read_text(encoding="utf-8"), "SAFE")

        # Explicit --json-out colliding with resolved font path -> must reject!
        local_font = Path(fm.resolve_font_spec(None, text="SAFE")["path"])
        copied_font = self.dir / ("copy" + local_font.suffix)
        copied_font.write_bytes(local_font.read_bytes())
        before_font = copied_font.read_bytes()
        res3 = self.invoke([
            "text", "render", "--auto-fit", "--text", "SAFE",
            "--font", copied_font, "--out", self.out, "--json-out", copied_font,
        ], 1)
        self.assertIn("alias", res3["error"].lower())
        self.assertEqual(copied_font.read_bytes(), before_font)

    def test_text_rotation_preserves_straight_rgba_colors(self):
        # Uniform translucent sprite rotated 30 deg must preserve RGB without double-premultiplication drift.
        sprite = np.full((48, 48, 4), (192, 128, 64, 16), dtype=np.uint8)
        rot = cli._rotate_rgba_sprite(sprite, 30.0)
        cy, cx = rot.shape[0] // 2, rot.shape[1] // 2
        center = rot[cy, cx]
        self.assertLessEqual(abs(int(center[0]) - 192), 4)
        self.assertLessEqual(abs(int(center[1]) - 128), 4)
        self.assertLessEqual(abs(int(center[2]) - 64), 4)
        self.assertLessEqual(abs(int(center[3]) - 16), 2)

    def test_text_auto_fit_anchors_multilayer_replay_and_preserve_guard(self):
        # Non-center anchor with auto-fit must not clip.
        out_lt = self.dir / "lt.png"
        r_lt = self.invoke([
            "text", "render", "--auto-fit", "--auto-fit-padding", "10",
            "--anchor", "lt", "--text", "HELLO WORLD", "--font-size", "32", "--out", out_lt,
        ], 0)
        self.assertFalse(r_lt["metrics"]["any_clipped"])
        # Replaying auto-fit recipe with longer text must expand cleanly without clipping.
        out_long = self.dir / "long.png"
        r_long = self.invoke([
            "text", "render", "--recipe", r_lt["json_out"],
            "--text", "HELLO WORLD EXTENDED LONG TITLE", "--out", out_long,
        ], 0)
        self.assertFalse(r_long["metrics"]["any_clipped"])
        self.assertGreater(r_long["canvas_size"][0], r_lt["canvas_size"][0])

        # Multi-layer auto-fit must compute union of all placed layers.
        spec = self.dir / "multi_af.json"
        spec.write_text(json.dumps({
            "auto_fit": True,
            "auto_fit_padding": 10,
            "layers": [
                {"text": "A", "font_size": 24, "pos": [20, 20], "anchor": "lt"},
                {"text": "B", "font_size": 24, "pos": [200, 140], "anchor": "lt"},
            ],
        }), encoding="utf-8")
        out_m = self.dir / "multi_af_out.png"
        r_m = self.invoke(["text", "render", "--spec", spec, "--out", out_m], 0)
        self.assertFalse(r_m["metrics"]["any_clipped"])
        self.assertGreater(r_m["canvas_size"][0], 180)
        self.assertGreater(r_m["canvas_size"][1], 120)

        # Contradictory flags and preserve mode on transparent canvas must fail cleanly.
        self.assertEqual(self.invoke([
            "text", "render", "--auto-fit", "--canvas-size", "200", "200",
            "--text", "X", "--out", self.out,
        ], 1)["status"], "error")
        self.assertEqual(self.invoke([
            "text", "render", "--auto-fit", "--base-alpha-mode", "preserve",
            "--text", "X", "--out", self.out,
        ], 1)["status"], "error")

    def test_text_negative_spacing_vertical_and_malformed_recipes(self):
        # Tight vertical W and negative letter spacing must not clip glyphs internally.
        out_v = self.dir / "vert_w.png"
        rv = self.invoke([
            "text", "render", "--auto-fit", "--auto-fit-padding", "4",
            "--direction", "vertical", "--line-spacing", "0.5",
            "--text", "W", "--font-size", "96", "--out", out_v,
        ], 0)
        out_h = self.dir / "horiz_w.png"
        rh = self.invoke([
            "text", "render", "--auto-fit", "--auto-fit-padding", "4",
            "--text", "W", "--font-size", "96", "--out", out_h,
        ], 0)
        self.assertEqual(rv["canvas_size"][0], rh["canvas_size"][0])

        # Raw recipe overrides: --text must win over recipe text_file; --pos-frac must win over recipe pos.
        tf = self.dir / "old.txt"
        tf.write_text("OLD", encoding="utf-8")
        raw_rec = self.dir / "raw_rec.json"
        raw_rec.write_text(json.dumps({
            "original": str(self.base),
            "text_file": str(tf),
            "pos": [10, 10],
            "font_size": 24,
        }), encoding="utf-8")
        over_out = self.dir / "over.png"
        r_over = self.invoke([
            "text", "render", "--recipe", raw_rec, "--text", "NEW",
            "--pos-frac", "0.5", "0.5", "--out", over_out,
        ], 0)
        self.assertEqual(r_over["layers"][0]["lines"], ["NEW"])
        self.assertEqual(r_over["layers"][0]["anchor_xy"], [160.0, 100.0])

        # Multi-layer recipe rejects ambiguous single-layer CLI overrides.
        ml_rec = self.dir / "ml_rec.json"
        ml_rec.write_text(json.dumps({
            "original": str(self.base),
            "layers": [
                {"text": "A", "font_size": 24, "pos": [60, 60]},
                {"text": "B", "font_size": 24, "pos": [180, 60]},
            ],
        }), encoding="utf-8")
        self.assertEqual(self.invoke([
            "text", "render", "--recipe", ml_rec, "--text", "C", "--out", self.out,
        ], 1)["status"], "error")

        # Malformed recipe types & invalid color/weight/shadow-offset must return JSON error (exit 1), never TypeError.
        for bad_obj in (
            {"auto_fit": True, "layers": [None]},
            {"auto_fit": True, "text": "A", "font": 123},
            {"auto_fit": True, "text": "A", "text_file": 2},
            {"auto_fit": True, "text": "A", "color": "#-1FF00"},
            {"auto_fit": True, "text": "A", "weight": "-100"},
            {"auto_fit": True, "text": "A", "shadow_offset": [9999, 0]},
        ):
            with self.subTest(bad_obj=bad_obj):
                bp = self.dir / "bad_type.json"
                bp.write_text(json.dumps(bad_obj), encoding="utf-8")
                res = self.invoke(["text", "render", "--recipe", bp, "--out", self.out], 1)
                self.assertEqual(res["status"], "error")


class FontManagerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = ROOT / "temp"
        if not cls.scratch.exists():
            cls.scratch.mkdir()
            cls.addClassCleanup(cls.scratch.rmdir)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=self.scratch)
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.font_dir = self.dir / "os_fonts"

    def invoke_cli(self, args, code):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            status = cli.main(list(map(str, args)))
        self.assertEqual(status, code, stdout.getvalue())
        return json.loads(stdout.getvalue(), parse_constant=self.fail)

    def _real_system_font(self) -> tuple[Path, str]:
        import install_fonts as fm
        resolved = fm.resolve_font_spec(None, text="Hello")
        return Path(resolved["path"]), resolved["family"]

    def test_catalog_file_matches_builtin_and_presets_valid(self):
        import install_fonts as fm
        ref_path = ROOT / "skills" / "image-compose-cli" / "references" / "open-source-fonts.json"
        disk_cat = json.loads(ref_path.read_text(encoding="utf-8"))
        self.assertEqual(disk_cat["description"], fm.BUILTIN_CATALOG["description"])
        self.assertEqual(disk_cat["fonts"], fm.BUILTIN_CATALOG["fonts"])
        self.assertEqual(disk_cat["presets"], fm.BUILTIN_CATALOG["presets"])
        font_ids = {f["id"] for f in disk_cat["fonts"]}
        self.assertEqual(len(font_ids), len(disk_cat["fonts"]))
        for pid, pinfo in disk_cat["presets"].items():
            for fid in pinfo["fonts"]:
                self.assertIn(fid, font_ids, f"Preset {pid} references unknown font {fid}")

    def test_fonts_check_search_invariance_and_exact_family_matching(self):
        import install_fonts as fm
        with patch.object(fm, "get_system_font_dirs", return_value=[]):
            chk = self.invoke_cli(["fonts", "check", "--lang", "all", "--dir", self.font_dir], 0)
            self.assertEqual(chk["status"], "ok")
            self.assertEqual(chk["open_source_installed_count"], 0)
            self.assertEqual(chk["open_source_total_count"], 10)
            self.assertIn("quick", chk["presets"])
            self.assertIn("--mirror", chk["install_commands"]["mirror_preset"])
            self.assertIn("mirror", chk["agent_guidance"].lower())
            self.assertIn("cjk_highlights", chk["system_fonts_summary"])

        # Exact matching: "Roboto Mono" must NOT satisfy catalog entry "roboto",
        # while a real valid font matching "inter" must remain counted even with --search.
        real_path, real_family = self._real_system_font()
        fake_sys = self.dir / "sys_fonts"
        fake_sys.mkdir()
        # Write a valid SFNT file named RobotoMono-Regular.ttf and patch its inspected family to Roboto Mono.
        mono_path = fake_sys / "RobotoMono-Regular.ttf"
        mono_path.write_bytes(real_path.read_bytes())
        inter_path = fake_sys / "Inter-Regular.ttf"
        inter_path.write_bytes(real_path.read_bytes())

        orig_inspect = fm._inspect_sfnt_file

        def _fake_inspect(p: Path):
            info = orig_inspect(p)
            if info is None:
                return None
            if p.name == "RobotoMono-Regular.ttf":
                return {**info, "family": "Roboto Mono", "is_variable": False}
            if p.name == "Inter-Regular.ttf":
                return {**info, "family": "Inter", "is_variable": True}
            return info

        with patch.object(fm, "get_system_font_dirs", return_value=[fake_sys]), \
             patch.object(fm, "_inspect_sfnt_file", side_effect=_fake_inspect):
            chk_all = self.invoke_cli(["fonts", "check", "--lang", "all", "--dir", self.font_dir], 0)
            by_id = {f["id"]: f for f in chk_all["open_source_fonts"]}
            self.assertFalse(by_id["roboto"]["installed"])
            self.assertTrue(by_id["inter"]["installed"])
            self.assertEqual(by_id["inter"]["installed_source"], "system")
            self.assertTrue(by_id["inter"]["installed_is_variable"])
            # --search must NOT alter open_source_installed_count.
            chk_search = self.invoke_cli(["fonts", "check", "--lang", "all", "--search", "oswald", "--dir", self.font_dir], 0)
            self.assertEqual(chk_search["open_source_installed_count"], 1)

        lst = self.invoke_cli(["fonts", "list", "--lang", "en", "--dir", self.font_dir], 0)
        self.assertEqual(lst["status"], "ok")
        self.assertTrue(all("Latin" in f["scripts"] and "CJK-SC" not in f["scripts"] for f in lst["open_source_fonts"]))

    def test_mirror_url_transform_and_scheme_validation(self):
        import install_fonts as fm
        raw = "https://raw.githubusercontent.com/google/fonts/main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf"
        self.assertEqual(fm.apply_mirror_url(raw, None), raw)
        self.assertEqual(
            fm.apply_mirror_url(raw, "https://mirror.example/"),
            "https://mirror.example/" + raw,
        )
        self.assertEqual(
            fm.apply_mirror_url(raw, "https://cdn.example/proxy?u={url}"),
            "https://cdn.example/proxy?u=" + raw,
        )
        self.assertEqual(
            fm.apply_mirror_url(raw, "https://raw-mirror.example/{path}"),
            "https://raw-mirror.example/google/fonts/main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf",
        )
        for bad_mirror in ("file:///etc/passwd#", "ftp://mirror.example/", "https://m.example/{url}/{path}"):
            with self.subTest(bad_mirror=bad_mirror), self.assertRaises(ValueError):
                fm.apply_mirror_url(raw, bad_mirror)

    def test_install_validation_incomplete_read_and_non_utf8_stdout(self):
        import http.client
        import install_fonts as fm
        import urllib.error

        real_font_path, real_family = self._real_system_font()
        real_bytes = real_font_path.read_bytes()

        # 1. Dry-run with mirror makes no filesystem writes and redacts query credentials.
        with patch.object(fm, "get_system_font_dirs", return_value=[]):
            dry = self.invoke_cli([
                "fonts", "install", "--install", "inter",
                "--dir", self.font_dir, "--mirror", "https://user:secret@mirror.example/?token=abc", "--dry-run",
            ], 0)
            self.assertEqual(dry["status"], "dry_run")
            self.assertNotIn("secret", dry["planned"][0]["effective_url"])
            self.assertNotIn("token=abc", dry["planned"][0]["effective_url"])
            self.assertFalse(self.font_dir.exists())

        class _FakeResp:
            def __init__(self, payload: bytes, content_length: int | None = None, fail_after_first: bool = False):
                self._bio = io.BytesIO(payload)
                self.status = 200
                self.headers = {"Content-Length": str(content_length)} if content_length is not None else {}
                self._fail_after_first = fail_after_first
                self._reads = 0
            def read(self, n=-1):
                self._reads += 1
                if self._fail_after_first and self._reads >= 2:
                    raise http.client.IncompleteRead(b"partial", 1024)
                return self._bio.read(n)
            def geturl(self):
                return "https://raw.githubusercontent.com/google/fonts/main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf"
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        # 2. Corrupt magic-valid zero-filled payload MUST be rejected (not poison cache).
        zero_corrupt = b"\x00\x01\x00\x00" + b"\x00" * 4096
        with patch.object(fm, "get_system_font_dirs", return_value=[]), \
             patch.object(fm.urllib.request, "urlopen", side_effect=lambda req, timeout=45: _FakeResp(zero_corrupt)):
            corrupt_res = self.invoke_cli(["fonts", "install", "--install", "inter", "--dir", self.font_dir], 1)
            self.assertEqual(corrupt_res["status"], "error")
            self.assertTrue(corrupt_res["suggest_mirror"])
            self.assertFalse((self.font_dir / "Inter[opsz,wght].ttf").exists())
            self.assertEqual(list(self.font_dir.glob("*.part")), [])

        # 3. Valid real TTF with matching catalog family installs cleanly; second run skips; truncated --force preserves good file.
        orig_load = fm.load_catalog

        def _patched_catalog():
            cat = orig_load()
            for f in cat["fonts"]:
                if f["id"] == "inter":
                    f["aliases"] = list(f.get("aliases", [])) + [real_family]
            return cat

        with patch.object(fm, "get_system_font_dirs", return_value=[]), \
             patch.object(fm, "load_catalog", side_effect=_patched_catalog):
            with patch.object(fm.urllib.request, "urlopen", side_effect=lambda req, timeout=45: _FakeResp(real_bytes, len(real_bytes))):
                ok = self.invoke_cli(["fonts", "install", "--install", "inter", "--dir", self.font_dir], 0)
                self.assertEqual(ok["status"], "ok")
                self.assertEqual(len(ok["installed"]), 1)
                installed_path = Path(ok["installed"][0]["path"])
                self.assertTrue(installed_path.is_file())
                skip = self.invoke_cli(["fonts", "install", "--install", "inter", "--dir", self.font_dir], 0)
                self.assertEqual(len(skip["skipped"]), 1)

            # Truncated --force download must fail AND preserve the existing valid font file.
            with patch.object(fm.urllib.request, "urlopen", side_effect=lambda req, timeout=45: _FakeResp(real_bytes[:4096], len(real_bytes))):
                trunc = self.invoke_cli(["fonts", "install", "--install", "inter", "--force", "--dir", self.font_dir], 1)
                self.assertEqual(trunc["status"], "error")
                self.assertEqual(installed_path.read_bytes(), real_bytes)
                self.assertEqual(list(self.font_dir.glob("*.part")), [])

            # IncompleteRead mid-stream must be caught, return structured JSON with suggest_mirror, and clean up temp file.
            with patch.object(fm.urllib.request, "urlopen", side_effect=lambda req, timeout=45: _FakeResp(real_bytes, len(real_bytes), fail_after_first=True)):
                inc = self.invoke_cli(["fonts", "install", "--install", "roboto", "--dir", self.font_dir], 1)
                self.assertEqual(inc["status"], "error")
                self.assertTrue(inc["suggest_mirror"])
                self.assertEqual(list(self.font_dir.glob("*.part")), [])

        # 4. Network timeout -> structured error + mirror prompt.
        with patch.object(fm, "get_system_font_dirs", return_value=[]), \
             patch.object(fm.urllib.request, "urlopen", side_effect=urllib.error.URLError("timed out")):
            net = self.invoke_cli(["fonts", "install", "--install", "oswald", "--dir", self.font_dir], 1)
            self.assertEqual(net["status"], "error")
            self.assertTrue(net["suggest_mirror"])
            self.assertIn("timed out", net["failed"][0]["error"])

        # 5. Narrow CP1252 stdout encoding must not crash with UnicodeEncodeError on Chinese display names.
        raw_buf = io.BytesIO()
        cp1252_stream = io.TextIOWrapper(raw_buf, encoding="cp1252", errors="strict")
        fm.emit_json({"display_name": "Noto Sans SC (思源黑体)"}, stream=cp1252_stream)
        cp1252_stream.flush()
        parsed = json.loads(raw_buf.getvalue().decode("cp1252"))
        self.assertEqual(parsed["display_name"], "Noto Sans SC (思源黑体)")


class AtmosphereTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = ROOT / "temp"
        if not cls.scratch.exists():
            cls.scratch.mkdir()
            cls.addClassCleanup(cls.scratch.rmdir)

    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="ic_atmo_", dir=self.scratch)
        self.tmp = Path(self._td.name)
        self.addCleanup(self._td.cleanup)

    def invoke_cli(self, argv, expected_code=0):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main([str(a) for a in argv])
        self.assertEqual(code, expected_code, buf.getvalue())
        return json.loads(buf.getvalue())

    def _make_synthetic_scene(self) -> Path:
        # Synthetic 320x420 RGB scene: cool dark-blue upper backdrop, ivory-white cloth strips on sides,
        # warm light skin torso in center with dark thin contour lines and a bright specular dot.
        arr = np.zeros((420, 320, 3), dtype=np.uint8)
        arr[:, :] = (24, 42, 82)  # cool night blue
        arr[120:, 20:95] = (242, 236, 224)  # ivory cloth left
        arr[120:, 225:300] = (242, 236, 224)  # ivory cloth right
        arr[140:380, 100:220] = (244, 214, 198)  # warm fair skin
        arr[140:380, 100:102] = (55, 38, 32)  # dark contour line
        arr[200:212, 154:166] = (254, 250, 248)  # bright specular highlight
        path = self.tmp / "scene.png"
        Image.fromarray(arr).save(path)
        return path

    def test_atmosphere_preview_render_replay_and_lossless_audit(self):
        src = self._make_synthetic_scene()
        spec = {
            "flushes": [
                {
                    "center": [160, 220],
                    "radius": [52, 42],
                    "color": "#FF6476",
                    "strength": 0.45,
                    "mode": "subsurface",
                    "chroma_gate": "warm-skin",
                    "highlight_protect": 0.7,
                    "lineart_protect": 0.9,
                }
            ],
            "wisps": [
                {
                    "origin": [130, 150],
                    "height": 110,
                    "width": 55,
                    "drift_x": -12,
                    "opacity": 0.35,
                    "strands": 4,
                    "seed": 42,
                }
            ],
            "bloom": {
                "strength": 0.14,
                "radius": 18.0,
                "threshold": 0.65,
                "color": "#FFD4C8",
                "chroma_gate": "warm-skin",
                "roi": [95, 135, 225, 385],
            },
            "occluders": [[[140, 155], [180, 155], [180, 185], [140, 185]]],
            "occluder_feather": 0.0,
        }
        spec_path = self.tmp / "spec.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")

        prev_out = self.tmp / "prev.png"
        prev = self.invoke_cli([
            "atmosphere", "preview",
            "--original", src,
            "--spec", spec_path,
            "--out", prev_out,
        ], 0)
        self.assertEqual(prev["status"], "ok")
        self.assertTrue(prev_out.is_file())
        self.assertEqual(prev["metrics"]["flush_count"], 1)
        self.assertEqual(prev["metrics"]["wisp_count"], 1)
        self.assertTrue(prev["metrics"]["bloom_active"])

        rend_out = self.tmp / "final.png"
        mask_out = self.tmp / "final_mask.png"
        rend = self.invoke_cli([
            "atmosphere", "render",
            "--recipe", prev["json_out"],
            "--out", rend_out,
            "--mask-out", mask_out,
        ], 0)
        self.assertEqual(rend["metrics"]["full_pixels_changed_outside_alpha"], 0)
        self.assertGreater(rend["metrics"]["total_pixels_modified"], 500)

        # Determinism: second render from same recipe must produce identical SHA-256.
        rend2_out = self.tmp / "final2.png"
        rend2 = self.invoke_cli([
            "atmosphere", "render",
            "--recipe", prev["json_out"],
            "--out", rend2_out,
        ], 0)
        self.assertEqual(rend["hashes"]["output_sha256"], rend2["hashes"]["output_sha256"])

        base_arr = np.asarray(Image.open(src))
        out_arr = np.asarray(Image.open(rend_out))
        # Occluder interior must be strictly unchanged.
        self.assertTrue(np.array_equal(base_arr[160:180, 145:175], out_arr[160:180, 145:175]))
        # Warm-skin flush must redden the skin center (R-G increases) without tinting distant blue backdrop or ivory cloth.
        skin_before = base_arr[225, 160].astype(np.int32)
        skin_after = out_arr[225, 160].astype(np.int32)
        self.assertGreater(int(skin_after[0] - skin_after[1]), int(skin_before[0] - skin_before[1]) + 4)
        self.assertTrue(np.array_equal(base_arr[350, 50], out_arr[350, 50]))
        # Rising vapor wisp should brighten the dark-blue backdrop above origin (x=125, y=90).
        self.assertGreater(float(out_arr[70:120, 100:155].mean()), float(base_arr[70:120, 100:155].mean()) + 1.0)

    def test_atmosphere_rejects_invalid_options_and_path_collisions(self):
        src = self._make_synthetic_scene()
        bad_spec = self.tmp / "bad.json"
        bad_spec.write_text(json.dumps({"flushes": [{"center": [10, 10], "radius": [20, 20], "unknown_key": 1}]}), encoding="utf-8")
        res = self.invoke_cli(["atmosphere", "render", "--original", src, "--spec", bad_spec, "--out", self.tmp / "x.png"], 1)
        self.assertEqual(res["status"], "error")
        self.assertIn("Unknown option", res["error"])

        ok_spec = self.tmp / "ok.json"
        ok_spec.write_text(json.dumps({"flushes": [], "wisps": []}), encoding="utf-8")
        # Output path must not collide with original or spec.
        col = self.invoke_cli(["atmosphere", "render", "--original", src, "--spec", ok_spec, "--out", src], 1)
        self.assertEqual(col["status"], "error")

    def test_atmosphere_v2_terminator_wetness_gap_wisp_and_ambient_haze(self):
        # Synthetic scene with a smooth light-to-shadow gradient on warm skin so terminator & wetness can be verified.
        arr = np.zeros((320, 280, 3), dtype=np.uint8)
        arr[:, :] = (20, 36, 70)  # dark cool backdrop
        yy, xx = np.mgrid[60:280, 60:220]
        # Left side lit, right side shaded across x=140
        lit = np.clip((155.0 - xx) / 30.0, 0.0, 1.0)
        r = 248.0 * lit + 205.0 * (1.0 - lit)
        g = 220.0 * lit + 170.0 * (1.0 - lit)
        b = 204.0 * lit + 158.0 * (1.0 - lit)
        arr[60:280, 60:220, 0] = np.rint(r).astype(np.uint8)
        arr[60:280, 60:220, 1] = np.rint(g).astype(np.uint8)
        arr[60:280, 60:220, 2] = np.rint(b).astype(np.uint8)
        src = self.tmp / "grad_skin.png"
        Image.fromarray(arr).save(src)

        spec = {
            "terminator": {
                "strength": 0.45,
                "sigma": 12.0,
                "gain": 6.0,
                "color": "#FF6A45",
                "chroma_gate": "warm-skin",
                "zones": [{"center": [140, 170], "radius": [75, 100]}],
            },
            "wetness": {
                "darken": 0.04,
                "sat_boost": 0.16,
                "spec_boost": 0.30,
                "spec_threshold": 0.78,
                "chroma_gate": "warm-skin",
                "roi": [55, 55, 225, 285],
            },
            "wisps": [
                {
                    "origin": [100, 100],
                    "gap": 24.0,
                    "height": 70.0,
                    "width": 45.0,
                    "opacity": 0.35,
                    "breakup": 0.4,
                    "seed": 7,
                }
            ],
            "ambient_haze": {
                "strength": 0.08,
                "color": "#DDE8F8",
                "max_luma": 0.35,
                "luma_feather": 0.10,
                "roi": [0, 0, 280, 120],
            },
        }
        spec_path = self.tmp / "v2_spec.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        out_png = self.tmp / "v2_out.png"
        rep = self.invoke_cli(["atmosphere", "render", "--original", src, "--spec", spec_path, "--out", out_png], 0)
        self.assertTrue(rep["metrics"]["terminator_active"])
        self.assertTrue(rep["metrics"]["wetness_active"])
        self.assertTrue(rep["metrics"]["ambient_haze_active"])
        self.assertEqual(rep["metrics"]["full_pixels_changed_outside_alpha"], 0)

        base_a = np.asarray(Image.open(src), dtype=np.float32)
        out_a = np.asarray(Image.open(out_png), dtype=np.float32)
        # Shadow-transition column near x=150 should gain warm chroma (R-B increases) vs original.
        self.assertGreater(
            float((out_a[130:210, 148:158, 0] - out_a[130:210, 148:158, 2]).mean()),
            float((base_a[130:210, 148:158, 0] - base_a[130:210, 148:158, 2]).mean()) + 3.0,
        )
        # Shaded non-specular wet skin near x=190 should slightly darken while raising warm saturation (R-B).
        self.assertLess(float(out_a[130:210, 185:205].mean()), float(base_a[130:210, 185:205].mean()) - 1.0)
        self.assertGreater(
            float((out_a[130:210, 185:205, 0] - out_a[130:210, 185:205, 2]).mean()),
            float((base_a[130:210, 185:205, 0] - base_a[130:210, 185:205, 2]).mean()) + 1.5,
        )
        # Lit skin plane near x=80 should gain bright specular lift without being dragged down by diffuse darkening.
        self.assertGreater(float(out_a[130:210, 75:95].mean()), float(base_a[130:210, 75:95].mean()) + 1.0)
        # Dark top backdrop (roi y<120) should brighten via ambient_haze while bottom backdrop (y>290) stays unchanged.
        self.assertGreater(float(out_a[10:40, 10:40].mean()), float(base_a[10:40, 10:40].mean()) + 2.0)
        self.assertTrue(np.array_equal(base_a[295:315, 10:40], out_a[295:315, 10:40]))

    def test_atmosphere_v3_gloss_droplets_and_rim_lossless(self):
        src = self._make_synthetic_scene()
        spec = {
            "gloss": [
                {
                    "points": [[115, 190], [140, 215], [168, 225]],
                    "width": 10.0,
                    "opacity": 0.65,
                    "sharpness": 3.0,
                    "asymmetry": 0.4,
                    "breakup": 0.25,
                    "contrast_dip": 0.06,
                    "chroma_gate": "warm-skin",
                    "seed": 3,
                }
            ],
            "droplets": [
                {
                    "center": [195, 235],
                    "radius": [4.5, 6.5],
                    "opacity": 0.85,
                    "trail_length": 36.0,
                    "trail_drift": -3.0,
                    "chroma_gate": "warm-skin",
                }
            ],
            "rim": {
                "strength": 0.35,
                "color": "#CFE6FF",
                "sigma": 6.0,
                "gain": 5.5,
                "side": "left",
                "chroma_gate": "warm-skin",
            },
        }
        spec_path = self.tmp / "v3_spec.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        prev_png = self.tmp / "v3_prev.png"
        out_png = self.tmp / "v3_out.png"
        prev = self.invoke_cli(["atmosphere", "preview", "--original", src, "--spec", spec_path, "--out", prev_png], 0)
        self.assertEqual(prev["metrics"]["gloss_count"], 1)
        self.assertEqual(prev["metrics"]["droplet_count"], 1)
        self.assertTrue(prev["metrics"]["rim_active"])
        rep = self.invoke_cli(["atmosphere", "render", "--recipe", prev["json_out"], "--out", out_png], 0)
        self.assertEqual(rep["metrics"]["full_pixels_changed_outside_alpha"], 0)
        base_a = np.asarray(Image.open(src), dtype=np.float32)
        out_a = np.asarray(Image.open(out_png), dtype=np.float32)
        # Gloss ribbon center near (140, 215) must visibly brighten over pale skin.
        self.assertGreater(float(out_a[212:219, 137:144].mean()), float(base_a[212:219, 137:144].mean()) + 3.0)
        # Droplet patch around (195, 235) must exhibit both dark shadow and bright highlight modulation.
        patch_diff = out_a[226:246, 187:203] - base_a[226:246, 187:203]
        self.assertGreater(float(patch_diff.max()), 4.0)
        self.assertLess(float(patch_diff.min()), -4.0)
        # Distant backdrop outside skin must stay untouched.
        self.assertTrue(np.array_equal(base_a[10:40, 10:40], out_a[10:40, 10:40]))

    def test_atmosphere_edge_cases_validation_rgba_linear_mask_and_replay(self):
        # P1-1 regression: tall wisp near top edge (low max density <= 1e-4) must not raise IndexError.
        tiny = self.tmp / "tiny64.png"
        Image.new("RGB", (64, 64), (20, 30, 60)).save(tiny)
        wisp_edge = self.tmp / "wisp_edge.json"
        wisp_edge.write_text(json.dumps({"wisps": [{"origin": [32, 1], "height": 512}]}), encoding="utf-8")
        rep_w = self.invoke_cli(["atmosphere", "render", "--original", tiny, "--spec", wisp_edge, "--out", self.tmp / "w_out.png"], 0)
        self.assertEqual(rep_w["metrics"]["full_pixels_changed_outside_alpha"], 0)

        # P1-2 regression: source-over is explicitly rejected; RGBA preserve leaves alpha==0 untouched.
        rgba_src = self.tmp / "rgba.png"
        rgba_arr = np.zeros((80, 80, 4), dtype=np.uint8)
        rgba_arr[20:60, 20:60] = (40, 40, 60, 180)
        Image.fromarray(rgba_arr, mode="RGBA").save(rgba_src)
        bad_alpha = self.tmp / "bad_alpha.json"
        bad_alpha.write_text(json.dumps({"base_alpha_mode": "source-over", "ambient_haze": {"strength": 0.5}}), encoding="utf-8")
        res_a = self.invoke_cli(["atmosphere", "render", "--original", rgba_src, "--spec", bad_alpha, "--out", self.tmp / "ra.png"], 1)
        self.assertIn("preserve", res_a["error"])

        ok_rgba = self.tmp / "ok_rgba.json"
        ok_rgba.write_text(json.dumps({"blend_space": "linear", "ambient_haze": {"strength": 0.4, "max_luma": 0.8}}), encoding="utf-8")
        rgba_out = self.tmp / "rgba_out.png"
        rep_rgba = self.invoke_cli(["atmosphere", "render", "--original", rgba_src, "--spec", ok_rgba, "--out", rgba_out], 0)
        self.assertEqual(rep_rgba["metrics"]["full_pixels_changed_outside_alpha"], 0)
        out_rgba_arr = np.asarray(Image.open(rgba_out))
        self.assertTrue(np.array_equal(out_rgba_arr[..., 3], rgba_arr[..., 3]))
        self.assertTrue(np.array_equal(out_rgba_arr[:15, :15], rgba_arr[:15, :15]))
        # Replay directly from render report JSON must match SHA-256 identically.
        rgba_replay = self.tmp / "rgba_replay.png"
        rep_replay = self.invoke_cli(["atmosphere", "render", "--recipe", rep_rgba["json_out"], "--out", rgba_replay], 0)
        self.assertEqual(rep_rgba["hashes"]["output_sha256"], rep_replay["hashes"]["output_sha256"])

        # P1-3 regression: falsy non-list containers & invalid occluders + --occluder must cleanly return exit 1.
        for bad_payload in [
            {"gloss": {}},
            {"droplets": 0},
            {"flushes": ""},
            {"wisps": {}},
            {"occluders": False},
        ]:
            bp = self.tmp / "bad_list.json"
            bp.write_text(json.dumps(bad_payload), encoding="utf-8")
            err = self.invoke_cli(["atmosphere", "render", "--original", tiny, "--spec", bp, "--out", self.tmp / "bl.png"], 1)
            self.assertEqual(err["status"], "error")
        occ_int = self.tmp / "occ_int.json"
        occ_int.write_text(json.dumps({"occluders": 1}), encoding="utf-8")
        err_occ = self.invoke_cli(
            ["atmosphere", "render", "--original", tiny, "--spec", occ_int, "--occluder", "0,0;20,0;20,20", "--out", self.tmp / "bo.png"],
            1,
        )
        self.assertIn("occluders", err_occ["error"])

        # P2-1 regression: translucent color alpha rejected; tiny gloss opacity leaves canvas untouched.
        bad_col = self.tmp / "bad_col.json"
        bad_col.write_text(json.dumps({"flushes": [{"center": [32, 32], "radius": [16, 16], "color": "#FF000000", "mode": "tint"}]}), encoding="utf-8")
        err_col = self.invoke_cli(["atmosphere", "render", "--original", tiny, "--spec", bad_col, "--out", self.tmp / "bc.png"], 1)
        self.assertIn("opaque RGB", err_col["error"])

        src = self._make_synthetic_scene()
        tiny_gloss = self.tmp / "tiny_gloss.json"
        tiny_gloss.write_text(json.dumps({"gloss": [{"points": [[120, 190], [170, 220]], "opacity": 0.0001, "contrast_dip": 0.08}]}), encoding="utf-8")
        tg_out = self.tmp / "tg.png"
        rep_tg = self.invoke_cli(["atmosphere", "render", "--original", src, "--spec", tiny_gloss, "--out", tg_out], 0)
        self.assertEqual(rep_tg["metrics"]["total_pixels_modified"], 0)
        self.assertTrue(np.array_equal(np.asarray(Image.open(src)), np.asarray(Image.open(tg_out))))

        # External --mask restricts edits strictly inside white half.
        ext_mask = self.tmp / "ext_mask.png"
        m_arr = np.zeros((420, 320), dtype=np.uint8)
        m_arr[:, :160] = 255
        Image.fromarray(m_arr, mode="L").save(ext_mask)
        haze_sp = self.tmp / "haze_sp.json"
        haze_sp.write_text(json.dumps({"ambient_haze": {"strength": 0.35, "max_luma": 0.8}}), encoding="utf-8")
        m_out = self.tmp / "m_out.png"
        rep_m = self.invoke_cli(["atmosphere", "render", "--original", src, "--spec", haze_sp, "--mask", ext_mask, "--out", m_out], 0)
        self.assertEqual(rep_m["metrics"]["full_pixels_changed_outside_alpha"], 0)
        self.assertTrue(np.array_equal(np.asarray(Image.open(src))[:, 160:], np.asarray(Image.open(m_out))[:, 160:]))


if __name__ == "__main__":
    unittest.main()
