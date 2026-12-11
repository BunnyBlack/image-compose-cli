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


if __name__ == "__main__":
    unittest.main()
