from ._image_support import *


class TestAdjustments(ImageTestCase):
    def test_basic_adjustments(self):
        # Test White Balance
        res = adjust_white_balance(self.img, temp=20.0, tint=-10.0)
        self.assertIsInstance(res, Image.Image)

        # Test Soft Clip
        res = soft_clip(self.img, knee=10.0)
        self.assertIsInstance(res, Image.Image)

        # Test Levels
        res = adjust_levels(self.img, shadows=10.0, midtones=1.2, highlights=240.0)
        self.assertIsInstance(res, Image.Image)

        # Test Exposure
        res = adjust_exposure(self.img, ev=1.5)
        self.assertIsInstance(res, Image.Image)

        # Test Saturation
        res = adjust_saturation(self.img, factor=1.5)
        self.assertIsInstance(res, Image.Image)

        # Test Contrast
        res = adjust_contrast(self.img, factor=0.8)
        self.assertIsInstance(res, Image.Image)

    def test_saturation_boost_preserves_luminance_without_hard_clipping(self):
        w, h = 48, 32
        x = np.linspace(0.0, 1.0, w)
        y = np.linspace(0.0, 1.0, h)
        xx, yy = np.meshgrid(x, y)
        arr = np.stack(
            [
                70.0 + 180.0 * xx,
                45.0 + 175.0 * yy,
                55.0 + 110.0 * (1.0 - xx),
            ],
            axis=-1,
        ).astype(np.uint8)
        img = Image.fromarray(arr)

        res = adjust_saturation(img, factor=2.0)
        before = np.asarray(img, dtype=np.float64)
        after = np.asarray(res, dtype=np.float64)
        before_lum = 0.299 * before[..., 0] + 0.587 * before[..., 1] + 0.114 * before[..., 2]
        after_lum = 0.299 * after[..., 0] + 0.587 * after[..., 1] + 0.114 * after[..., 2]
        clipped = np.mean(np.any((after <= 1.0) | (after >= 254.0), axis=-1))

        self.assertEqual(res.mode, "RGB")
        self.assertLess(float(np.mean(np.abs(before_lum - after_lum))), 1.0)
        self.assertEqual(float(clipped), 0.0)

    def test_linear_light_exposure_is_monotonic(self):
        arr = np.tile(np.linspace(8, 230, 96, dtype=np.float64), (48, 1))
        rgb = np.stack([arr, arr * 0.82, arr * 0.55], axis=-1)
        img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
        low = np.asarray(adjust_exposure(img, ev=-1.0), dtype=np.float64)
        base = np.asarray(adjust_exposure(img, ev=0.0), dtype=np.float64)
        high = np.asarray(adjust_exposure(img, ev=1.0), dtype=np.float64)
        self.assertLess(float(low.mean()), float(base.mean()))
        self.assertGreater(float(high.mean()), float(base.mean()))
        self.assertEqual(adjust_exposure(img, ev=1.0).mode, "RGB")

    def test_white_balance_is_linear_light_and_clip_safe(self):
        ramp = np.tile(np.linspace(120.0, 250.0, 96), (48, 1))
        img = Image.fromarray(np.clip(np.stack([ramp, ramp * 0.92, ramp * 0.85], axis=-1), 0, 255).astype(np.uint8))
        res = adjust_white_balance(img, temp=35.0, tint=-18.0)
        arr = np.asarray(res, dtype=np.float64)
        before = np.asarray(img, dtype=np.float64)
        clipped = np.mean(np.any((arr <= 1.0) | (arr >= 254.0), axis=-1))
        self.assertEqual(res.mode, "RGB")
        self.assertEqual(float(clipped), 0.0)
        self.assertGreater(
            float(arr[..., 0].mean() - arr[..., 2].mean()), float(before[..., 0].mean() - before[..., 2].mean())
        )

    def test_exposure_preserves_highlight_headroom(self):
        ramp = np.tile(np.linspace(8.0, 250.0, 96), (48, 1))
        img = Image.fromarray(np.clip(np.stack([ramp, ramp * 0.85, ramp * 0.6], axis=-1), 0, 255).astype(np.uint8))
        bright = np.asarray(adjust_exposure(img, ev=2.0), dtype=np.float64)
        dark = np.asarray(adjust_exposure(img, ev=-1.0), dtype=np.float64)
        self.assertLessEqual(float(bright.max()), 253.0)
        self.assertEqual(float(np.mean(np.any(bright >= 254.0, axis=-1))), 0.0)
        self.assertLess(float(dark.mean()), float(np.asarray(img, dtype=np.float64).mean()))

    def test_lab_gamut_mapping_preserves_lightness_and_hue(self):
        lab = np.array([[[60.0, 92.0, -80.0]]])
        mapped = _lab_to_rgb_gamut_mapped(lab)
        self.assertLessEqual(int(mapped.max()), 253)
        back = rgb_to_lab(np.asarray(mapped, dtype=np.float64) / 255.0)
        hue_in = np.degrees(np.arctan2(lab[0, 0, 2], lab[0, 0, 1]))
        hue_out = np.degrees(np.arctan2(back[0, 0, 2], back[0, 0, 1]))
        self.assertLess(abs(float(back[0, 0, 0]) - 60.0), 1.5)
        self.assertLess(abs(hue_out - hue_in), 2.0)
        self.assertLess(float(np.hypot(back[0, 0, 1], back[0, 0, 2])), float(np.hypot(92.0, -80.0)))

    def test_skin_weight_is_continuous_and_selective(self):
        from eikona.image_processing import _rgb_to_oklab, _skin_weight_oklab

        palette = np.array([[[205, 148, 112], [255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128]]])
        weights = _skin_weight_oklab(_rgb_to_oklab(palette.astype(np.float64) / 255.0))[0]
        self.assertGreater(float(weights[0]), 0.4)
        for idx in range(1, 5):
            self.assertLess(float(weights[idx]), 0.05)

    def test_hsl_targets_only_selected_hue(self):
        img = Image.new("RGB", (64, 32), (230, 40, 40))
        img.paste(Image.new("RGB", (32, 32), (40, 60, 230)), (32, 0))
        out = np.asarray(adjust_hsl(img, "Red", h_shift=40.0, s_scale=0.0, l_scale=0.0), dtype=np.float64)
        before = np.asarray(img, dtype=np.float64)
        self.assertGreater(float(np.abs(out[:, :32] - before[:, :32]).mean()), 5.0)
        self.assertLess(float(np.abs(out[:, 32:] - before[:, 32:]).mean()), 2.0)

    def test_hsl_saturation_leaves_neutrals_untouched(self):
        img = Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8))
        out = np.asarray(adjust_hsl(img, "Red", h_shift=45.0, s_scale=0.8, l_scale=0.0), dtype=np.float64)
        self.assertLess(float(np.abs(out - 128.0).max()), 3.0)

    def test_contrast_boost_increases_luma_contrast_without_hard_clipping(self):
        w, h = 48, 32
        x = np.linspace(0.0, 1.0, w)
        y = np.linspace(0.0, 1.0, h)
        xx, yy = np.meshgrid(x, y)
        arr = np.stack(
            [
                35.0 + 205.0 * xx,
                55.0 + 160.0 * yy,
                80.0 + 120.0 * (1.0 - xx * yy),
            ],
            axis=-1,
        ).astype(np.uint8)
        img = Image.fromarray(arr)

        res = adjust_contrast(img, factor=1.6)
        before = np.asarray(img, dtype=np.float64)
        after = np.asarray(res, dtype=np.float64)
        before_lum = 0.299 * before[..., 0] + 0.587 * before[..., 1] + 0.114 * before[..., 2]
        after_lum = 0.299 * after[..., 0] + 0.587 * after[..., 1] + 0.114 * after[..., 2]
        clipped = np.mean(np.any((after <= 1.0) | (after >= 254.0), axis=-1))

        self.assertEqual(res.mode, "RGB")
        self.assertGreater(float(np.std(after_lum)), float(np.std(before_lum)))
        self.assertEqual(float(clipped), 0.0)

    def test_smart_sharpness_boosts_edges_and_leaves_flat_fields_clean(self):
        arr = np.zeros((48, 64, 3), dtype=np.uint8)
        arr[:, :32] = (92, 104, 116)
        arr[:, 32:] = (156, 168, 180)
        img = Image.fromarray(arr)

        res = adjust_sharpness(img, factor=2.4)
        before = np.asarray(img.convert("L"), dtype=np.float64)
        after = np.asarray(res.convert("L"), dtype=np.float64)
        before_edge = np.abs(np.diff(before, axis=1)).mean()
        after_edge = np.abs(np.diff(after, axis=1)).mean()
        flat_delta = np.abs(np.asarray(res, dtype=np.int16)[:, :18] - arr[:, :18].astype(np.int16)).max()

        self.assertEqual(res.mode, "RGB")
        self.assertGreater(after_edge, before_edge)
        self.assertLessEqual(int(flat_delta), 1)

    def test_sharpness_halo_is_bounded_at_hard_edges(self):
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[:, :32] = (60, 60, 60)
        arr[:, 32:] = (200, 200, 200)
        img = Image.fromarray(arr)
        out = np.asarray(adjust_sharpness(img, factor=3.0).convert("L"), dtype=np.float64)
        before = np.asarray(img.convert("L"), dtype=np.float64)
        span = float(before.max()) - float(before.min())
        self.assertLessEqual(float(out.max()), float(before.max()) + 0.20 * span)
        self.assertGreaterEqual(float(out.min()), float(before.min()) - 0.20 * span)

    def test_denoise_cleans_chroma_more_than_luma(self):
        rng = np.random.default_rng(7)
        base = np.full((64, 64, 3), (150.0, 120.0, 90.0))
        noisy = np.clip(base + rng.normal(0.0, 12.0, base.shape), 0, 255).astype(np.uint8)
        img = Image.fromarray(noisy)
        out = np.asarray(apply_denoise(img, 0.8), dtype=np.float64)

        def luma_std(a):
            return float(np.std(0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]))

        def chroma_std(a):
            return float(np.std(a[..., 0] - a[..., 1]) + np.std(a[..., 2] - a[..., 1]))

        before = np.asarray(img, dtype=np.float64)
        luma_ratio = luma_std(out) / max(luma_std(before), 1e-6)
        chroma_ratio = chroma_std(out) / max(chroma_std(before), 1e-6)
        self.assertLess(chroma_ratio, luma_ratio)
        self.assertLess(chroma_ratio, 0.2)

    def test_edge_aware_clarity_boosts_edges_more_than_flat_fields(self):
        arr = np.zeros((64, 80, 3), dtype=np.uint8)
        arr[:, :40] = (86, 102, 118)
        arr[:, 40:] = (170, 184, 198)
        img = Image.fromarray(arr)
        res = apply_clarity(img, strength=0.9)
        before = np.asarray(img.convert("L"), dtype=np.float64)
        after = np.asarray(res.convert("L"), dtype=np.float64)
        edge_delta = np.abs(np.diff(after, axis=1)).mean() - np.abs(np.diff(before, axis=1)).mean()
        flat_delta = np.abs(np.asarray(res, dtype=np.int16)[:, :20] - arr[:, :20].astype(np.int16)).max()
        self.assertEqual(res.mode, "RGB")
        self.assertGreater(float(edge_delta), 0.0)
        self.assertLessEqual(int(flat_delta), 2)

    def test_oklch_vibrance_preserves_hue_direction(self):
        arr = np.zeros((36, 36, 3), dtype=np.uint8)
        arr[:, :] = (120, 96, 82)
        arr[8:28, 8:28] = (80, 135, 180)
        img = Image.fromarray(arr)
        before = _oklab_to_oklch(_rgb_to_oklab(np.asarray(img, dtype=np.float64) / 255.0))
        after_img = apply_vibrance(img, strength=0.7)
        after = _oklab_to_oklch(_rgb_to_oklab(np.asarray(after_img, dtype=np.float64) / 255.0))
        mask = before[..., 1] > 0.015
        hue_delta = np.abs(np.angle(np.exp(1j * (after[..., 2] - before[..., 2]))))
        self.assertLess(float(np.mean(hue_delta[mask])), 0.08)
        self.assertGreater(float(after[..., 1].mean()), float(before[..., 1].mean()))

    def test_color_grading_filters_avoid_hard_gamut_clipping(self):
        w, h = 56, 40
        x = np.linspace(0.0, 1.0, w)
        y = np.linspace(0.0, 1.0, h)
        xx, yy = np.meshgrid(x, y)
        bright = np.stack(
            [
                165.0 + 88.0 * xx,
                142.0 + 82.0 * (1.0 - yy),
                90.0 + 60.0 * yy,
            ],
            axis=-1,
        )
        lowlight = np.stack(
            [
                12.0 + 34.0 * xx,
                18.0 + 30.0 * yy,
                42.0 + 52.0 * (1.0 - xx),
            ],
            axis=-1,
        )
        lowlight[..., 0] += np.exp(-(((xx - 0.35) / 0.16) ** 2 + ((yy - 0.36) / 0.16) ** 2)) * 170.0
        lowlight[..., 1] += np.exp(-(((xx - 0.35) / 0.16) ** 2 + ((yy - 0.36) / 0.16) ** 2)) * 90.0
        images = [
            Image.fromarray(np.clip(bright, 0, 255).astype(np.uint8)),
            Image.fromarray(np.clip(lowlight, 0, 255).astype(np.uint8)),
        ]
        filters = [
            lambda img: adjust_white_balance(img, temp=35.0, tint=-18.0),
            lambda img: apply_teal_orange(img, strength=0.85),
            lambda img: apply_halation(img, strength=0.85),
            lambda img: apply_split_toning(img, highlight_color="Golden", shadow_color="Teal", strength=0.85),
            lambda img: adjust_levels(img, shadows=8.0, midtones=1.15, highlights=246.0),
        ]

        for img in images:
            for filter_fn in filters:
                res = filter_fn(img)
                arr = np.asarray(res, dtype=np.float64)
                clipped = np.mean(np.any((arr <= 1.0) | (arr >= 254.0), axis=-1))
                self.assertEqual(res.mode, "RGB")
                self.assertEqual(res.size, img.size)
                self.assertLessEqual(float(clipped), 0.02)

    def test_lightroom_effects(self):
        # Test HSL
        for color in ["Red", "Orange", "Yellow", "Green", "Aqua/Blue", "Purple/Magenta"]:
            res = adjust_hsl(self.img, color, h_shift=15.0, s_scale=0.5, l_scale=-0.2)
            self.assertIsInstance(res, Image.Image)

        # Test Denoise
        res = apply_denoise(self.img, strength=0.6)
        self.assertIsInstance(res, Image.Image)

        # Test Dehaze
        res = apply_dehaze(self.img, strength=0.6)
        self.assertIsInstance(res, Image.Image)

        # Test Vignette
        res = apply_vignette(self.img, amount=-0.5)
        self.assertIsInstance(res, Image.Image)

        # Test Sharpness
        res = adjust_sharpness(self.img, factor=2.0)
        self.assertIsInstance(res, Image.Image)

        # Test Split Toning
        res = apply_split_toning(self.img, highlight_color="Golden", shadow_color="Teal", strength=0.7)
        self.assertIsInstance(res, Image.Image)

    def test_dehaze_contract_and_monotonic_effect_distance(self):
        w, h = 96, 72
        x = np.linspace(0.0, 1.0, w)
        y = np.linspace(0.0, 1.0, h)
        xx, yy = np.meshgrid(x, y)
        clear = np.stack(
            [
                34.0 + 170.0 * xx,
                42.0 + 125.0 * yy,
                80.0 + 90.0 * (1.0 - xx),
            ],
            axis=-1,
        )
        clear[24:54, 34:68] = (28.0, 50.0, 78.0)
        haze = clear * 0.58 + np.array([188.0, 196.0, 202.0]) * 0.42
        img = Image.fromarray(np.clip(haze, 0, 255).astype(np.uint8))
        zero = apply_dehaze(img, strength=0.0)
        low = apply_dehaze(img, strength=0.25)
        high = apply_dehaze(img, strength=0.85)
        original = np.asarray(img.convert("RGB"), dtype=np.float64)
        low_arr = np.asarray(low, dtype=np.float64)
        high_arr = np.asarray(high, dtype=np.float64)

        self.assertTrue(np.array_equal(np.asarray(zero), np.asarray(img.convert("RGB"))))
        self.assertEqual(high.mode, "RGB")
        self.assertEqual(high.size, img.size)
        self.assertTrue(np.isfinite(high_arr).all())
        self.assertGreater(float(np.std(high_arr[..., 0])), float(np.std(original[..., 0])))
        self.assertGreater(
            float(np.mean(np.abs(high_arr - original))),
            float(np.mean(np.abs(low_arr - original))),
        )
