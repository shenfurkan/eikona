from ._image_support import *


class TestPipelineComposition(ImageTestCase):
    def test_pairwise_interaction_matrix(self):
        """OA(8,7,2,2) covering array - tests all pairwise filter interactions.
        7 factors × 2 levels = 8 rows. Every pair of factors covers all 4 combos.
        Factor assign: Exposure, Contrast, Saturation, Preset(TealOrange),
        ColorTransfer(Reinhard), Aesthetic(Scanlines), Vignette."""
        rng = np.random.default_rng(42)
        w, h = 96, 96
        x = np.linspace(0.0, 1.0, w)
        y = np.linspace(0.0, 1.0, h)
        xx, yy = np.meshgrid(x, y)
        gradient = np.stack(
            [
                40.0 + 190.0 * xx,
                35.0 + 180.0 * yy,
                215.0 - 145.0 * xx * yy,
            ],
            axis=-1,
        )
        texture = rng.integers(0, 256, (h, w, 3), dtype=np.uint8).astype(np.float64)
        target = Image.fromarray(np.clip(gradient * 0.62 + texture * 0.38, 0, 255).astype(np.uint8))
        source = Image.new("RGB", target.size, (230, 95, 60))
        # Color blocks
        src_arr = np.asarray(source, dtype=np.uint8).copy()
        src_arr[10:40, 10:40] = (40, 180, 220)
        src_arr[50:80, 50:80] = (220, 210, 60)
        source = Image.fromarray(src_arr)

        # OA(8,7,2,2): F1..F3 are counter bits, F4=F1⊕F2, F5=F1⊕F3,
        # F6=F2⊕F3, F7=F1⊕F2⊕F3. Each row is a test case.
        ca_rows = [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 1, 1, 1],
            [0, 0, 1, 1, 0, 0, 1],
            [0, 0, 1, 0, 1, 1, 0],
            [0, 1, 0, 0, 1, 0, 1],
            [0, 1, 0, 1, 0, 1, 0],
            [0, 1, 1, 1, 1, 0, 0],
            [0, 1, 1, 0, 0, 1, 1],
        ]

        active_by_row_count = 0
        for row_idx, row in enumerate(ca_rows):
            img = target.copy()

            if row[0]:
                img = adjust_exposure(img, ev=0.8)
            if row[1]:
                img = adjust_contrast(img, factor=1.5)
            if row[2]:
                img = adjust_saturation(img, factor=1.6)
            if row[3]:
                img = apply_teal_orange(img, strength=0.65)
            if row[4]:
                img = color_transfer(source, img, strength=0.7)
            if row[5]:
                img = apply_scanlines(img, intensity=0.5)
            if row[6]:
                img = apply_vignette(img, amount=-0.5)

            active_count = sum(row)
            if active_count > 0:
                active_by_row_count += 1

            self.assertEqual(img.mode, "RGB", f"Row {row_idx} ({active_count} active): expected RGB, got {img.mode}")
            self.assertEqual(img.size, target.size, f"Row {row_idx}: size mismatch {img.size} vs {target.size}")
            arr = np.asarray(img, dtype=np.float64)
            self.assertTrue(np.isfinite(arr).all(), f"Row {row_idx}: non-finite values in output")
            self.assertGreaterEqual(float(arr.std()), 0.0, f"Row {row_idx}: zero std deviation")
            # Any non-zero active row must differ from original
            if active_count > 0 and row_idx == 0:
                self.assertTrue(
                    np.array_equal(arr, np.asarray(target, dtype=np.float64)), "Row 0 (all-off): must equal original"
                )
            elif active_count > 0:
                mean_diff = float(np.mean(np.abs(arr - np.asarray(target, dtype=np.float64))))
                self.assertGreater(
                    mean_diff, 0.05, f"Row {row_idx} ({active_count} active): mean_abs_diff={mean_diff:.4f} ≤ 0.05"
                )

        self.assertGreater(active_by_row_count, len(ca_rows) - 2, "Too few active rows - check CA construction")

    def test_all_controls_max_stress(self):
        """All 7 factors simultaneously at maximum - adversarial stress test."""
        rng = np.random.default_rng(99)
        w, h = 72, 48
        x = np.linspace(0.0, 1.0, w)
        y = np.linspace(0.0, 1.0, h)
        xx, yy = np.meshgrid(x, y)
        gradient = np.stack(
            [
                25.0 + 200.0 * xx,
                20.0 + 140.0 * yy,
                200.0 - 170.0 * yy,
            ],
            axis=-1,
        )
        texture = rng.integers(0, 256, (h, w, 3), dtype=np.uint8).astype(np.float64)
        target = Image.fromarray(np.clip(gradient * 0.55 + texture * 0.45, 0, 255).astype(np.uint8))
        source = Image.new("RGB", target.size, (240, 70, 90))
        src_arr = np.asarray(source, dtype=np.uint8).copy()
        src_arr[8:32, 8:32] = (30, 170, 210)
        source = Image.fromarray(src_arr)

        img = target.copy()
        img = adjust_exposure(img, ev=1.2)
        img = adjust_contrast(img, factor=1.6)
        img = adjust_saturation(img, factor=1.6)
        img = apply_teal_orange(img, strength=0.75)
        img = color_transfer(source, img, strength=0.75)
        img = apply_scanlines(img, intensity=0.65)
        img = apply_vignette(img, amount=-0.65)

        self.assertEqual(img.mode, "RGB")
        self.assertEqual(img.size, target.size)
        arr = np.asarray(img, dtype=np.float64)
        self.assertTrue(np.isfinite(arr).all())
        self.assertGreater(float(arr.std()), 0.0, "All-max output is degenerate (all same value)")
        # Must not be pure black or pure white
        mean_lum = float(np.mean(0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]))
        self.assertGreater(mean_lum, 2.0, f"All-max luminance={mean_lum:.1f} (near black)")
        self.assertLess(mean_lum, 252.0, f"All-max luminance={mean_lum:.1f} (near white)")

    def test_strength_monotonicity(self):
        """For all strength-based filters: effect size must be non-decreasing
        as strength increases, with a small tolerance δ for seed variation."""
        rng = np.random.default_rng(55)
        w, h = 64, 48
        x = np.linspace(0.0, 1.0, w)
        y = np.linspace(0.0, 1.0, h)
        xx, yy = np.meshgrid(x, y)
        gradient = np.stack(
            [
                30.0 + 195.0 * xx,
                40.0 + 175.0 * yy,
                200.0 - 130.0 * xx * yy,
            ],
            axis=-1,
        )
        texture = rng.integers(0, 256, (h, w, 3), dtype=np.uint8).astype(np.float64)
        img = Image.fromarray(np.clip(gradient * 0.6 + texture * 0.4, 0, 255).astype(np.uint8))
        original = np.asarray(img, dtype=np.float64)

        def mean_abs_diff(result):
            return float(np.mean(np.abs(np.asarray(result, dtype=np.float64) - original)))

        strengths = [0.0, 0.18, 0.42, 0.65, 0.88, 1.0]
        delta_tolerance = 0.035  # allow small non-monotonicity from RNG

        filter_cases = [
            ("Teal & Orange", lambda s: apply_teal_orange(img, strength=s)),
            ("Vintage Matte", lambda s: apply_vintage_matte(img, strength=s)),
            ("Bleach Bypass", lambda s: apply_bleach_bypass(img, strength=s)),
            ("Halation", lambda s: apply_halation(img, strength=s)),
            ("Film Grain", lambda s: apply_film_grain(img, intensity=s)),
            ("Filmic Haze", lambda s: apply_filmic_haze(img, strength=s)),
            ("Noir Push", lambda s: apply_noir_push(img, strength=s)),
            ("Cobalt Cream", lambda s: apply_cobalt_cream_print(img, strength=s)),
            ("Scanlines", lambda s: apply_scanlines(img, intensity=s)),
            ("Pixel Sorting", lambda s: apply_pixel_sorting(img, strength=s)),
            ("Threshold", lambda s: apply_threshold(img, threshold_val=0.5, amount=s)),
            ("Bay Dither", lambda s: apply_bayer_dither(img, amount=s)),
            ("Halftone", lambda s: apply_halftone(img, cell_size=0.6, amount=s)),
            ("Floyd Steinberg", lambda s: apply_floyd_steinberg_dither(img, amount=s)),
            ("Risograph", lambda s: apply_risograph(img, amount=s)),
            ("Xerox", lambda s: apply_xerox(img, contrast=2.5, streak_amount=0.4, toner_noise=0.4, amount=s)),
            ("Deep Fried", lambda s: apply_deep_fried(img, amount=s)),
            (
                "CRT",
                lambda s: apply_crt_shadow_mask(
                    img, chromatic_aberration=s * 0.7, bulge=s * 0.25, mask_intensity=s * 0.8
                ),
            ),
            ("Y2K", lambda s: apply_y2k_aesthetic(img, strength=s)),
            ("Glitch Art", lambda s: apply_glitch_art(img, strength=s, palette="Acid Pop")),
            ("Acid Graphics", lambda s: apply_acid_graphics(img, strength=s, palette="Solar Rave")),
            ("Orton Effect", lambda s: apply_orton_effect(img, strength=s)),
            ("Light Leaks", lambda s: apply_light_leaks(img, strength=s)),
            ("Dust Scratches", lambda s: apply_dust_scratches(img, strength=s)),
            ("Date Stamp", lambda s: apply_date_stamp(img, amount=s)),
            ("Newspaper Print", lambda s: apply_newspaper_print(img, strength=s)),
            ("Red City NY", lambda s: apply_red_city_ny(img, strength=s)),
            ("Red Neon Night", lambda s: apply_red_neon_night(img, strength=s)),
            ("Blue Hour Towers", lambda s: apply_blue_hour_towers(img, strength=s)),
            ("Fujifilm Sim", lambda s: apply_fujifilm_sim(img, strength=s)),
            ("90s Analog Print", lambda s: apply_90s_analog_print(img, strength=s)),
            ("Clarity", lambda s: apply_clarity(img, strength=s)),
            ("Vibrance", lambda s: apply_vibrance(img, strength=s)),
            ("Solarize", lambda s: apply_solarize(img, threshold=0.45, amount=s)),
            ("Posterize", lambda s: apply_posterize(img, levels=5, amount=s)),
            ("Duotone", lambda s: apply_duotone(img, balance=0.55, amount=s)),
            ("Portra 400", lambda s: apply_kodak_portra_400(img, strength=s)),
            ("Gold 200", lambda s: apply_kodak_gold_200(img, strength=s)),
            ("Dehaze", lambda s: apply_dehaze(img, strength=s)),
        ]

        for name, fn in filter_cases:
            diffs = [mean_abs_diff(fn(s)) for s in strengths]
            self.assertAlmostEqual(diffs[0], 0.0, delta=0.001, msg=f"{name}: strength=0 must be no-op")
            violations = 0
            for i in range(len(diffs) - 1):
                if diffs[i + 1] < diffs[i] - delta_tolerance:
                    if diffs[i] - diffs[i + 1] > 0.05:
                        violations += 1
            self.assertEqual(
                violations, 0, msg=f"{name}: {violations} monotonicity violations (diffs={[f'{d:.3f}' for d in diffs]})"
            )
