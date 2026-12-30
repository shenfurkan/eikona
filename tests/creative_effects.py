from ._image_support import *


class TestCreativeEffects(ImageTestCase):
    def test_film_grain_is_signal_dependent(self):
        from eikona.image_processing import _grain_noise

        levels = {}
        for level in (20, 128, 250):
            img = Image.fromarray(np.full((48, 48, 3), level, dtype=np.uint8))
            noise = _grain_noise(img, intensity=0.8, salt=5)
            levels[level] = float(np.std(noise))
        self.assertGreater(levels[128], levels[20])
        self.assertGreater(levels[128], levels[250])

    def test_film_grain_channels_are_correlated(self):
        from eikona.image_processing import _grain_noise

        img = Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8))
        noise = _grain_noise(img, intensity=1.0, salt=3)
        corr = float(np.corrcoef(noise[..., 0].ravel(), noise[..., 1].ravel())[0, 1])
        self.assertGreater(corr, 0.15)

    def test_content_seed_is_deterministic_and_content_addressed(self):
        from eikona.image_processing import _content_seed

        def render(w, h, shift=0.0):
            x = np.linspace(0.0, 1.0, w)
            y = np.linspace(0.0, 1.0, h)
            xx, yy = np.meshgrid(x, y)
            arr = np.stack([60.0 + 160.0 * xx + shift, 40.0 + 170.0 * yy, 190.0 - 80.0 * xx * yy], axis=-1)
            return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

        img = render(320, 240)
        self.assertEqual(_content_seed(img), _content_seed(img))
        self.assertEqual(_content_seed(img.copy()), _content_seed(img))
        self.assertNotEqual(_content_seed(img, salt=1), _content_seed(img, salt=2))
        self.assertNotEqual(_content_seed(img), _content_seed(render(320, 240, shift=60.0)))

    def test_halation_red_scatters_farther_than_blue(self):
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[30:34, 30:34] = 255
        out = np.asarray(apply_halation(Image.fromarray(arr), strength=1.0, blur_radius=6.0), dtype=np.float64)
        ring = out[8:20, 40:52]
        self.assertGreater(float(ring[..., 0].mean()), float(ring[..., 2].mean()))
        self.assertLessEqual(float(out.max()), 253.0)

    def test_vignette_linear_light_falloff(self):
        img = Image.fromarray(np.full((48, 64, 3), 160, dtype=np.uint8))
        out = np.asarray(apply_vignette(img, amount=-0.5), dtype=np.float64)
        self.assertLess(float(out[0:6, 0:6].mean()), float(out[20:28, 28:36].mean()))
        self.assertLessEqual(float(out.max()), 253.0)

    def test_aesthetic_filters(self):
        # Test Cinematic Looks
        self.assertIsInstance(apply_teal_orange(self.img, strength=0.5), Image.Image)
        self.assertIsInstance(apply_vintage_matte(self.img, strength=0.5), Image.Image)
        self.assertIsInstance(apply_bleach_bypass(self.img, strength=0.5), Image.Image)
        self.assertIsInstance(apply_halation(self.img, strength=0.5), Image.Image)
        self.assertIsInstance(apply_film_grain(self.img, intensity=0.5), Image.Image)
        self.assertIsInstance(apply_filmic_haze(self.img, strength=0.5), Image.Image)
        self.assertIsInstance(apply_noir_push(self.img, strength=0.5), Image.Image)
        self.assertIsInstance(apply_cobalt_cream_print(self.img, strength=0.5), Image.Image)

        # Test Retro Aesthetics
        self.assertIsInstance(apply_bayer_dither(self.img), Image.Image)
        self.assertIsInstance(apply_halftone(self.img, cell_size=0.5), Image.Image)
        self.assertIsInstance(apply_scanlines(self.img, intensity=0.5), Image.Image)
        self.assertIsInstance(apply_pixel_sorting(self.img, strength=0.5), Image.Image)
        self.assertIsInstance(apply_threshold(self.img, threshold_val=0.5), Image.Image)

        # Test New Expanded Aesthetics
        self.assertIsInstance(apply_floyd_steinberg_dither(self.img), Image.Image)
        self.assertIsInstance(apply_risograph(self.img, shift_x=2, shift_y=2, grain_amount=0.5), Image.Image)
        self.assertIsInstance(apply_xerox(self.img, contrast=3.0, streak_amount=0.4, toner_noise=0.3), Image.Image)
        self.assertIsInstance(apply_deep_fried(self.img, saturation=2.0, sharpening=3.0, jpeg_quality=10), Image.Image)
        self.assertIsInstance(
            apply_crt_shadow_mask(self.img, chromatic_aberration=0.3, bulge=0.1, mask_intensity=0.4), Image.Image
        )
        self.assertIsInstance(apply_y2k_aesthetic(self.img, strength=0.5), Image.Image)

        glitch = apply_glitch_art(self.img, strength=0.5)
        acid = apply_acid_graphics(self.img, strength=0.5)
        self.assertIsInstance(glitch, Image.Image)
        self.assertEqual(glitch.mode, "RGB")
        self.assertEqual(glitch.size, self.img.size)
        self.assertIsInstance(acid, Image.Image)
        self.assertEqual(acid.mode, "RGB")
        self.assertEqual(acid.size, self.img.size)

        glitch_tinted = apply_glitch_art(self.img, strength=0.5, palette="Toxic Green")
        acid_alt = apply_acid_graphics(self.img, strength=0.5, palette="Cyber Cyan/Magenta")
        self.assertEqual(glitch_tinted.mode, "RGB")
        self.assertEqual(glitch_tinted.size, self.img.size)
        self.assertEqual(acid_alt.mode, "RGB")
        self.assertEqual(acid_alt.size, self.img.size)

    def test_grayscale_filter_stability(self):
        gray_img = self.img.convert("L")
        filters = [
            lambda img: adjust_white_balance(img, temp=20.0, tint=-10.0),
            lambda img: soft_clip(img, knee=10.0),
            lambda img: apply_teal_orange(img, strength=0.5),
            lambda img: apply_vintage_matte(img, strength=0.5),
            lambda img: apply_bleach_bypass(img, strength=0.5),
            lambda img: apply_halation(img, strength=0.5),
            lambda img: apply_film_grain(img, intensity=0.5),
            lambda img: apply_filmic_haze(img, strength=0.5),
            lambda img: apply_noir_push(img, strength=0.5),
            lambda img: apply_cobalt_cream_print(img, strength=0.5),
            lambda img: apply_scanlines(img, intensity=0.5),
            lambda img: apply_pixel_sorting(img, strength=0.5),
            lambda img: apply_vignette(img, amount=-0.5),
            lambda img: adjust_sharpness(img, factor=2.0),
            lambda img: apply_split_toning(img, highlight_color="Golden", shadow_color="Teal", strength=0.7),
            lambda img: apply_denoise(img, strength=0.6),
            lambda img: apply_dehaze(img, strength=0.6),
            lambda img: adjust_levels(img, shadows=10.0, midtones=1.2, highlights=240.0),
            lambda img: adjust_exposure(img, ev=1.5),
            lambda img: adjust_saturation(img, factor=1.5),
            lambda img: adjust_contrast(img, factor=0.8),
            lambda img: apply_crt_shadow_mask(img, chromatic_aberration=0.3, bulge=0.1, mask_intensity=0.4),
            lambda img: apply_y2k_aesthetic(img, strength=0.5),
            lambda img: apply_glitch_art(img, strength=0.5),
            lambda img: apply_acid_graphics(img, strength=0.5),
            lambda img: apply_clarity(img, strength=0.5),
            lambda img: apply_vibrance(img, strength=0.5),
            lambda img: apply_solarize(img, threshold=0.5, amount=0.5),
            lambda img: apply_posterize(img, levels=4, amount=0.5),
            lambda img: apply_duotone(img, balance=0.55, amount=0.5),
            lambda img: apply_kodak_portra_400(img, strength=0.5),
            lambda img: apply_kodak_gold_200(img, strength=0.5),
        ]
        for filter_fn in filters:
            res = filter_fn(gray_img)
            self.assertIsInstance(res, Image.Image)
            self.assertEqual(res.mode, "RGB")
            self.assertEqual(res.size, gray_img.size)

    def test_glitch_art_is_deterministic(self):
        res1 = apply_glitch_art(self.img, strength=0.65)
        res2 = apply_glitch_art(self.img, strength=0.65)
        self.assertTrue(np.array_equal(np.asarray(res1), np.asarray(res2)))

    def test_stochastic_filters_are_preview_stable(self):
        filter_pairs = [
            (apply_film_grain(self.img, intensity=0.55), apply_film_grain(self.img, intensity=0.55)),
            (apply_noir_push(self.img, strength=0.65), apply_noir_push(self.img, strength=0.65)),
            (apply_cobalt_cream_print(self.img, strength=0.65), apply_cobalt_cream_print(self.img, strength=0.65)),
            (apply_pixel_sorting(self.img, strength=0.7), apply_pixel_sorting(self.img, strength=0.7)),
            (
                apply_risograph(self.img, shift_x=3, shift_y=2, grain_amount=0.6),
                apply_risograph(self.img, shift_x=3, shift_y=2, grain_amount=0.6),
            ),
            (
                apply_xerox(self.img, contrast=3.0, streak_amount=0.6, toner_noise=0.4),
                apply_xerox(self.img, contrast=3.0, streak_amount=0.6, toner_noise=0.4),
            ),
        ]
        for first, second in filter_pairs:
            self.assertTrue(np.array_equal(np.asarray(first), np.asarray(second)))

    def test_floyd_steinberg_amount_controls_intensity(self):
        low = apply_floyd_steinberg_dither(self.img, amount=0.25)
        high = apply_floyd_steinberg_dither(self.img, amount=0.85)
        zero = apply_floyd_steinberg_dither(self.img, amount=0.0)
        original = np.asarray(self.img.convert("RGB"), dtype=np.float64)
        low_arr = np.asarray(low, dtype=np.float64)
        high_arr = np.asarray(high, dtype=np.float64)

        self.assertTrue(np.array_equal(np.asarray(zero), np.asarray(self.img.convert("RGB"))))
        self.assertGreater(float(np.mean(np.abs(high_arr - original))), float(np.mean(np.abs(low_arr - original))))
        self.assertFalse(np.array_equal(low_arr, high_arr))

    def test_noir_push_contract_and_monochrome_output(self):
        zero = apply_noir_push(self.img, strength=0.0)
        low = apply_noir_push(self.img, strength=0.25)
        high = apply_noir_push(self.img, strength=1.0)
        original = np.asarray(self.img.convert("RGB"), dtype=np.float64)
        low_arr = np.asarray(low, dtype=np.float64)
        high_arr = np.asarray(high, dtype=np.float64)

        self.assertTrue(np.array_equal(np.asarray(zero), np.asarray(self.img.convert("RGB"))))
        self.assertEqual(high.mode, "RGB")
        self.assertEqual(high.size, self.img.size)
        self.assertLessEqual(float(np.max(np.abs(high_arr[..., 0] - high_arr[..., 1]))), 1.0)
        self.assertLessEqual(float(np.max(np.abs(high_arr[..., 1] - high_arr[..., 2]))), 1.0)
        self.assertGreater(float(np.mean(np.abs(high_arr - original))), float(np.mean(np.abs(low_arr - original))))

    def test_cobalt_cream_print_contract_and_print_character(self):
        zero = apply_cobalt_cream_print(self.img, strength=0.0)
        low = apply_cobalt_cream_print(self.img, strength=0.25)
        high = apply_cobalt_cream_print(self.img, strength=1.0)
        original = np.asarray(self.img.convert("RGB"), dtype=np.float64)
        low_arr = np.asarray(low, dtype=np.float64)
        high_arr = np.asarray(high, dtype=np.float64)
        paper_region = high_arr[20:50, 20:80]
        blue_pixels = (high_arr[..., 2] > high_arr[..., 0] + 55.0) & (high_arr[..., 2] > high_arr[..., 1] + 12.0)
        rng = np.random.default_rng(321)
        poster_input_arr = rng.integers(0, 256, (72, 72, 3), dtype=np.uint8)
        poster_input = Image.fromarray(poster_input_arr)
        poster_output = np.asarray(apply_cobalt_cream_print(poster_input, strength=1.0), dtype=np.float64)
        original_bins = np.unique((poster_input_arr // 16).reshape(-1, 3), axis=0)
        output_bins = np.unique((poster_output // 16).astype(np.uint8).reshape(-1, 3), axis=0)

        self.assertTrue(np.array_equal(np.asarray(zero), np.asarray(self.img.convert("RGB"))))
        self.assertEqual(high.mode, "RGB")
        self.assertEqual(high.size, self.img.size)
        self.assertTrue(np.isfinite(high_arr).all())
        self.assertGreater(float(high_arr[..., 2].mean()), float(high_arr[..., 0].mean()) + 20.0)
        self.assertGreater(float(np.mean(blue_pixels)), 0.35)
        self.assertLess(float(paper_region[..., 2].mean() - paper_region[..., 0].mean()), 10.0)
        self.assertGreater(float(paper_region.mean()), 210.0)
        self.assertLess(len(output_bins), len(original_bins) * 0.25)
        self.assertGreater(float(np.mean(np.abs(high_arr - original))), float(np.mean(np.abs(low_arr - original))))
        self.assertTrue(np.array_equal(np.asarray(high), np.asarray(apply_cobalt_nocturne(self.img, strength=1.0))))

    def test_aesthetic_amount_contract(self):
        rng = np.random.default_rng(123)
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
        img = Image.fromarray(np.clip(gradient * 0.62 + texture * 0.38, 0, 255).astype(np.uint8))
        original = np.asarray(img.convert("RGB"), dtype=np.float64)

        def mean_abs_diff(a, b):
            return float(np.mean(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))

        filters = {
            "Bayer Dithering": lambda amount: apply_bayer_dither(img, amount=amount),
            "Floyd-Steinberg Dither": lambda amount: apply_floyd_steinberg_dither(img, amount=amount),
            "Halftone Dots": lambda amount: apply_halftone(img, cell_size=amount, amount=amount),
            "Scanlines": lambda amount: apply_scanlines(img, intensity=amount),
            "Pixel Sorting": lambda amount: apply_pixel_sorting(img, strength=amount),
            "Threshold": lambda amount: apply_threshold(img, threshold_val=0.5, amount=amount),
            "Risograph": lambda amount: apply_risograph(
                img,
                shift_x=round(amount * 6.0),
                shift_y=round(amount * 6.0),
                grain_amount=amount,
                amount=amount,
            ),
            "Xerox": lambda amount: apply_xerox(
                img, contrast=1.0 + amount * 7.0, streak_amount=amount, toner_noise=amount, amount=amount
            ),
            "Deep Fried": lambda amount: apply_deep_fried(
                img, saturation=amount * 3.0, sharpening=amount * 5.0, jpeg_quality=int(30 - amount * 28), amount=amount
            ),
            "CRT": lambda amount: apply_crt_shadow_mask(
                img, chromatic_aberration=amount * 0.8, bulge=amount * 0.3, mask_intensity=amount
            ),
            "Y2K": lambda amount: apply_y2k_aesthetic(img, strength=amount),
            "Glitch": lambda amount: apply_glitch_art(img, strength=amount, palette="Acid Pop"),
            "Acid": lambda amount: apply_acid_graphics(img, strength=amount, palette="Solar Rave"),
            "Filmic Haze": lambda amount: apply_filmic_haze(img, strength=amount),
            "Noir Push": lambda amount: apply_noir_push(img, strength=amount),
            "Cobalt Cream Print": lambda amount: apply_cobalt_cream_print(img, strength=amount),
            "Orton Effect": lambda amount: apply_orton_effect(img, strength=amount),
            "Light Leaks": lambda amount: apply_light_leaks(img, strength=amount),
            "Dust & Scratches": lambda amount: apply_dust_scratches(img, strength=amount),
            "Date Stamp": lambda amount: apply_date_stamp(img, amount=amount),
            "Newspaper Print": lambda amount: apply_newspaper_print(img, strength=amount),
            "Red City NY": lambda amount: apply_red_city_ny(img, strength=amount),
            "Red Neon Night": lambda amount: apply_red_neon_night(img, strength=amount),
            "Blue Hour Towers": lambda amount: apply_blue_hour_towers(img, strength=amount),
            "Fujifilm Film Sim": lambda amount: apply_fujifilm_sim(img, strength=amount),
            "90s Analog Print": lambda amount: apply_90s_analog_print(img, strength=amount),
            "Clarity": lambda amount: apply_clarity(img, strength=amount),
            "Vibrance": lambda amount: apply_vibrance(img, strength=amount),
            "Solarize": lambda amount: apply_solarize(img, threshold=0.45, amount=amount),
            "Posterize": lambda amount: apply_posterize(img, levels=5, amount=amount),
            "Duotone": lambda amount: apply_duotone(img, balance=0.55, amount=amount),
            "Portra 400": lambda amount: apply_kodak_portra_400(img, strength=amount),
            "Gold 200": lambda amount: apply_kodak_gold_200(img, strength=amount),
        }

        for name, filter_fn in filters.items():
            zero = filter_fn(0.0)
            low = filter_fn(0.25)
            high = filter_fn(0.85)
            full = filter_fn(1.0)

            self.assertEqual(zero.mode, "RGB", name)
            self.assertEqual(full.mode, "RGB", name)
            self.assertEqual(full.size, img.size, name)
            self.assertTrue(np.isfinite(np.asarray(full, dtype=np.float64)).all(), name)
            self.assertTrue(np.array_equal(np.asarray(zero), np.asarray(img.convert("RGB"))), name)
            self.assertGreater(max(mean_abs_diff(low, original), mean_abs_diff(high, original)), 0.1, name)
            self.assertGreater(mean_abs_diff(low, high), 0.1, name)

    def test_small_image_filter_stability(self):
        filters = [
            lambda img: apply_film_grain(img, intensity=0.5),
            lambda img: apply_filmic_haze(img, strength=0.5),
            lambda img: apply_noir_push(img, strength=0.5),
            lambda img: apply_cobalt_cream_print(img, strength=0.5),
            lambda img: apply_bayer_dither(img, amount=0.5),
            lambda img: apply_halftone(img, cell_size=0.5, amount=0.5),
            lambda img: apply_scanlines(img, intensity=0.5),
            lambda img: apply_pixel_sorting(img, strength=0.5),
            lambda img: apply_threshold(img, threshold_val=0.5, amount=0.5),
            lambda img: apply_risograph(img, shift_x=2, shift_y=2, grain_amount=0.5, amount=0.5),
            lambda img: apply_xerox(img, contrast=3.0, streak_amount=0.5, toner_noise=0.5, amount=0.5),
            lambda img: apply_deep_fried(img, saturation=1.5, sharpening=2.0, jpeg_quality=12, amount=0.5),
            lambda img: apply_vignette(img, amount=-0.5),
            lambda img: apply_crt_shadow_mask(img, chromatic_aberration=0.3, bulge=0.1, mask_intensity=0.4),
            lambda img: apply_y2k_aesthetic(img, strength=0.5),
            lambda img: apply_glitch_art(img, strength=0.5),
            lambda img: apply_acid_graphics(img, strength=0.5),
            lambda img: apply_orton_effect(img, strength=0.5),
            lambda img: apply_light_leaks(img, strength=0.5),
            lambda img: apply_dust_scratches(img, strength=0.5),
            lambda img: apply_date_stamp(img, amount=0.5),
            lambda img: apply_newspaper_print(img, strength=0.5),
            lambda img: apply_red_city_ny(img, strength=0.5),
            lambda img: apply_red_neon_night(img, strength=0.5),
            lambda img: apply_blue_hour_towers(img, strength=0.5),
            lambda img: apply_fujifilm_sim(img, strength=0.5),
            lambda img: apply_90s_analog_print(img, strength=0.5),
            lambda img: apply_clarity(img, strength=0.5),
            lambda img: apply_vibrance(img, strength=0.5),
            lambda img: apply_solarize(img, threshold=0.5, amount=0.5),
            lambda img: apply_posterize(img, levels=4, amount=0.5),
            lambda img: apply_duotone(img, balance=0.55, amount=0.5),
            lambda img: apply_kodak_portra_400(img, strength=0.5),
            lambda img: apply_kodak_gold_200(img, strength=0.5),
        ]
        for size in [(1, 1), (2, 2), (8, 4)]:
            tiny = Image.new("L", size, color=128)
            for filter_fn in filters:
                res = filter_fn(tiny)
                self.assertIsInstance(res, Image.Image)
                self.assertEqual(res.mode, "RGB")
                self.assertEqual(res.size, tiny.size)

    def test_acid_graphics_preserves_flat_luminance_order(self):
        black = Image.new("RGB", (12, 12), color=(0, 0, 0))
        gray = Image.new("RGB", (12, 12), color=(128, 128, 128))
        white = Image.new("RGB", (12, 12), color=(255, 255, 255))
        black_mean = np.asarray(apply_acid_graphics(black, strength=1.0), dtype=np.float64).mean()
        gray_mean = np.asarray(apply_acid_graphics(gray, strength=1.0), dtype=np.float64).mean()
        white_mean = np.asarray(apply_acid_graphics(white, strength=1.0), dtype=np.float64).mean()
        self.assertLess(black_mean, gray_mean)
        self.assertLess(gray_mean, white_mean)

    def test_scanlines_do_not_dirty_white_highlights(self):
        white = Image.new("RGB", (72, 48), color=(246, 246, 246))
        mid = Image.new("RGB", (72, 48), color=(128, 128, 128))
        large_mid = Image.new("RGB", (720, 480), color=(128, 128, 128))

        white_res = apply_scanlines(white, intensity=1.0)
        mid_res = apply_scanlines(mid, intensity=1.0)
        preview_res = apply_scanlines(large_mid, intensity=0.7).resize((240, 160), Image.Resampling.LANCZOS)
        white_arr = np.asarray(white_res, dtype=np.float64)
        mid_luma = np.asarray(mid_res.convert("L"), dtype=np.float64)
        preview_luma = np.asarray(preview_res.convert("L"), dtype=np.float64)
        row_means = mid_luma.mean(axis=1)
        preview_row_means = preview_luma.mean(axis=1)

        self.assertGreater(float(white_arr.min()), 225.0)
        self.assertGreater(float(row_means.max() - row_means.min()), 20.0)
        self.assertGreater(float(preview_row_means.max() - preview_row_means.min()), 8.0)

    def test_newspaper_print_keeps_tonal_order_and_paper_highlights(self):
        arr = np.zeros((80, 160, 3), dtype=np.uint8)
        arr[:, :53] = 245
        arr[:, 53:106] = 128
        arr[:, 106:] = 25
        img = Image.fromarray(arr)
        out = apply_newspaper_print(img, strength=1.0)
        out_arr = np.asarray(out, dtype=np.float64)
        white_mean = float(out_arr[:, :53].mean())
        gray_mean = float(out_arr[:, 53:106].mean())
        black_mean = float(out_arr[:, 106:].mean())

        self.assertEqual(out.mode, "RGB")
        self.assertEqual(out.size, img.size)
        self.assertGreater(white_mean, 205.0)
        self.assertGreater(white_mean, gray_mean + 35.0)
        self.assertGreater(gray_mean, black_mean + 35.0)
        self.assertLess(black_mean, 95.0)
        self.assertGreater(float(out_arr.std()), 20.0)

    def test_newspaper_print_uses_cmyk_like_color_screens(self):
        arr = np.zeros((96, 192, 3), dtype=np.uint8)
        arr[:, :48] = (240, 240, 240)
        arr[:, 48:96] = (220, 40, 45)
        arr[:, 96:144] = (40, 170, 220)
        arr[:, 144:] = (35, 35, 35)
        img = Image.fromarray(arr)
        out = apply_newspaper_print(img, strength=1.0)
        out_arr = np.asarray(out, dtype=np.float64)
        paper = out_arr[:, :48]
        red_patch = out_arr[:, 48:96]
        cyan_patch = out_arr[:, 96:144]
        black_patch = out_arr[:, 144:]

        self.assertEqual(out.mode, "RGB")
        self.assertEqual(out.size, img.size)
        self.assertGreater(float(paper.mean()), 205.0)
        self.assertLess(float(black_patch.mean()), float(red_patch.mean()))
        self.assertLess(float(black_patch.mean()), float(cyan_patch.mean()))
        self.assertGreater(float(np.abs(red_patch[..., 0] - red_patch[..., 1]).mean()), 8.0)
        self.assertGreater(float(np.abs(cyan_patch[..., 2] - cyan_patch[..., 0]).mean()), 8.0)

    def test_blue_hour_towers_pushes_night_blues_and_warm_windows(self):
        h, w = 96, 96
        arr = np.full((h, w, 3), (34, 48, 92), dtype=np.uint8)
        arr[18:88, 18:42] = (28, 34, 52)
        arr[12:86, 55:80] = (30, 36, 56)
        for y in range(20, 84, 5):
            arr[y : y + 2, 21:39:4] = (220, 214, 176)
            arr[y : y + 2, 58:77:4] = (230, 226, 194)
        img = Image.fromarray(arr)
        zero = apply_blue_hour_towers(img, strength=0.0)
        low = apply_blue_hour_towers(img, strength=0.25)
        high = apply_blue_hour_towers(img, strength=1.0)
        original = np.asarray(img.convert("RGB"), dtype=np.float64)
        high_arr = np.asarray(high, dtype=np.float64)
        low_arr = np.asarray(low, dtype=np.float64)
        shadow = high_arr[18:88, 18:42]
        windows = high_arr[20:84:5, 21:39:4]

        self.assertTrue(np.array_equal(np.asarray(zero), np.asarray(img.convert("RGB"))))
        self.assertEqual(high.mode, "RGB")
        self.assertEqual(high.size, img.size)
        self.assertTrue(np.isfinite(high_arr).all())
        self.assertGreater(float(shadow[..., 2].mean()), float(shadow[..., 0].mean()) + 18.0)
        self.assertGreater(float(windows.mean()), float(original[20:84:5, 21:39:4].mean()) - 5.0)
        self.assertGreater(float(windows[..., 0].mean()), float(windows[..., 2].mean()) - 35.0)
        self.assertGreater(
            float(np.mean(np.abs(high_arr - original))),
            float(np.mean(np.abs(low_arr - original))),
        )

    def test_xerox_low_toner_wear_avoids_long_sky_streaks(self):
        w, h = 240, 120
        x = np.linspace(0.0, 1.0, w)
        y = np.linspace(0.0, 1.0, h)
        xx, yy = np.meshgrid(x, y)
        sky = np.stack(
            [
                92.0 + 48.0 * (1.0 - yy),
                104.0 + 46.0 * (1.0 - yy),
                118.0 + 50.0 * (1.0 - yy),
            ],
            axis=-1,
        )
        skyline = yy > 0.72
        sky[skyline] = np.array([28.0, 32.0, 38.0])
        img = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8))

        res = apply_xerox(img, contrast=1.7, streak_amount=0.10, toner_noise=0.10)
        top_luma = np.asarray(res.convert("L"), dtype=np.float64)[:70]
        row_means = top_luma.mean(axis=1)
        adjacent_jump = np.max(np.abs(np.diff(row_means)))

        self.assertEqual(res.mode, "RGB")
        self.assertLess(float(adjacent_jump), 18.0)

    def test_crt_tiny_image_does_not_black_out(self):
        tiny = Image.new("L", (1, 1), color=180)
        res = apply_crt_shadow_mask(tiny, chromatic_aberration=0.3, bulge=0.1, mask_intensity=0.4)
        self.assertEqual(res.mode, "RGB")
        self.assertGreater(np.asarray(res).mean(), 0)

    def test_filters_are_stable_on_extreme_images(self):
        gradient = np.zeros((24, 24, 3), dtype=np.uint8)
        for y in range(24):
            gradient[y, :, :] = int(y * 255 / 23)
        images = [
            Image.new("L", (24, 24), color=0),
            Image.new("L", (24, 24), color=255),
            Image.fromarray(gradient),
        ]
        filters = [
            lambda img: adjust_white_balance(img, temp=35.0, tint=-20.0),
            lambda img: soft_clip(img, knee=15.0),
            lambda img: apply_teal_orange(img, strength=0.7),
            lambda img: apply_vintage_matte(img, strength=0.7),
            lambda img: apply_bleach_bypass(img, strength=0.7),
            lambda img: apply_halation(img, strength=0.7),
            lambda img: apply_film_grain(img, intensity=0.7),
            lambda img: apply_filmic_haze(img, strength=0.7),
            lambda img: apply_noir_push(img, strength=0.7),
            lambda img: apply_cobalt_cream_print(img, strength=0.7),
            lambda img: apply_bayer_dither(img),
            lambda img: apply_halftone(img, cell_size=0.7),
            lambda img: apply_scanlines(img, intensity=0.7),
            lambda img: apply_pixel_sorting(img, strength=0.7),
            lambda img: apply_threshold(img, threshold_val=0.7),
            lambda img: apply_vignette(img, amount=-0.6),
            lambda img: adjust_sharpness(img, factor=2.0),
            lambda img: apply_split_toning(img, highlight_color="Golden", shadow_color="Teal", strength=0.7),
            lambda img: adjust_hsl(img, "Red", h_shift=20.0, s_scale=0.3, l_scale=0.2),
            lambda img: apply_denoise(img, strength=0.7),
            lambda img: apply_dehaze(img, strength=0.7),
            lambda img: adjust_levels(img, shadows=10.0, midtones=1.2, highlights=245.0),
            lambda img: adjust_exposure(img, ev=1.0),
            lambda img: adjust_saturation(img, factor=1.5),
            lambda img: adjust_contrast(img, factor=1.4),
            lambda img: apply_floyd_steinberg_dither(img),
            lambda img: apply_risograph(img, shift_x=2, shift_y=2, grain_amount=0.7),
            lambda img: apply_xerox(img, contrast=3.0, streak_amount=0.5, toner_noise=0.5),
            lambda img: apply_deep_fried(img, saturation=1.5, sharpening=2.0, jpeg_quality=12),
            lambda img: apply_crt_shadow_mask(img, chromatic_aberration=0.3, bulge=0.1, mask_intensity=0.5),
            lambda img: apply_glitch_art(img, strength=0.7, palette="Acid Pop"),
            lambda img: apply_acid_graphics(img, strength=0.7, palette="Solar Rave"),
            lambda img: apply_y2k_aesthetic(img, strength=0.7),
            lambda img: apply_orton_effect(img, strength=0.7),
            lambda img: apply_light_leaks(img, strength=0.7),
            lambda img: apply_dust_scratches(img, strength=0.7),
            lambda img: apply_date_stamp(img, amount=0.7),
            lambda img: apply_newspaper_print(img, strength=0.7),
            lambda img: apply_red_city_ny(img, strength=0.7),
            lambda img: apply_red_neon_night(img, strength=0.7),
            lambda img: apply_blue_hour_towers(img, strength=0.7),
            lambda img: apply_fujifilm_sim(img, strength=0.7),
            lambda img: apply_90s_analog_print(img, strength=0.7),
            lambda img: apply_clarity(img, strength=0.7),
            lambda img: apply_vibrance(img, strength=0.7),
            lambda img: apply_solarize(img, threshold=0.5, amount=0.7),
            lambda img: apply_posterize(img, levels=5, amount=0.7),
            lambda img: apply_duotone(img, balance=0.55, amount=0.7),
            lambda img: apply_kodak_portra_400(img, strength=0.7),
            lambda img: apply_kodak_gold_200(img, strength=0.7),
        ]
        for img in images:
            for filter_fn in filters:
                res = filter_fn(img)
                arr = np.asarray(res)
                self.assertIsInstance(res, Image.Image)
                self.assertEqual(res.mode, "RGB")
                self.assertEqual(res.size, img.size)
                self.assertTrue(np.isfinite(arr.astype(np.float64)).all())
