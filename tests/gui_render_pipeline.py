from ._gui_support import *


class TestGuiRenderPipeline(GuiRenderTestCase):
    @unittest.skipIf(not HAS_TCL, "Tcl/Tk not available")
    def test_render_pipeline_noop_contracts(self):
        from main import ColorTransferApp

        try:
            app = ColorTransferApp()
        except Exception as e:
            self.skipTest(f"Tcl/Tk failed to initialize: {e}")
        app.live_var.set(False)

        target_arr = np.array(
            [
                [[0, 0, 0], [2, 2, 2], [128, 128, 128], [253, 253, 253], [255, 255, 255]],
                [[10, 20, 30], [40, 50, 60], [70, 80, 90], [100, 110, 120], [130, 140, 150]],
            ],
            dtype=np.uint8,
        )
        target = Image.fromarray(target_arr)
        source = Image.new("RGB", target.size, (230, 40, 80))

        try:
            app.target_img = target
            app.target_img_full = target.copy()
            expected = np.asarray(target)

            params = app._collect_render_params(is_full_res=False, job_id=1)
            self.assertTrue(np.array_equal(np.asarray(app._render_pipeline(params)), expected))

            app.source_img = source
            app.strength_var.set(0.0)
            params = app._collect_render_params(is_full_res=False, job_id=2)
            self.assertTrue(np.array_equal(np.asarray(app._render_pipeline(params)), expected))

            app.source_img = None
            app.strength_var.set(1.0)
            app.aesthetic_var.set("Bayer Dithering")
            app.aesthetic_param_var.set(0.0)
            params = app._collect_render_params(is_full_res=False, job_id=3)
            self.assertTrue(np.array_equal(np.asarray(app._render_pipeline(params)), expected))

            app.source_img = source
            app.aesthetic_var.set("None")
            app.mask_enabled_var.set(True)
            app.mask_img = Image.new("L", target.size, 0)
            params = app._collect_render_params(is_full_res=False, job_id=4)
            self.assertTrue(np.array_equal(np.asarray(app._render_pipeline(params)), expected))
        finally:
            destroy_app(app)

    @unittest.skipIf(not HAS_TCL, "Tcl/Tk not available")
    def test_render_pipeline_mask_selected_and_outside_modes(self):
        from main import ColorTransferApp

        try:
            app = ColorTransferApp()
        except Exception as e:
            self.skipTest(f"Tcl/Tk failed to initialize: {e}")
        app.live_var.set(False)

        target = Image.new("RGB", (8, 4), (64, 64, 64))
        mask = Image.new("L", target.size, 0)
        mask_arr = np.asarray(mask).copy()
        mask_arr[:, :4] = 255
        mask = Image.fromarray(mask_arr)

        try:
            app.target_img = target
            app.target_img_full = target.copy()
            app.mask_img = mask
            app.mask_enabled_var.set(True)
            app.exposure_var.set(1.0)

            params = app._collect_render_params(is_full_res=False, job_id=1)
            selected = np.asarray(app._render_pipeline(params))
            original = np.asarray(target)
            self.assertFalse(np.array_equal(selected[:, :4], original[:, :4]))
            self.assertTrue(np.array_equal(selected[:, 4:], original[:, 4:]))

            app.mask_apply_mode_var.set("Apply to Outside Selected")
            params = app._collect_render_params(is_full_res=False, job_id=2)
            outside = np.asarray(app._render_pipeline(params))
            self.assertTrue(np.array_equal(outside[:, :4], original[:, :4]))
            self.assertFalse(np.array_equal(outside[:, 4:], original[:, 4:]))
        finally:
            destroy_app(app)

    @unittest.skipIf(not HAS_TCL, "Tcl/Tk not available")
    def test_full_res_export_render_save_does_not_replace_preview_result(self):
        from main import ColorTransferApp

        try:
            app = ColorTransferApp()
        except Exception as e:
            self.skipTest(f"Tcl/Tk failed to initialize: {e}")
        app.live_var.set(False)

        preview = Image.new("RGB", (10, 8), (80, 90, 100))
        full = Image.new("RGBA", (25, 17), (80, 90, 100, 255))
        sentinel = Image.new("RGB", (3, 3), (1, 2, 3))

        try:
            app.target_img = preview
            app.target_img_full = full
            app.result_img = sentinel
            app.exposure_var.set(0.5)
            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, "export.jpg")
                params = app._collect_render_params(is_full_res=True, export_path=path)
                rendered = app._render_pipeline(params)
                saved_path = app._save_rendered_image(rendered, path)
                self.assertIs(app.result_img, sentinel)
                with Image.open(saved_path) as saved:
                    self.assertEqual(saved.size, full.size)
                    self.assertEqual(saved.mode, "RGB")
        finally:
            destroy_app(app)

    @unittest.skipIf(not HAS_TCL, "Tcl/Tk not available")
    def test_target_load_invalidates_existing_preview_jobs(self):
        from main import ColorTransferApp

        try:
            app = ColorTransferApp()
        except Exception as e:
            self.skipTest(f"Tcl/Tk failed to initialize: {e}")
        app.live_var.set(False)
        try:
            app.current_job_id = 10
            app._on_target_loaded(self.img.copy())
            self.assertGreater(app.current_job_id, 10)
            self.assertIsNotNone(app.target_img_full)
        finally:
            destroy_app(app)

    @unittest.skipIf(not HAS_TCL, "Tcl/Tk not available")
    def test_stability_gate_default_load_preview_and_save_flow(self):
        from main import ColorTransferApp

        try:
            app = ColorTransferApp()
        except Exception as e:
            self.skipTest(f"Tcl/Tk failed to initialize: {e}")

        target, source = self._make_stability_pair(size=(24, 18))

        try:
            app.live_var.set(False)
            self.assertIsNone(app.source_img)
            self.assertIsNone(app.target_img)
            self.assertIsNone(app.result_img)
            self.assertIsNone(app._collect_render_params(is_full_res=False, job_id=0))

            app._on_source_loaded(source.copy())
            app._on_target_loaded(target.copy())
            app.update_idletasks()

            self.assertIsNotNone(app.source_img)
            self.assertIsNotNone(app.source_img_full)
            self.assertIsNotNone(app.target_img)
            self.assertIsNotNone(app.target_img_full)

            app.current_job_id = 77
            params = app._collect_render_params(is_full_res=False, job_id=77)
            rendered = app._render_pipeline(params)
            self._assert_render_contract(rendered, app.target_img.size)

            app.is_processing = True
            app._on_transfer_done_safe(rendered, job_id=77)
            self.assertIs(app.result_img, rendered)

            with tempfile.TemporaryDirectory() as tmpdir:
                jpg_path = os.path.join(tmpdir, "stable_export.jpg")
                saved_path = app._save_rendered_image(rendered, jpg_path)
                with Image.open(saved_path) as saved:
                    self.assertEqual(saved.mode, "RGB")
                    self.assertEqual(saved.size, rendered.size)
        finally:
            destroy_app(app)

    @unittest.skipIf(not HAS_TCL, "Tcl/Tk not available")
    def test_stability_gate_background_thread_schedules_ui_callbacks(self):
        from main import ColorTransferApp

        try:
            app = ColorTransferApp()
        except Exception as e:
            self.skipTest(f"Tcl/Tk failed to initialize: {e}")

        target, source = self._make_stability_pair(size=(18, 12))

        try:
            app.live_var.set(False)
            app.source_img = source
            app.source_img_full = source.copy()
            app.target_img = target
            app.target_img_full = target.copy()
            app.current_job_id = 91
            params = app._collect_render_params(is_full_res=False, job_id=91)

            scheduled = []

            def fake_after(delay_ms, callback=None, *args):
                scheduled.append((delay_ms, getattr(callback, "__name__", None), args))
                return "stable-after-id"

            app.after = fake_after
            app._do_transfer(params)

            self.assertIsNone(app.result_img)
            self.assertEqual(len(scheduled), 1)
            self.assertEqual(scheduled[0][0], 0)
            self.assertEqual(scheduled[0][1], "_on_transfer_done_safe")
            self.assertEqual(scheduled[0][2][1], 91)
        finally:
            destroy_app(app)

    @unittest.skipIf(not HAS_TCL, "Tcl/Tk not available")
    def test_render_pipeline_discrete_combination_stability_matrix(self):
        from main import ColorTransferApp

        try:
            app = ColorTransferApp()
        except Exception as e:
            self.skipTest(f"Tcl/Tk failed to initialize: {e}")

        target, source = self._make_stability_pair()
        mask = self._half_mask(target.size)
        palettes = [
            "RGB Split",
            "Acid Pop",
            "Cyber Cyan/Magenta",
            "Toxic Green",
            "Solar Rave",
            "Riso Pink/Teal",
            "Riso Blue/Red",
            "Riso Purple/Green",
            "Mono Chrome",
        ]
        aesthetics = [
            "Bayer Dithering",
            "Floyd-Steinberg Dither",
            "Halftone Dots",
            "Scanlines",
            "Pixel Sorting",
            "Threshold",
            "Risograph Baskı (Riso)",
            "Xerox Fotokopi",
            "Deep Fried Meme",
            "CRT Tüplü Ekran",
            "Y2K Estetiği",
            "Glitch Art (Data Bending)",
            "Acid Graphics (Neon Map)",
            "Filmic Haze (Golden Smog)",
            "Noir Push (Gritty B&W)",
            "Cobalt Cream Print",
            "Orton Effect (Dreamy)",
            "Analog Light Leaks",
            "Dust & Scratches",
            "Retro Date Stamp",
            "Newspaper Print (Gazette)",
            "Red City NY (Selective Red)",
            "Red Neon Night (Infrared)",
            "Blue Hour Towers (NYC)",
            "Fujifilm Film Sim (Chrome)",
            "90s Analog Print (Kodak)",
            "Velvet Matte (Sensitometry)",
            "FD Dispersion (Vintage)",
            "Highlight Roll-Off",
            "Black Pro-Mist (Moffat)",
            "Fraunhofer Starburst",
            "Petzval Swirl (1840)",
            "CCD Smear (Y2K)",
            "Entropic OT Grade",
            "Shutter Drag",
        ]
        methods = ["Global (Reinhard)", "3D Covariance (OT)", "Histogram Match", "Local (K-Means ML)"]

        def reset_state():
            app.live_var.set(False)
            app.source_img = source
            app.source_img_full = source.copy()
            app.target_img = target
            app.target_img_full = target.copy()
            app.mask_img = None
            app.mask_enabled_var.set(False)
            app.mask_apply_mode_var.set("Apply to Selected")
            app.mask_feather_var.set(0.0)
            app.method_var.set("Global (Reinhard)")
            app.k_clusters_var.set(3)
            app.strength_var.set(0.72)
            app.neutral_protect_var.set(0.0)
            app.temp_var.set(0.0)
            app.tint_var.set(0.0)
            app.exposure_var.set(0.0)
            app.contrast_var.set(1.0)
            app.shadows_var.set(0.0)
            app.midtones_var.set(1.0)
            app.saturation_var.set(1.0)
            app.hsl_color_var.set("Red")
            app.hsl_hue_var.set(0.0)
            app.hsl_sat_var.set(0.0)
            app.hsl_lum_var.set(0.0)
            app.split_highlight_var.set("None")
            app.split_shadow_var.set("None")
            app.split_strength_var.set(0.5)
            app.preset_var.set("None")
            app.preset_strength_var.set(1.0)
            app.lut_var.set("None")
            app.lut_strength_var.set(1.0)
            app.denoise_var.set(0.0)
            app.dehaze_var.set(0.0)
            app.sharpness_var.set(1.0)
            app.vignette_var.set(0.0)
            app.halation_var.set(0.0)
            app.grain_var.set(0.0)
            app.aesthetic_var.set("None")
            app.aesthetic_param_var.set(0.55)
            app.aesthetic_palette_var.set("RGB Split")

        def render_case(name, mutate):
            reset_state()
            mutate()
            params = app._collect_render_params(is_full_res=False, job_id=1)
            self.assertIsNotNone(params, name)
            result = app._render_pipeline(params)
            self._assert_render_contract(result, target.size)

        cases = []

        for method in methods:
            cases.append((f"method:{method}", lambda method=method: app.method_var.set(method)))

        for hsl_color in ["Red", "Orange", "Yellow", "Green", "Aqua/Blue", "Purple/Magenta"]:

            def mutate_hsl_color(hsl_color=hsl_color):
                app.source_img = None
                app.source_img_full = None
                app.hsl_color_var.set(hsl_color)
                app.hsl_hue_var.set(14.0)
                app.hsl_sat_var.set(0.18)
                app.hsl_lum_var.set(-0.08)

            cases.append((f"hsl-color:{hsl_color}", mutate_hsl_color))

        for method in methods:

            def mutate_method_mask(method=method):
                app.method_var.set(method)
                app.mask_img = mask
                app.mask_enabled_var.set(True)

            cases.append((f"method-mask-selected:{method}", mutate_method_mask))

        def outside_mask_combo():
            app.method_var.set("Histogram Match")
            app.mask_img = mask
            app.mask_enabled_var.set(True)
            app.mask_apply_mode_var.set("Apply to Outside Selected")
            app.exposure_var.set(0.6)
            app.aesthetic_var.set("Scanlines")
            app.aesthetic_param_var.set(0.45)

        cases.append(("mask-outside-with-photo-and-aesthetic-controls", outside_mask_combo))

        def adjustments_without_source():
            app.source_img = None
            app.source_img_full = None
            app.temp_var.set(24.0)
            app.tint_var.set(-18.0)
            app.exposure_var.set(0.45)
            app.contrast_var.set(1.25)
            app.shadows_var.set(12.0)
            app.midtones_var.set(1.18)
            app.saturation_var.set(1.22)
            app.hsl_color_var.set("Aqua/Blue")
            app.hsl_hue_var.set(-18.0)
            app.hsl_sat_var.set(0.2)
            app.hsl_lum_var.set(-0.12)
            app.denoise_var.set(0.25)
            app.sharpness_var.set(1.45)
            app.vignette_var.set(-0.22)

        cases.append(("adjustments-without-source", adjustments_without_source))

        for preset in ["Teal & Orange", "Vintage Matte", "Bleach Bypass"]:
            cases.append((f"preset:{preset}", lambda preset=preset: app.preset_var.set(preset)))

        for lut_name in [
            "Warm Amber (Built-in)",
            "Cool Teal (Built-in)",
            "Contrast B&W (Built-in)",
            "Load Custom LUT...",
        ]:

            def mutate_lut(lut_name=lut_name):
                app.lut_var.set(lut_name)
                app.lut_strength_var.set(0.65)

            cases.append((f"lut:{lut_name}", mutate_lut))

        for highlight in ["None", "Golden", "Blue", "Green", "Magenta"]:
            for shadow in ["None", "Teal", "Warm", "Green", "Purple"]:
                if highlight == "None" and shadow == "None":
                    continue

                def mutate_split(highlight=highlight, shadow=shadow):
                    app.split_highlight_var.set(highlight)
                    app.split_shadow_var.set(shadow)
                    app.split_strength_var.set(0.7)

                cases.append((f"split:{highlight}/{shadow}", mutate_split))

        for aesthetic in aesthetics:
            cases.append((f"aesthetic:{aesthetic}", lambda aesthetic=aesthetic: app.aesthetic_var.set(aesthetic)))

        for aesthetic in ["Risograph Baskı (Riso)", "Glitch Art (Data Bending)", "Acid Graphics (Neon Map)"]:
            for palette in palettes:

                def mutate_palette(aesthetic=aesthetic, palette=palette):
                    app.source_img = None
                    app.source_img_full = None
                    app.aesthetic_var.set(aesthetic)
                    app.aesthetic_palette_var.set(palette)
                    app.aesthetic_param_var.set(0.62)

                cases.append((f"palette:{aesthetic}:{palette}", mutate_palette))

        def all_controls_layered():
            app.method_var.set("3D Covariance (OT)")
            app.strength_var.set(0.62)
            app.neutral_protect_var.set(0.35)
            app.temp_var.set(-16.0)
            app.tint_var.set(14.0)
            app.exposure_var.set(0.35)
            app.contrast_var.set(1.18)
            app.shadows_var.set(9.0)
            app.midtones_var.set(0.9)
            app.saturation_var.set(1.16)
            app.hsl_color_var.set("Orange")
            app.hsl_hue_var.set(12.0)
            app.hsl_sat_var.set(-0.18)
            app.hsl_lum_var.set(0.1)
            app.split_highlight_var.set("Golden")
            app.split_shadow_var.set("Teal")
            app.preset_var.set("Vintage Matte")
            app.preset_strength_var.set(0.45)
            app.lut_var.set("Cool Teal (Built-in)")
            app.lut_strength_var.set(0.35)
            app.denoise_var.set(0.12)
            app.dehaze_var.set(0.18)
            app.sharpness_var.set(1.35)
            app.vignette_var.set(0.25)
            app.halation_var.set(0.25)
            app.grain_var.set(0.2)
            app.aesthetic_var.set("Glitch Art (Data Bending)")
            app.aesthetic_palette_var.set("Cyber Cyan/Magenta")
            app.aesthetic_param_var.set(0.32)
            app.mask_img = mask
            app.mask_enabled_var.set(True)
            app.mask_feather_var.set(1.25)

        cases.append(("layered-controls-with-feathered-mask", all_controls_layered))

        try:
            for name, mutate in cases:
                with self.subTest(name=name):
                    render_case(name, mutate)
        finally:
            destroy_app(app)

    @unittest.skipIf(not HAS_TCL, "Tcl/Tk not available")
    def test_full_res_feathered_mask_render_keeps_export_size(self):
        from main import ColorTransferApp

        try:
            app = ColorTransferApp()
        except Exception as e:
            self.skipTest(f"Tcl/Tk failed to initialize: {e}")

        preview, source = self._make_stability_pair(size=(18, 12))
        full = preview.resize((54, 36), Image.Resampling.BILINEAR)
        source_full = source.resize((54, 36), Image.Resampling.BILINEAR)

        try:
            app.live_var.set(False)
            app.target_img = preview
            app.target_img_full = full
            app.source_img = source
            app.source_img_full = source_full
            app.mask_img = self._half_mask(preview.size)
            app.mask_enabled_var.set(True)
            app.mask_feather_var.set(2.0)
            app.method_var.set("Global (Reinhard)")
            app.strength_var.set(0.8)
            app.exposure_var.set(0.35)

            params = app._collect_render_params(is_full_res=True, job_id=1)
            rendered = app._render_pipeline(params)
            self._assert_render_contract(rendered, full.size)
        finally:
            destroy_app(app)
