from ._gui_support import *


class TestGuiBasics(GuiTestCase):
    @unittest.skipIf(not HAS_TCL, "Tcl/Tk not available")
    def test_gui_initialization(self):
        from main import ColorTransferApp

        try:
            app = ColorTransferApp()
        except Exception as e:
            self.skipTest(f"Tcl/Tk failed to initialize: {e}")
        app.update_idletasks()
        destroy_app(app)

    @unittest.skipIf(not HAS_TCL, "Tcl/Tk not available")
    def test_gui_control_states_follow_active_choices(self):
        from main import ColorTransferApp

        try:
            app = ColorTransferApp()
        except Exception as e:
            self.skipTest(f"Tcl/Tk failed to initialize: {e}")
        app.update_idletasks()

        try:
            self.assertEqual(str(app.preset_strength_scale.cget("state")), "disabled")
            self.assertEqual(str(app.lut_strength_scale.cget("state")), "disabled")
            self.assertEqual(str(app.split_strength_scale.cget("state")), "disabled")
            self.assertEqual(str(app.aesthetic_scale.cget("state")), "disabled")

            app.preset_var.set("Teal & Orange")
            app._update_dependent_control_states()
            self.assertEqual(str(app.preset_strength_scale.cget("state")), "normal")

            app.lut_var.set("Warm Amber (Built-in)")
            app._update_dependent_control_states()
            self.assertEqual(str(app.lut_strength_scale.cget("state")), "normal")

            app.split_highlight_var.set("Golden")
            app._update_dependent_control_states()
            self.assertEqual(str(app.split_strength_scale.cget("state")), "normal")

            app.aesthetic_var.set("Bayer Dithering")
            app._update_aesthetic_ui_state()
            self.assertEqual(str(app.aesthetic_scale.cget("state")), "normal")
        finally:
            destroy_app(app)

    @unittest.skipIf(not HAS_TCL, "Tcl/Tk not available")
    def test_mask_mode_is_editable_in_single_view_with_result(self):
        from main import ColorTransferApp

        try:
            app = ColorTransferApp()
        except Exception as e:
            self.skipTest(f"Tcl/Tk failed to initialize: {e}")
        app.live_var.set(False)
        app.target_img = self.img
        app.result_img = self.img.copy()
        app.mask_img = Image.new("L", self.img.size, 0)
        app.mask_enabled_var.set(True)

        try:
            app._set_view_mode("Single")
            app.update_idletasks()

            self.assertTrue(app.canvases[1].master.grid_info())
            self.assertFalse(app.canvases[2].master.grid_info())

            cx = app.target_x + app.target_sw // 2
            cy = app.target_y + app.target_sh // 2
            app._paint_mask(cx, cy)

            self.assertGreater(int(np.asarray(app.mask_img).sum()), 0)
        finally:
            destroy_app(app)

    @unittest.skipIf(not HAS_TCL, "Tcl/Tk not available")
    def test_gui_without_source(self):
        from main import ColorTransferApp

        try:
            app = ColorTransferApp()
        except Exception as e:
            self.skipTest(f"Tcl/Tk failed to initialize: {e}")
        app.target_img = self.img
        app.source_img = None
        params = {
            "method": "Standard (Reinhard)",
            "k_clusters": 5,
            "strength": 0.5,
            "shadows": 0.0,
            "midtones": 1.0,
            "exposure": 0.0,
            "saturation": 1.0,
            "contrast": 1.0,
            "temp": 0.0,
            "tint": 0.0,
            "neutral_protect": 0.0,
            "preset": "None",
            "preset_strength": 1.0,
            "grain": 0.0,
            "halation": 0.0,
            "aesthetic": "None",
            "aesthetic_param": 0.5,
            "vignette": 0.0,
            "sharpness": 1.0,
            "split_highlight": "None",
            "split_shadow": "None",
            "split_strength": 0.5,
            "denoise": 0.0,
            "hsl_color": "Red",
            "hsl_hue": 0.0,
            "hsl_sat": 0.0,
            "hsl_lum": 0.0,
            "lut_name": "None",
            "lut_strength": 1.0,
            "lut_data_tuple": None,
            "source": None,
            "target": self.img,
            "mask": None,
        }
        app._do_transfer(params)
        app.update_idletasks()
        destroy_app(app)

    @unittest.skipIf(not HAS_TCL, "Tcl/Tk not available")
    def test_job_id_cancellation_ignores_obsolete(self):
        from main import ColorTransferApp

        try:
            app = ColorTransferApp()
        except Exception as e:
            self.skipTest(f"Tcl/Tk failed to initialize: {e}")
        app.target_img = self.img
        app.source_img = self.img

        # Start a transfer, then increment job_id, and verify the old callback is ignored
        app.current_job_id = 42
        app._on_transfer_done_safe(self.img, job_id=41)  # obsolete job id
        self.assertIsNone(app.result_img)  # Should not set result image

        app._on_transfer_done_safe(self.img, job_id=42)  # matching job id
        self.assertEqual(app.result_img, self.img)  # Should set result image
        destroy_app(app)

    def test_main_entrypoint_exists(self):
        from main import main

        self.assertTrue(callable(main))

    def test_stability_gate_thread_worker_uses_after_for_ui_callbacks(self):
        import inspect

        from main import ColorTransferApp

        src = inspect.getsource(ColorTransferApp._do_transfer)
        self.assertIn("self.after(0, self._on_transfer_done_safe", src)
        self.assertIn("self.after(0, self._on_transfer_error", src)
        self.assertIn("self.after(0, self._on_export_done_safe", src)
        self.assertIn("self.after(0, self._on_export_error", src)
        self.assertNotIn("self.result_img =", src)
        self.assertNotIn("self._set_status(", src)
