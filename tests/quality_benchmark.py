from ._image_support import *


class TestQualityBenchmark(ImageTestCase):
    def test_quality_benchmark_has_no_failures(self):
        report = run_benchmark()
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["warnings"], [])
        self.assertGreater(len(report["filters"]), 0)
        self.assertGreater(len(report["color_transfers"]), 0)
        for row in report["filters"]:
            self.assertGreater(row["elapsed_ms"], 0.0)
            self.assertTrue(np.isfinite(row["banding_plateau"]))
            self.assertIsNotNone(row["delta_e00_mean"])
            if row["scene"] == "portrait":
                self.assertIsNotNone(row["skin_delta_e"])
        for row in report["color_transfers"]:
            self.assertGreater(row["elapsed_ms"], 0.0)

    def test_delta_e00_matches_reference_values(self):
        pairs = [
            ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
            ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
            ((50.0, 2.8361, -74.0200), (50.0, 0.0, -82.7485), 3.4412),
        ]
        for lab1, lab2, expected in pairs:
            got = float(delta_e00(np.array(lab1), np.array(lab2)))
            self.assertAlmostEqual(got, expected, places=3)
        lab = np.array([40.0, 10.0, -20.0])
        self.assertAlmostEqual(float(delta_e00(lab, lab)), 0.0, places=6)

    def test_banding_index_detects_posterization(self):
        ramp = np.tile(np.linspace(25.0, 225.0, 256), (64, 1)).astype(np.uint8)
        posterized = ((ramp // 32) * 32).astype(np.uint8)
        smooth_img = Image.fromarray(ramp, "L").convert("RGB")
        posterized_img = Image.fromarray(posterized, "L").convert("RGB")
        self.assertGreater(banding_index(posterized_img), banding_index(smooth_img))

    def test_image_metrics_include_quality_fields(self):
        ramp = np.tile(np.linspace(20.0, 230.0, 64), (48, 1)).astype(np.uint8)
        metrics = image_metrics(Image.fromarray(ramp, "L").convert("RGB"))
        for key in ("clip_low_ratio", "clip_high_ratio", "grain_sigma", "banding_plateau", "banding_max_step"):
            self.assertIn(key, metrics)
            self.assertTrue(np.isfinite(metrics[key]))

    def test_quality_contact_sheet_generation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "quality_sheet.png")
            result_path = make_contact_sheet(path)
            self.assertTrue(os.path.exists(result_path))
            with Image.open(result_path) as img:
                self.assertEqual(img.mode, "RGB")
                self.assertGreater(img.width, 1000)
                self.assertGreater(img.height, 300)
