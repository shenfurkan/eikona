from ._image_support import *


class TestColorTransfer(ImageTestCase):
    def test_color_conversions(self):
        arr = np.array(self.img, dtype=np.float64) / 255.0
        lab = rgb_to_lab(arr)
        rgb = lab_to_rgb(lab)
        self.assertEqual(rgb.shape, (100, 100, 3))

    def test_linear_srgb_roundtrip(self):
        samples = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [0.18, 0.42, 0.73],
                [0.95, 0.12, 0.04],
            ],
            dtype=np.float64,
        )
        roundtrip = _linear_to_srgb(_srgb_to_linear(samples))
        self.assertLess(float(np.max(np.abs(roundtrip - samples))), 1e-10)

    def test_oklab_roundtrip_and_oklch_edge_cases(self):
        samples = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [0.5, 0.5, 0.5],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.1, 0.8, 0.25],
            ],
            dtype=np.float64,
        )
        oklab = _rgb_to_oklab(samples)
        oklch = _oklab_to_oklch(oklab)
        rgb = _oklab_to_rgb(_oklch_to_oklab(oklch))
        self.assertLess(float(np.max(np.abs(rgb - samples))), 2e-6)
        self.assertLess(float(np.max(oklch[:3, 1])), 1e-6)
        self.assertTrue(np.isfinite(oklch).all())

    def test_oklch_gamut_mapping_preserves_hue_and_avoids_hard_clip(self):
        rgb = np.array(
            [
                [1.0, 0.05, 0.02],
                [0.02, 0.45, 1.0],
                [0.1, 0.9, 0.2],
            ],
            dtype=np.float64,
        )
        oklch = _oklab_to_oklch(_rgb_to_oklab(rgb))
        oklch[..., 1] *= 3.2
        mapped = _oklch_to_rgb_gamut_mapped(oklch)
        mapped_arr = mapped.astype(np.float64)
        mapped_oklch = _oklab_to_oklch(_rgb_to_oklab(mapped_arr / 255.0))
        hue_delta = np.abs(np.angle(np.exp(1j * (mapped_oklch[..., 2] - oklch[..., 2]))))
        clipped = np.any((mapped_arr <= 1.0) | (mapped_arr >= 254.0), axis=-1)
        self.assertFalse(bool(np.any(clipped)))
        self.assertLess(float(np.mean(hue_delta)), 0.06)

    def test_local_tone_helpers_are_finite_and_edge_aware(self):
        arr = np.zeros((48, 64), dtype=np.float64)
        arr[:, :32] = 0.22
        arr[:, 32:] = 0.78
        arr[18:30, 18:46] += 0.08
        arr = np.clip(arr, 0.0, 1.0)
        base, detail = _multi_scale_detail(arr)
        retinex = _retinex_luminance(arr)
        toned = _local_laplacian_tone(arr, strength=0.8)
        self.assertTrue(np.isfinite(base).all())
        self.assertTrue(np.isfinite(detail).all())
        self.assertTrue(np.isfinite(retinex).all())
        self.assertTrue(np.isfinite(toned).all())
        self.assertGreater(float(np.abs(np.diff(toned, axis=1)).mean()), float(np.abs(np.diff(arr, axis=1)).mean()))
        self.assertGreaterEqual(float(toned.min()), 0.0)
        self.assertLessEqual(float(toned.max()), 1.0)

    def test_film_density_and_print_curves_are_monotonic(self):
        x = np.linspace(0.0, 1.0, 512)
        density = _film_density_curve(x, gamma=0.92)
        printed = _print_response_curve(x, contrast=1.08)
        self.assertTrue(np.isfinite(density).all())
        self.assertTrue(np.isfinite(printed).all())
        self.assertTrue(np.all(np.diff(density) >= -1e-8))
        self.assertTrue(np.all(np.diff(printed) >= -1e-8))
        self.assertGreater(float(density[0]), 0.0)
        self.assertLess(float(density[-1]), 1.0)

    def test_color_transfers(self):
        # Test standard color transfer
        res1 = color_transfer(self.img, self.target_img, strength=0.8)
        self.assertIsInstance(res1, Image.Image)
        self.assertEqual(res1.size, (100, 100))

        # Test covariance color transfer
        res2 = color_transfer_covariance(self.img, self.target_img, strength=0.8)
        self.assertIsInstance(res2, Image.Image)

        # Test histogram color transfer
        res3 = color_transfer_histogram(self.img, self.target_img, strength=0.8)
        self.assertIsInstance(res3, Image.Image)

        # Test kmeans color transfer
        res4 = color_transfer_kmeans(self.img, self.target_img, K=3, strength=0.8)
        self.assertIsInstance(res4, Image.Image)

    def test_color_transfers_accept_grayscale(self):
        gray_source = self.img.convert("L")
        gray_target = self.target_img.convert("L")
        transfers = [
            lambda: color_transfer(gray_source, gray_target, strength=0.8),
            lambda: color_transfer_covariance(gray_source, gray_target, strength=0.8),
            lambda: color_transfer_histogram(gray_source, gray_target, strength=0.8),
            lambda: color_transfer_kmeans(gray_source, gray_target, K=3, strength=0.8),
        ]
        for transfer_fn in transfers:
            res = transfer_fn()
            self.assertIsInstance(res, Image.Image)
            self.assertEqual(res.mode, "RGB")
            self.assertEqual(res.size, gray_target.size)

    def test_color_transfers_handle_tiny_and_constant_images(self):
        cases = [
            (Image.new("RGB", (1, 1), color=(20, 200, 90)), Image.new("RGB", (1, 1), color=(180, 40, 220))),
            (Image.new("L", (2, 2), color=40), Image.new("L", (2, 2), color=220)),
            (Image.new("RGB", (8, 8), color=(255, 255, 255)), Image.new("RGB", (8, 8), color=(0, 0, 0))),
        ]
        transfer_fns = [
            lambda src, tgt, strength: color_transfer(src, tgt, strength=strength),
            lambda src, tgt, strength: color_transfer_covariance(src, tgt, strength=strength),
            lambda src, tgt, strength: color_transfer_histogram(src, tgt, strength=strength),
            lambda src, tgt, strength: color_transfer_kmeans(src, tgt, K=5, strength=strength),
        ]
        for source, target in cases:
            for transfer_fn in transfer_fns:
                res = transfer_fn(source, target, 1.0)
                arr = np.asarray(res, dtype=np.float64)
                self.assertIsInstance(res, Image.Image)
                self.assertEqual(res.mode, "RGB")
                self.assertEqual(res.size, target.size)
                self.assertTrue(np.isfinite(arr).all())

    def test_color_transfer_strength_zero_preserves_target(self):
        transfer_fns = [
            lambda src, tgt: color_transfer(src, tgt, strength=0.0),
            lambda src, tgt: color_transfer_covariance(src, tgt, strength=0.0),
            lambda src, tgt: color_transfer_histogram(src, tgt, strength=0.0),
            lambda src, tgt: color_transfer_kmeans(src, tgt, K=3, strength=0.0),
        ]
        target_rgb = np.asarray(self.target_img.convert("RGB"))
        for transfer_fn in transfer_fns:
            res = transfer_fn(self.img, self.target_img)
            self.assertTrue(np.array_equal(np.asarray(res), target_rgb))

    def test_color_transfer_quality_metrics_move_toward_reference(self):
        source, target = make_quality_pair()
        source_mean, source_std = lab_mean_std(source)
        target_mean, target_std = lab_mean_std(target)
        target_mean_dist = np.linalg.norm(target_mean - source_mean)
        target_std_dist = np.linalg.norm(target_std - source_std)

        transfers = [
            color_transfer(source, target, strength=1.0),
            color_transfer_covariance(source, target, strength=1.0),
            color_transfer_histogram(source, target, strength=1.0),
            color_transfer_kmeans(source, target, K=4, strength=1.0),
        ]
        for res in transfers:
            res_mean, _ = lab_mean_std(res)
            self.assertLess(np.linalg.norm(res_mean - source_mean), target_mean_dist)

        reinhard_mean, reinhard_std = lab_mean_std(transfers[0])
        self.assertLess(np.linalg.norm(reinhard_std - source_std), target_std_dist)
        self.assertLess(np.linalg.norm(reinhard_mean - source_mean), 4.0)

        source_cov = lab_covariance(source)
        target_cov = lab_covariance(target)
        covariance_cov = lab_covariance(transfers[1])
        self.assertLess(np.linalg.norm(covariance_cov - source_cov), np.linalg.norm(target_cov - source_cov))
