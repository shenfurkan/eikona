from ._image_support import *


class TestMasksLuts(ImageTestCase):
    def test_lut_tetrahedral_identity_roundtrip(self):
        size, lut_data, d_min, d_max = generate_identity_lut(9)
        ramp = np.tile(np.linspace(0.0, 255.0, 64), (64, 1))
        img = Image.fromarray(
            np.clip(np.stack([ramp, np.roll(ramp, 20, axis=1), np.roll(ramp, 40, axis=1)], axis=-1), 0, 255).astype(
                np.uint8
            )
        )
        res = apply_lut(img, size, lut_data, d_min, d_max, strength=1.0)
        diff = np.abs(np.asarray(res, dtype=np.float64) - np.asarray(img, dtype=np.float64))
        self.assertLessEqual(float(diff.max()), 1.0)

    def test_masking_tools(self):
        # Test Sky Detection
        sky_mask = detect_sky_mask(self.img)
        self.assertIsInstance(sky_mask, Image.Image)
        self.assertEqual(sky_mask.mode, "L")

        # Test Color Range Mask
        color_mask = generate_color_range_mask(self.img, (135, 206, 250), fuzziness=50)
        self.assertIsInstance(color_mask, Image.Image)
        self.assertEqual(color_mask.mode, "L")

        # Test Grayscale input fallback for color range
        gray_img = self.img.convert("L")
        color_mask_gray = generate_color_range_mask(gray_img, (135, 206, 250), fuzziness=50)
        self.assertIsInstance(color_mask_gray, Image.Image)

    def test_edge_aware_mask_refinement_contract(self):
        sky_mask = detect_sky_mask(self.img)
        color_mask = generate_color_range_mask(self.img, (135, 206, 250), fuzziness=50)
        for mask in [sky_mask, color_mask]:
            arr = np.asarray(mask, dtype=np.float64)
            self.assertEqual(mask.mode, "L")
            self.assertEqual(mask.size, self.img.size)
            self.assertGreaterEqual(float(arr.min()), 0.0)
            self.assertLessEqual(float(arr.max()), 255.0)
            self.assertTrue(np.isfinite(arr).all())

    def test_lut_processing(self):
        # 1. Test built-in LUT generators
        for generator in [generate_warm_lut, generate_cool_lut, generate_bw_lut]:
            size, lut_data, d_min, d_max = generator(N=17)
            self.assertEqual(size, 17)
            self.assertEqual(lut_data.shape, (17, 17, 17, 3))
            self.assertEqual(d_min.shape, (3,))
            self.assertEqual(d_max.shape, (3,))

        # 2. Test apply_lut function
        size, lut_data, d_min, d_max = generate_warm_lut(N=17)
        res = apply_lut(self.img, size, lut_data, d_min, d_max, strength=0.8)
        self.assertIsInstance(res, Image.Image)
        self.assertEqual(res.size, self.img.size)

    def test_lut_invalid_data_falls_back_safely(self):
        invalid_lut = np.full((2, 2, 2, 3), np.nan)
        res = apply_lut(self.img, 2, invalid_lut, np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]), strength=1.0)
        self.assertTrue(np.array_equal(np.asarray(res), np.asarray(self.img)))

        wrong_shape = np.zeros((2, 2, 3), dtype=np.float64)
        res = apply_lut(self.img, 2, wrong_shape, np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]), strength=1.0)
        self.assertTrue(np.array_equal(np.asarray(res), np.asarray(self.img)))

    def test_parse_cube_file(self):
        cube_content = (
            "# Test LUT\n"
            "LUT_3D_SIZE 2\n"
            "DOMAIN_MIN 0.0 0.0 0.0\n"
            "DOMAIN_MAX 1.0 1.0 1.0\n"
            "0.0 0.0 0.0\n"
            "1.0 0.0 0.0\n"
            "0.0 1.0 0.0\n"
            "1.0 1.0 0.0\n"
            "0.0 0.0 1.0\n"
            "1.0 0.0 1.0\n"
            "0.0 1.0 1.0\n"
            "1.0 1.0 1.0\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.cube")
            with open(path, "w", encoding="utf-8") as f:
                f.write(cube_content)
            lut_size, lut_data, domain_min, domain_max = parse_cube_file(path)
            self.assertEqual(lut_size, 2)
            self.assertEqual(lut_data.shape, (2, 2, 2, 3))
            self.assertTrue(np.array_equal(domain_min, np.array([0.0, 0.0, 0.0])))
            self.assertTrue(np.array_equal(domain_max, np.array([1.0, 1.0, 1.0])))
            self.assertAlmostEqual(float(lut_data[0, 0, 0, 0]), 0.0)
            self.assertAlmostEqual(float(lut_data[1, 1, 1, 1]), 1.0)
            self.assertAlmostEqual(float(lut_data[1, 0, 0, 0]), 0.0)

    def test_parse_cube_file_requires_lut_size(self):
        cube_content = "DOMAIN_MIN 0.0 0.0 0.0\n0.0 0.0 0.0\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.cube")
            with open(path, "w", encoding="utf-8") as f:
                f.write(cube_content)
            with self.assertRaises(ValueError):
                parse_cube_file(path)

    def test_parse_cube_file_insufficient_points(self):
        cube_content = "LUT_3D_SIZE 2\n0.0 0.0 0.0\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.cube")
            with open(path, "w", encoding="utf-8") as f:
                f.write(cube_content)
            with self.assertRaises(ValueError):
                parse_cube_file(path)

    def test_generate_identity_lut_passthrough(self):
        N, lut_data, domain_min, domain_max = generate_identity_lut(33)
        self.assertEqual(N, 33)
        self.assertEqual(lut_data.shape, (33, 33, 33, 3))
        for idx in (0, 16, 32):
            val = idx / 32.0
            r, g, b = lut_data[idx, idx, idx]
            self.assertAlmostEqual(float(r), val, places=4)
            self.assertAlmostEqual(float(g), val, places=4)
            self.assertAlmostEqual(float(b), val, places=4)
