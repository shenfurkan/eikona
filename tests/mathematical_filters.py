from eikona.image_processing import (
    _ccd_bleed_linear,
    _contract_highlight_chroma,
    _halation_scatter_linear,
    _moffat_scatter_linear,
    _oklab_to_oklch,
    _petzval_blur_linear,
    _petzval_fields,
    _rgb_to_oklab,
    _shutter_streak_linear,
    _sinkhorn,
    _spike_directions,
    _srgb_to_linear,
    _starburst_linear,
    _velocity_field,
    _velvet_matte_curve,
    apply_ccd_smear,
    apply_diffraction_starburst,
    apply_dispersive_aberration,
    apply_highlight_color_volume,
    apply_moffat_diffusion,
    apply_petzval_bokeh,
    apply_shutter_drag,
    apply_velvet_matte,
    color_transfer_optimal_transport,
)

from ._image_support import *


class TestMathematicalFilters(ImageTestCase):
    def test_velvet_matte_noop_is_identity(self):
        self.assertIs(apply_velvet_matte(self.img, 0.0), self.img)

    def test_velvet_matte_lifts_blacks_monotonically(self):
        ramp = np.tile(np.arange(256, dtype=np.uint8)[None, :, None], (8, 1, 3))
        out = np.asarray(apply_velvet_matte(Image.fromarray(ramp), strength=1.0), dtype=np.float64)
        row = out[0, :, 0]
        self.assertGreater(float(row[0]), 0.0)
        self.assertGreaterEqual(float(np.min(np.diff(row))), 0.0)
        self.assertEqual(float(row[-1]), 255.0)

    def test_velvet_matte_curve_is_c2_monotone(self):
        knee = 0.4
        lift = knee / 3.0
        eps = 1e-6
        left = (_velvet_matte_curve(knee - eps, lift, knee) - _velvet_matte_curve(knee - 2 * eps, lift, knee)) / eps
        right = (_velvet_matte_curve(knee + 2 * eps, lift, knee) - _velvet_matte_curve(knee + eps, lift, knee)) / eps
        self.assertAlmostEqual(float(left), 1.0, places=4)
        self.assertAlmostEqual(float(right), 1.0, places=4)
        self.assertAlmostEqual(float(_velvet_matte_curve(np.array(knee), lift, knee)), knee, places=12)
        slopes = np.diff(_velvet_matte_curve(np.linspace(0.0, 1.0, 4096), lift, knee))
        self.assertGreaterEqual(float(slopes.min()), -1e-12)

    def test_highlight_color_volume_noop_gamut_and_hue(self):
        self.assertIs(apply_highlight_color_volume(self.img, 0.0), self.img)
        bright = np.full((32, 32, 3), (255, 205, 120), dtype=np.uint8)
        out = apply_highlight_color_volume(Image.fromarray(bright), roll_off=1.0)
        self.assertEqual(out.size, (32, 32))
        self.assertEqual(out.mode, "RGB")
        before = _oklab_to_oklch(_rgb_to_oklab(bright.astype(np.float64) / 255.0))
        after = _oklab_to_oklch(_rgb_to_oklab(np.asarray(out, dtype=np.float64) / 255.0))
        self.assertGreater(float(before[..., 1].mean()), float(after[..., 1].mean()))
        contracted = _contract_highlight_chroma(before, roll_off=1.0)
        hue_delta = np.abs((before[..., 2] - contracted[..., 2] + np.pi) % (2.0 * np.pi) - np.pi)
        self.assertLess(float(hue_delta.max()), 1e-5)
        self.assertLessEqual(float(np.max(contracted[..., 1] - before[..., 1])), 1e-12)

    def test_dispersive_aberration_contracts(self):
        self.assertIs(apply_dispersive_aberration(self.img, 0.0), self.img)
        center = (self.img.size[0] // 2, self.img.size[1] // 2)
        out = apply_dispersive_aberration(self.img, dispersion=1.0, center=center)
        self.assertEqual(out.size, self.img.size)
        self.assertEqual(out.mode, "RGB")
        out_arr = np.asarray(out, dtype=np.float64)
        in_arr = np.asarray(self.img, dtype=np.float64)
        self.assertTrue(np.array_equal(out_arr[..., 1], in_arr[..., 1]))
        self.assertTrue(np.array_equal(out_arr[center[1], center[0]], in_arr[center[1], center[0]]))
        flux_in = float(_srgb_to_linear(in_arr / 255.0).sum())
        flux_out = float(_srgb_to_linear(out_arr / 255.0).sum())
        self.assertLess(abs(flux_out - flux_in) / flux_in, 1e-3)

    def test_moffat_diffusion_noop_black_and_flux(self):
        self.assertIs(apply_moffat_diffusion(self.img, 0.0), self.img)
        black = np.zeros((64, 64, 3), dtype=np.float64)
        scattered = _moffat_scatter_linear(black, strength=1.0, radius=3.0)
        self.assertEqual(float(np.abs(scattered).max()), 0.0)

        arr = np.zeros((96, 96, 3), dtype=np.float64)
        arr[40:56, 40:56] = 1.0
        out = _moffat_scatter_linear(arr, strength=0.8, radius=3.0)
        self.assertLess(abs(float(out.sum()) - float(arr.sum())) / float(arr.sum()), 1e-5)
        peak_in = float(arr[48, 48, 0])
        peak_out = float(out[48, 48, 0])
        self.assertLess(peak_out, peak_in)
        self.assertGreater(float(out[38, 48, 0]), 0.0)

    def test_halation_blue_invariance_and_threshold(self):
        rng = np.random.default_rng(7)
        arr = rng.random((48, 64, 3)) * 0.6
        arr[10:20, 30:40, 0] = 1.0
        eff, bright = _halation_scatter_linear(arr, 0.2, 5.0), _halation_scatter_linear(arr, 0.9, 5.0)
        np.testing.assert_array_equal(eff[..., 2], arr[..., 2])
        np.testing.assert_array_equal(bright[..., 2], arr[..., 2])
        self.assertGreater(float((bright - arr)[..., 0].sum()), float((eff - arr)[..., 0].sum()))
        self.assertGreater(float((eff - arr)[..., 0].sum()), 0.0)

    def test_halation_energy_monotone_with_highlight_area(self):
        base = np.zeros((64, 64, 3))
        small, large = base.copy(), base.copy()
        small[30:34, 30:34, 0] = 1.0
        large[24:40, 24:40, 0] = 1.0
        e_small = float((_halation_scatter_linear(small, 1.0, 6.0) - small).sum())
        e_large = float((_halation_scatter_linear(large, 1.0, 6.0) - large).sum())
        self.assertGreater(e_large, e_small)

    def test_halation_noop_and_black_invariance(self):
        self.assertIs(apply_halation(self.img, 0.0), self.img)
        black = Image.new("RGB", (32, 32), (0, 0, 0))
        out = np.asarray(apply_halation(black, strength=1.0), dtype=np.float64)
        self.assertEqual(float(out.max()), 0.0)

    def test_starburst_spike_symmetry(self):
        angles = _spike_directions(6)
        self.assertEqual(len(angles), 3)
        np.testing.assert_allclose(np.diff(angles), np.pi / 3.0, atol=1e-12)

    def test_starburst_flux_and_subthreshold_invariance(self):
        dark = Image.fromarray(np.full((32, 32, 3), 40, dtype=np.uint8))
        self.assertIs(apply_diffraction_starburst(dark, 1.0), dark)
        self.assertIs(apply_diffraction_starburst(self.img, 0.0), self.img)

        arr = np.zeros((64, 64, 3))
        arr[30:34, 30:34] = 1.0
        out = _starburst_linear(arr, 1.0, points=6, threshold=0.5, radius=20)
        self.assertLess(abs(float(out.sum()) - float(arr.sum())) / float(arr.sum()), 1e-5)
        self.assertGreater(float(out[32, 50, 0]), 0.0)

    def test_starburst_and_petzval_image_contracts(self):
        spot = np.zeros((64, 64, 3), np.uint8)
        spot[30:34, 30:34] = 255
        spot_img = Image.fromarray(spot)
        star = apply_diffraction_starburst(spot_img, 1.0, points=4)
        self.assertEqual((star.size, star.mode), (spot_img.size, "RGB"))
        bokeh = apply_petzval_bokeh(spot_img, 0.6)
        self.assertEqual((bokeh.size, bokeh.mode), (spot_img.size, "RGB"))
        self.assertTrue(np.array_equal(np.asarray(bokeh), np.asarray(apply_petzval_bokeh(spot_img, 0.6))))

    def test_petzval_center_isotropy_and_clamp(self):
        sigma_r, sigma_t, r_norm, _, _ = _petzval_fields(41, 61, (20.0, 30.0), 4.0, 2.5, 0.6)
        self.assertAlmostEqual(float(sigma_r[20, 30]), 4.0, places=6)
        self.assertAlmostEqual(float(sigma_t[20, 30]), 4.0, places=6)
        self.assertGreater(float(sigma_t[0, 0]), float(sigma_r[0, 0]))
        self.assertGreaterEqual(float(sigma_r.min()), 0.35)
        self.assertLessEqual(float(r_norm.max()), 1.0)

    def test_petzval_energy_and_noop(self):
        self.assertIs(apply_petzval_bokeh(self.img, 0.0), self.img)
        linear = _srgb_to_linear(np.asarray(self.img, dtype=np.float64) / 255.0)
        height, width = linear.shape[:2]
        out = _petzval_blur_linear(linear, 3.0, 2.0, 0.5, (height * 0.5, width * 0.5))
        self.assertEqual(out.shape, linear.shape)
        self.assertLess(abs(float(out.sum()) - float(linear.sum())) / float(linear.sum()), 2e-3)

    def test_ccd_flux_conservation_and_noop(self):
        self.assertIs(apply_ccd_smear(self.img, 0.0), self.img)
        charge = np.zeros((48, 48, 3))
        charge[20:24, 20:24] = 1.0
        out = _ccd_bleed_linear(charge, 1.0)
        self.assertLess(abs(float(out.sum()) - float(charge.sum())) / float(charge.sum()), 1e-6)
        self.assertLess(float(out[22, 22, 0]), 1.0)

    def test_ccd_smear_confined_to_excess_columns(self):
        charge = np.zeros((32, 64, 3))
        charge[10:14, 10:14, 0] = 1.0
        strength = 0.8
        captured = np.minimum(charge, 1.0 - 0.35 * strength)
        out = _ccd_bleed_linear(charge, strength)
        np.testing.assert_array_equal(out[:, 40:], captured[:, 40:])
        charge_extra = charge.copy()
        charge_extra[12, 40, 0] = 1.0
        out_extra = _ccd_bleed_linear(charge_extra, strength)
        np.testing.assert_array_equal(out[:, 10:20], out_extra[:, 10:20])
        self.assertGreater(float(out[30, 11, 0] - captured[30, 11, 0]), 0.0)

    def test_ccd_output_contracts_are_deterministic(self):
        first = apply_ccd_smear(self.img, 0.7)
        self.assertEqual(first.size, self.img.size)
        self.assertEqual(first.mode, "RGB")
        self.assertTrue(np.array_equal(np.asarray(first), np.asarray(apply_ccd_smear(self.img, 0.7))))

    def test_sinkhorn_mass_conservation_and_stability(self):
        rng = np.random.default_rng(0)
        source = np.full(7, 1.0 / 7.0)
        target = np.full(5, 1.0 / 5.0)
        coupling = _sinkhorn(rng.random((7, 5)), source, target, epsilon=0.05, iterations=200)
        self.assertTrue(np.isfinite(coupling).all())
        self.assertAlmostEqual(float(coupling.sum()), 1.0, places=6)
        np.testing.assert_allclose(coupling.sum(axis=1), source, atol=1e-6)
        np.testing.assert_allclose(coupling.sum(axis=0), target, atol=1e-6)
        stiff = _sinkhorn(np.full((3, 3), 1e4), np.full(3, 1 / 3), np.full(3, 1 / 3), epsilon=0.01, iterations=10)
        self.assertTrue(np.isfinite(stiff).all())

    def test_optimal_transport_palette_contracts(self):
        self.assertIs(color_transfer_optimal_transport(self.img, strength=0.0), self.img)
        for palette in ("Nordic", "Old Money", "Film Noir", "Golden Hour", "Unknown Preset"):
            graded = color_transfer_optimal_transport(self.img, palette=palette, strength=0.8)
            self.assertEqual(graded.size, self.img.size)
            self.assertEqual(graded.mode, "RGB")
            self.assertTrue(np.isfinite(np.asarray(graded, dtype=np.float64)).all())
        noir = color_transfer_optimal_transport(self.img, palette="Film Noir", strength=1.0)
        self.assertTrue(
            np.array_equal(
                np.asarray(noir),
                np.asarray(color_transfer_optimal_transport(self.img, palette="Film Noir", strength=1.0)),
            )
        )

    def test_optimal_transport_moves_toward_palette(self):
        saturated = Image.fromarray(np.tile(np.array([220, 40, 40], np.uint8), (32, 32, 1)))
        graded = color_transfer_optimal_transport(saturated, palette="Film Noir", strength=1.0)
        before = _rgb_to_oklab(np.asarray(saturated, dtype=np.float64) / 255.0)
        after = _rgb_to_oklab(np.asarray(graded, dtype=np.float64) / 255.0)
        self.assertLess(float(np.linalg.norm(after[..., 1:])), float(np.linalg.norm(before[..., 1:])))

    def test_shutter_drag_velocity_field_and_noop(self):
        velocity_x, velocity_y, radius = _velocity_field(41, 41, (20.0, 20.0), 35.0)
        self.assertEqual(float(velocity_x[20, 20]), 0.0)
        self.assertEqual(float(velocity_y[20, 20]), 0.0)
        self.assertLessEqual(float(radius.max()), 1.0)
        self.assertIs(apply_shutter_drag(self.img, 0.0), self.img)
        arr = np.zeros((48, 48, 3))
        arr[20:28, 20:28] = 0.9
        np.testing.assert_array_equal(_shutter_streak_linear(arr, 0.0, 0.0, 1.0), arr)

    def test_shutter_drag_freezes_subject_and_trails_lights(self):
        edge = np.zeros((64, 64, 3))
        edge[:, 29:34] = 1.0
        edge[:, 44:] = 1.0
        out = _shutter_streak_linear(edge, 80.0, 0.0, 1.0, steps=24)
        np.testing.assert_array_equal(out[28:36, 26:37], edge[28:36, 26:37])
        subject_in = np.abs(np.diff(edge[28:36, 26:37, 0], axis=1)).mean()
        subject_out = np.abs(np.diff(out[28:36, 26:37, 0], axis=1)).mean()
        self.assertGreaterEqual(float(subject_out), 0.95 * float(subject_in))
        self.assertGreater(float(out[30:35, 39:44, 0].max()), 0.0)

    def test_shutter_drag_output_contracts_are_deterministic(self):
        out = apply_shutter_drag(self.img, 0.6)
        self.assertEqual(out.size, self.img.size)
        self.assertEqual(out.mode, "RGB")
        np.testing.assert_array_equal(np.asarray(out), np.asarray(apply_shutter_drag(self.img, 0.6)))

    def test_moffat_diffusion_image_contracts(self):
        arr = np.zeros((64, 64, 3), np.uint8)
        arr[28:36, 28:36] = 255
        img = Image.fromarray(arr)
        out = apply_moffat_diffusion(img, strength=1.0, radius=2.0)
        self.assertEqual(out.size, img.size)
        self.assertEqual(out.mode, "RGB")
        self.assertTrue(
            np.array_equal(np.asarray(out), np.asarray(apply_moffat_diffusion(img, strength=1.0, radius=2.0)))
        )
