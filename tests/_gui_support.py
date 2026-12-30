from ._image_support import Image, ImageTestCase, np, os, tempfile, unittest

HAS_TCL = True
try:
    from main import ColorTransferApp

    app = ColorTransferApp()
    app._invalidate_preview_jobs()
    app.update_idletasks()
    app.update()
    app.destroy()
except Exception:
    HAS_TCL = False


def destroy_app(app):
    try:
        if hasattr(app, "_invalidate_preview_jobs"):
            app._invalidate_preview_jobs()
    except Exception:
        pass
    try:
        app.update_idletasks()
        app.update()
    except Exception:
        pass
    try:
        app.destroy()
    except Exception:
        pass


class GuiTestCase(ImageTestCase):
    pass


class GuiRenderTestCase(GuiTestCase):
    def _make_stability_pair(self, size=(36, 28)):
        w, h = size
        x = np.linspace(0.0, 1.0, w)
        y = np.linspace(0.0, 1.0, h)
        xx, yy = np.meshgrid(x, y)

        target = np.stack(
            [
                35.0 + 190.0 * xx,
                45.0 + 120.0 * yy,
                215.0 - 135.0 * xx * yy,
            ],
            axis=-1,
        )
        source = np.stack(
            [
                220.0 - 150.0 * yy,
                70.0 + 165.0 * xx,
                45.0 + 180.0 * (1.0 - xx),
            ],
            axis=-1,
        )

        target[h // 4 : h // 2, w // 5 : w // 2] = (245.0, 235.0, 210.0)
        target[h // 2 :, w // 2 :] = (40.0, 70.0, 155.0)
        source[: h // 3, w // 3 :] = (255.0, 115.0, 45.0)
        source[h // 2 :, : w // 2] = (30.0, 210.0, 190.0)

        return (
            Image.fromarray(np.clip(target, 0, 255).astype(np.uint8)),
            Image.fromarray(np.clip(source, 0, 255).astype(np.uint8)),
        )

    def _half_mask(self, size):
        w, h = size
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[:, : max(1, w // 2)] = 255
        return Image.fromarray(mask)

    def _assert_render_contract(self, result, expected_size):
        self.assertIsInstance(result, Image.Image)
        self.assertEqual(result.mode, "RGB")
        self.assertEqual(result.size, expected_size)
        arr = np.asarray(result, dtype=np.float64)
        self.assertTrue(np.isfinite(arr).all())
        self.assertGreater(float(arr.std()), 0.0)


__all__ = ["HAS_TCL", "GuiRenderTestCase", "GuiTestCase", "Image", "destroy_app", "np", "os", "tempfile", "unittest"]
