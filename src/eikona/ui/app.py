import logging
import os
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

import numpy as np
from PIL import Image, ImageTk

# Import core image processing functions
from eikona.image_processing import (
    adjust_contrast,
    adjust_exposure,
    adjust_hsl,
    adjust_levels,
    adjust_saturation,
    adjust_sharpness,
    adjust_white_balance,
    apply_90s_analog_print,
    apply_acid_graphics,
    apply_bayer_dither,
    apply_bleach_bypass,
    apply_blue_hour_towers,
    apply_ccd_smear,
    apply_clarity,
    apply_cobalt_cream_print,
    apply_crt_shadow_mask,
    apply_date_stamp,
    apply_deep_fried,
    apply_dehaze,
    apply_denoise,
    apply_diffraction_starburst,
    apply_dispersive_aberration,
    apply_duotone,
    apply_dust_scratches,
    apply_film_grain,
    apply_filmic_haze,
    apply_floyd_steinberg_dither,
    apply_fujifilm_sim,
    apply_glitch_art,
    apply_halation,
    apply_halftone,
    apply_highlight_color_volume,
    apply_kodak_gold_200,
    apply_kodak_portra_400,
    apply_light_leaks,
    apply_lut,
    apply_moffat_diffusion,
    apply_newspaper_print,
    apply_noir_push,
    apply_orton_effect,
    apply_petzval_bokeh,
    apply_pixel_sorting,
    apply_posterize,
    apply_red_city_ny,
    apply_red_neon_night,
    apply_risograph,
    apply_scanlines,
    apply_shutter_drag,
    apply_solarize,
    apply_split_toning,
    apply_teal_orange,
    apply_threshold,
    apply_velvet_matte,
    apply_vibrance,
    apply_vignette,
    apply_vintage_matte,
    apply_xerox,
    apply_y2k_aesthetic,
    color_transfer,
    color_transfer_covariance,
    color_transfer_histogram,
    color_transfer_kmeans,
    color_transfer_optimal_transport,
    generate_bw_lut,
    generate_cool_lut,
    generate_warm_lut,
    rgb_to_lab,
    soft_clip,
)
from eikona.log_setup import setup_logging
from eikona.ui.canvas import MaskPainterMixin, ViewportMixin

# Import custom UI components
from eikona.ui.components import ScrollableFrame
from eikona.ui.panels import DevelopPanelMixin, EffectsPanelMixin, SourceTargetPanelMixin, TransferPanelMixin
from eikona.ui.pipeline import save_rendered_image
from eikona.ui.state import collect_render_params
from eikona.ui.theme.branding import LOGO_ICO, LOGO_PNG
from eikona.ui.theme.styles import apply_m3_styles
from eikona.ui.theme.tokens import (
    COLOR_ON_SURFACE,
    COLOR_OUTLINE,
    COLOR_SURFACE,
    COLOR_SURFACE_CONTAINER_HIGH,
)
from eikona.ui.theme.typography import font_tokens

logger = logging.getLogger(__name__)

# ── GUI Constants ──
PAD = 8


class _ColorTransferAppCore(tk.Tk):
    def __init__(self):
        super().__init__()
        setup_logging()
        logger.info("Eikona starting (pid=%s)", os.getpid())
        self._apply_windows_dpi_scaling()
        family_count = len(set(tkfont.families(self)))
        if family_count <= 2:
            logger.warning(
                "Tk reports only %s font families; install system Tk fonts for antialiased text", family_count
            )
        self.title("Eikona - Physics-Based Aesthetics Engine")
        self.minsize(1220, 720)
        width, height = 1440, 900
        x = max(0, (self.winfo_screenwidth() - width) // 2)
        y = max(0, (self.winfo_screenheight() - height) // 3)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.configure(bg=COLOR_SURFACE)
        self._apply_window_branding()

        self.source_img: Image.Image | None = None
        self.target_img: Image.Image | None = None
        self.result_img: Image.Image | None = None
        self.mask_img: Image.Image | None = None

        self.target_scale = 1.0
        self.target_x = 0
        self.target_y = 0
        self.target_sw = 0
        self.target_sh = 0

        self.is_processing = False
        self.pending_preview = False
        self._is_closing = False
        self._resize_after = None
        self._preview_after = None
        self._fuzziness_after = None
        self._mask_job_id = 0

        self.current_job_id = 0
        self.source_img_full: Image.Image | None = None
        self.target_img_full: Image.Image | None = None
        self.mask_undo_stack = []
        self.mask_redo_stack = []

        self.prev_mask_x = None
        self.prev_mask_y = None

        self.canvas_states = {
            0: {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0},
            1: {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0},
            2: {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0},
        }

        # Color Transfer Variables
        self.method_var = tk.StringVar(value="Global (Reinhard)")
        self.k_clusters_var = tk.IntVar(value=5)
        self.strength_var = tk.DoubleVar(value=1.0)

        # Basic Adjustment Variables
        self.exposure_var = tk.DoubleVar(value=0.0)
        self.shadows_var = tk.DoubleVar(value=0.0)
        self.midtones_var = tk.DoubleVar(value=1.0)
        self.saturation_var = tk.DoubleVar(value=1.0)

        # Masking Variables
        self.mask_enabled_var = tk.BooleanVar(value=False)
        self.brush_size_var = tk.IntVar(value=30)
        self.erase_mode_var = tk.BooleanVar(value=False)
        self.mask_feather_var = tk.DoubleVar(value=0.0)
        self.mask_opacity_var = tk.DoubleVar(value=0.4)
        self.mask_apply_mode_var = tk.StringVar(value="Apply to Selected")

        self.contrast_var = tk.DoubleVar(value=1.0)

        # White balance & Quality variables
        self.temp_var = tk.DoubleVar(value=0.0)
        self.tint_var = tk.DoubleVar(value=0.0)
        self.neutral_protect_var = tk.DoubleVar(value=0.0)

        # Cinematic & Aesthetic Filter variables
        self.preset_var = tk.StringVar(value="None")
        self.preset_strength_var = tk.DoubleVar(value=1.0)
        self.grain_var = tk.DoubleVar(value=0.0)
        self.halation_var = tk.DoubleVar(value=0.0)
        self.aesthetic_var = tk.StringVar(value="None")
        self.aesthetic_param_var = tk.DoubleVar(value=0.5)
        self.aesthetic_palette_var = tk.StringVar(value="RGB Split")
        self._last_aesthetic = "None"

        # 3D LUT variables
        self.lut_var = tk.StringVar(value="None")
        self.lut_strength_var = tk.DoubleVar(value=1.0)
        self.loaded_luts = {
            "Warm Amber (Built-in)": generate_warm_lut(),
            "Cool Teal (Built-in)": generate_cool_lut(),
            "Contrast B&W (Built-in)": generate_bw_lut(),
        }

        # Lightroom-style variables
        self.vignette_var = tk.DoubleVar(value=0.0)
        self.sharpness_var = tk.DoubleVar(value=1.0)
        self.split_highlight_var = tk.StringVar(value="None")
        self.split_shadow_var = tk.StringVar(value="None")
        self.split_strength_var = tk.DoubleVar(value=0.5)

        # HSL and Denoise variables
        self.denoise_var = tk.DoubleVar(value=0.0)
        self.dehaze_var = tk.DoubleVar(value=0.0)
        self.hsl_color_var = tk.StringVar(value="Red")
        self.hsl_hue_var = tk.DoubleVar(value=0.0)
        self.hsl_sat_var = tk.DoubleVar(value=0.0)
        self.hsl_lum_var = tk.DoubleVar(value=0.0)

        # Color Range & Selection variables
        self.color_range_fuzziness_var = tk.DoubleVar(value=50.0)
        self.color_picking_active = False
        self.picked_color = None
        self.view_mode_var = tk.StringVar(value="Single")

        style = ttk.Style()
        style.theme_use("clam")
        apply_m3_styles(style, self)
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _load_brand_photo(self, size: int):
        """Return a Tk photo of the bundled logo, or None when the asset is unavailable."""
        if not LOGO_PNG.is_file():
            return None
        try:
            with Image.open(LOGO_PNG) as source:
                logo = source.convert("RGBA")
            logo.thumbnail((size, size), Image.Resampling.LANCZOS)
            return ImageTk.PhotoImage(logo, master=self)
        except OSError, tk.TclError:
            logger.warning("Eikona logo could not be loaded from %s", LOGO_PNG, exc_info=True)
            return None

    def _apply_window_branding(self):
        """Set the native window/taskbar icon, preferring the multi-size ICO on Windows."""
        if sys.platform == "win32" and LOGO_ICO.is_file():
            try:
                self.iconbitmap(default=str(LOGO_ICO))
                return
            except tk.TclError:
                logger.warning("ICO window icon failed; falling back to PNG", exc_info=True)
        photo = self._load_brand_photo(64)
        if photo is not None:
            self._window_icon_photo = photo
            self.iconphoto(True, photo)

    def _apply_windows_dpi_scaling(self):
        """Match Tk point sizes to the EIKONA_DPI display scale when provided."""
        dpi_text = os.environ.get("EIKONA_DPI", "")
        if not dpi_text.isdigit():
            return
        dpi = int(dpi_text)
        if dpi <= 96:
            return
        self.tk.call("tk", "scaling", dpi / 72.0)
        logger.info("UI scaling set to %.0f%% (Windows DPI %s)", dpi / 96.0 * 100.0, dpi)

    def _invalidate_preview_jobs(self):
        self.current_job_id += 1
        self._mask_job_id += 1
        self.pending_preview = False
        if self._preview_after:
            try:
                self.after_cancel(self._preview_after)
            except tk.TclError:
                logger.debug("Preview timer already gone while cancelling")
            self._preview_after = None
        if self._fuzziness_after:
            try:
                self.after_cancel(self._fuzziness_after)
            except tk.TclError:
                logger.debug("Fuzziness timer already gone while cancelling")
            self._fuzziness_after = None
        if self._resize_after:
            try:
                self.after_cancel(self._resize_after)
            except tk.TclError:
                logger.debug("Resize timer already gone while cancelling")
            self._resize_after = None

    def _collect_render_params(self, is_full_res: bool, export_path: str | None = None, job_id: int = 0):
        return collect_render_params(self, is_full_res, export_path, job_id)

    def _save_result(self):
        if self.target_img_full is None:
            messagebox.showwarning("No Image", "Load a target image first.")
            return
        if self.result_img is None:
            messagebox.showwarning("No Result", "Apply a color transfer first.")
            return
        if self.is_processing:
            messagebox.showwarning("Processing", "Please wait for the current process to finish.")
            return

        import random

        rand_num = random.randint(1000, 9999)
        initial_name = f"result_{rand_num}.jpg"

        target_dir = r"D:\Pictures\Portfolio"
        initial_dir = target_dir if os.path.exists(target_dir) else None

        path = filedialog.asksaveasfilename(
            title="Save High-Resolution Result Image",
            initialdir=initial_dir,
            initialfile=initial_name,
            defaultextension=".jpg",
            filetypes=[
                ("JPEG", "*.jpg;*.jpeg"),
                ("PNG", "*.png"),
                ("TIFF", "*.tif"),
                ("WebP", "*.webp"),
                ("BMP", "*.bmp"),
            ],
        )
        if not path:
            return

        logger.info("High-res export requested: %s", path)
        params = self._collect_render_params(is_full_res=True, export_path=path)
        if params is None:
            messagebox.showwarning("No Image", "Load a target image first.")
            return

        self.is_processing = True
        self._update_action_buttons()
        self._set_status("Rendering high-res export...")
        self.progress.pack(side=tk.RIGHT, padx=8)
        self.progress.start(10)
        self.update_idletasks()

        threading.Thread(target=self._do_transfer, args=(params,), daemon=True).start()

    def _show_toast(self, message: str, duration_ms: int = 1000):
        toast = tk.Toplevel(self)
        toast.overrideredirect(True)
        toast.configure(bg=COLOR_SURFACE_CONTAINER_HIGH, highlightthickness=1, highlightbackground=COLOR_OUTLINE)

        lbl = ttk.Label(
            toast,
            text=message,
            foreground=COLOR_ON_SURFACE,
            background=COLOR_SURFACE_CONTAINER_HIGH,
            font=(font_tokens(self)["body"][0], 11, "bold"),
            padding=12,
        )
        lbl.pack()

        self.update_idletasks()
        wx = self.winfo_x()
        wy = self.winfo_y()
        ww = self.winfo_width()
        wh = self.winfo_height()

        toast.update_idletasks()
        tw = toast.winfo_width()
        th = toast.winfo_height()

        tx = wx + (ww - tw) // 2
        ty = wy + (wh - th) // 2
        toast.geometry(f"+{tx}+{ty}")

        toast.attributes("-topmost", True)
        self.after(duration_ms, toast.destroy)

    def _on_export_done_safe(self, export_path):
        logger.info("High-res export saved: %s", export_path)
        self._cleanup_progress()
        self._set_status(f"Saved to {os.path.basename(export_path)}")
        self._show_toast("✓ Export Edildi!", 1000)
        self._check_pending()

    def _on_export_error(self, err_msg):
        logger.error("High-res export failed: %s", err_msg)
        self._cleanup_progress()
        self._set_status("High-res export failed")
        messagebox.showerror("Export Error", f"An error occurred during high-resolution rendering:\n{err_msg}")
        self._check_pending()

    # ── Core processing ──

    def _manual_apply(self):
        if self.target_img is None:
            messagebox.showwarning("Missing Image", "Load a target image first.")
            return
        self._apply_transfer()

    def _queue_preview(self):
        if not self.live_var.get() or self.target_img is None:
            return

        if self._preview_after:
            self.after_cancel(self._preview_after)
        self._preview_after = self.after(200, self._apply_transfer)

    def _apply_transfer(self):
        self._preview_after = None
        if self.target_img is None:
            return

        if self.is_processing:
            self.pending_preview = True
            return

        self.is_processing = True
        self._update_action_buttons()
        self._set_status("Processing...")
        self.progress.pack(side=tk.RIGHT, padx=8)
        self.progress.start(10)
        self.update_idletasks()

        # Increment job ID and capture snapshot copies of the active preview images
        self.current_job_id += 1
        job_id = self.current_job_id
        params = self._collect_render_params(is_full_res=False, job_id=job_id)
        if params is None:
            self._cleanup_progress()
            return

        logger.debug("Preview scheduled (job=%s)", job_id)
        threading.Thread(target=self._do_transfer, args=(params,), daemon=True).start()

    def _pipeline_is_modified(self, params: dict) -> bool:
        has_source_transfer = params.get("source") is not None and params.get("strength", 1.0) > 0.0
        has_split = (
            params.get("split_highlight", "None") != "None" or params.get("split_shadow", "None") != "None"
        ) and params.get("split_strength", 0.5) > 0.0
        has_lut = (
            params.get("lut_name", "None") != "None"
            and params.get("lut_strength", 1.0) > 0.0
            and params.get("lut_data_tuple") is not None
        )
        has_aesthetic = params.get("aesthetic", "None") != "None" and params.get("aesthetic_param", 0.0) > 0.0
        return (
            has_source_transfer
            or params.get("temp", 0.0) != 0.0
            or params.get("tint", 0.0) != 0.0
            or params.get("hsl_hue", 0.0) != 0.0
            or params.get("hsl_sat", 0.0) != 0.0
            or params.get("hsl_lum", 0.0) != 0.0
            or has_split
            or (params.get("preset", "None") != "None" and params.get("preset_strength", 1.0) > 0.0)
            or has_lut
            or params.get("shadows", 0.0) > 0.0
            or params.get("midtones", 1.0) != 1.0
            or params.get("exposure", 0.0) != 0.0
            or params.get("saturation", 1.0) != 1.0
            or params.get("contrast", 1.0) != 1.0
            or params.get("denoise", 0.0) > 0.0
            or params.get("dehaze", 0.0) > 0.0
            or params.get("sharpness", 1.0) != 1.0
            or params.get("vignette", 0.0) != 0.0
            or params.get("halation", 0.0) > 0.0
            or params.get("grain", 0.0) > 0.0
            or has_aesthetic
        )

    def _effective_mask(self, params: dict, target: Image.Image):
        raw_mask = params.get("mask")
        if raw_mask is None:
            return None

        from PIL import ImageFilter, ImageOps

        feather_radius = params.get("mask_feather", 0.0)
        if feather_radius > 0.0:
            if params.get("is_full_res", False) and raw_mask.size != target.size:
                # Optimize: blur at lower resolution first before resizing to avoid large radius penalty on high-res
                raw_mask = raw_mask.filter(ImageFilter.GaussianBlur(radius=feather_radius))
                raw_mask = raw_mask.resize(target.size, Image.Resampling.BILINEAR)
            else:
                if raw_mask.size != target.size:
                    raw_mask = raw_mask.resize(target.size, Image.Resampling.BILINEAR)
                else:
                    raw_mask = raw_mask.copy()
                raw_mask = raw_mask.filter(
                    ImageFilter.GaussianBlur(radius=feather_radius * params.get("scale_factor", 1.0))
                )
        else:
            if raw_mask.size != target.size:
                raw_mask = raw_mask.resize(target.size, Image.Resampling.BILINEAR)
            else:
                raw_mask = raw_mask.copy()

        if params.get("mask_apply_mode", "Apply to Selected") == "Apply to Outside Selected":
            return ImageOps.invert(raw_mask)
        return raw_mask

    def _render_pipeline(self, params: dict) -> Image.Image:
        target = params.get("target")
        if target is None:
            raise ValueError("Target image is missing.")
        if not self._pipeline_is_modified(params):
            return target.copy()

        source = params.get("source")
        method = params.get("method", "Global (Reinhard)")
        is_full_res = params.get("is_full_res", False)
        scale_factor = params.get("scale_factor", 1.0)
        actual_mask = self._effective_mask(params, target)

        if source is None:
            base = target.copy()
        elif method == "3D Covariance (OT)":
            base = color_transfer_covariance(source, target, strength=params["strength"], mask=actual_mask)
        elif method == "Histogram Match":
            base = color_transfer_histogram(source, target, strength=params["strength"], mask=actual_mask)
        elif method == "Local (K-Means ML)":
            max_smpl = 4000 if is_full_res else 2000
            base = color_transfer_kmeans(
                source,
                target,
                K=params["k_clusters"],
                strength=params["strength"],
                mask=actual_mask,
                max_samples=max_smpl,
            )
        else:
            base = color_transfer(source, target, strength=params["strength"], mask=actual_mask)

        neutral_protect = params.get("neutral_protect", 0.0)
        if neutral_protect > 0.0 and source is not None and params.get("strength", 1.0) > 0.0:
            tgt_arr = np.asarray(target, dtype=np.float64) / 255.0
            tgt_lab = rgb_to_lab(tgt_arr)
            chroma = np.sqrt(tgt_lab[..., 1] ** 2 + tgt_lab[..., 2] ** 2)
            chroma_factor = np.clip(chroma / 15.0, 0.0, 1.0)
            L = tgt_lab[..., 0]
            l_factor = np.minimum(L / 15.0, (100.0 - L) / 15.0)
            l_factor = np.clip(l_factor, 0.0, 1.0)
            protection_mask = chroma_factor * l_factor
            weight = ((1.0 - neutral_protect) + neutral_protect * protection_mask)[..., np.newaxis]
            base_arr = np.asarray(base, dtype=np.float64)
            target_rgb_arr = np.asarray(target, dtype=np.float64)
            blended_arr = target_rgb_arr * (1.0 - weight) + base_arr * weight
            base = Image.fromarray(np.clip(blended_arr, 0, 255).astype(np.uint8))

        temp = params.get("temp", 0.0)
        tint = params.get("tint", 0.0)
        if temp != 0.0 or tint != 0.0:
            base = adjust_white_balance(base, temp=temp, tint=tint)

        # Lightroom-style order: scene-referred tone first, look/LUT afterwards,
        # detail pipeline last, output transform at the very end.
        if params.get("exposure", 0.0) != 0.0:
            base = adjust_exposure(base, ev=params["exposure"])
        if params.get("shadows", 0.0) > 0.0 or params.get("midtones", 1.0) != 1.0:
            base = adjust_levels(base, shadows=params["shadows"], midtones=params["midtones"], highlights=255)
        if params.get("contrast", 1.0) != 1.0:
            base = adjust_contrast(base, factor=params["contrast"])
        if params.get("dehaze", 0.0) > 0.0:
            base = apply_dehaze(base, strength=params["dehaze"])
        if params.get("saturation", 1.0) != 1.0:
            base = adjust_saturation(base, factor=params["saturation"])

        hsl_hue = params.get("hsl_hue", 0.0)
        hsl_sat = params.get("hsl_sat", 0.0)
        hsl_lum = params.get("hsl_lum", 0.0)
        if hsl_hue != 0.0 or hsl_sat != 0.0 or hsl_lum != 0.0:
            base = adjust_hsl(base, params.get("hsl_color", "Red"), hsl_hue, hsl_sat, hsl_lum)

        split_highlight = params.get("split_highlight", "None")
        split_shadow = params.get("split_shadow", "None")
        split_strength = params.get("split_strength", 0.5)
        if split_strength > 0.0 and (split_highlight != "None" or split_shadow != "None"):
            base = apply_split_toning(base, split_highlight, split_shadow, split_strength)

        preset = params.get("preset", "None")
        preset_strength = params.get("preset_strength", 1.0)
        if preset == "Teal & Orange":
            base = apply_teal_orange(base, strength=preset_strength)
        elif preset == "Vintage Matte":
            base = apply_vintage_matte(base, strength=preset_strength)
        elif preset == "Bleach Bypass":
            base = apply_bleach_bypass(base, strength=preset_strength)

        lut_data_tuple = params.get("lut_data_tuple")
        if params.get("lut_name", "None") != "None" and lut_data_tuple:
            lut_size, lut_data, d_min, d_max = lut_data_tuple
            base = apply_lut(base, lut_size, lut_data, d_min, d_max, strength=params.get("lut_strength", 1.0))

        if params.get("denoise", 0.0) > 0.0:
            base = apply_denoise(base, strength=params["denoise"])
        if params.get("sharpness", 1.0) != 1.0:
            base = adjust_sharpness(base, factor=params["sharpness"])
        if params.get("vignette", 0.0) != 0.0:
            base = apply_vignette(base, amount=params["vignette"])

        halation_val = params.get("halation", 0.0)
        if halation_val > 0.0:
            base = apply_halation(base, strength=halation_val, blur_radius=(4.0 + 20.0 * halation_val) * scale_factor)
        if params.get("grain", 0.0) > 0.0:
            base = apply_film_grain(base, intensity=params["grain"])

        aesthetic = params.get("aesthetic", "None")
        a_param = params.get("aesthetic_param", 0.5)
        a_palette = params.get("aesthetic_palette", "RGB Split")
        if a_param > 0.0:
            if aesthetic == "Bayer Dithering":
                base = apply_bayer_dither(base, amount=a_param)
            elif aesthetic == "Floyd-Steinberg Dither":
                base = apply_floyd_steinberg_dither(base, amount=a_param, max_dim=1200 if is_full_res else 600)
            elif aesthetic == "Halftone Dots":
                base = apply_halftone(base, cell_size=a_param, amount=a_param)
            elif aesthetic == "Scanlines":
                base = apply_scanlines(base, intensity=a_param)
            elif aesthetic == "Pixel Sorting":
                base = apply_pixel_sorting(base, strength=a_param)
            elif aesthetic == "Threshold":
                base = apply_threshold(base, threshold_val=0.5, amount=a_param)
            elif aesthetic == "Risograph Baskı (Riso)":
                riso_palettes = {
                    "Riso Pink/Teal": ((255, 102, 178), (0, 128, 128)),
                    "Riso Blue/Red": ((45, 145, 255), (235, 45, 55)),
                    "Riso Purple/Green": ((140, 75, 210), (30, 185, 95)),
                    "Cyber Cyan/Magenta": ((0, 235, 255), (255, 0, 210)),
                    "Toxic Green": ((120, 255, 0), (0, 80, 35)),
                    "Solar Rave": ((255, 210, 0), (255, 65, 0)),
                    "Mono Chrome": ((35, 35, 35), (210, 210, 210)),
                }
                riso_color1, riso_color2 = riso_palettes.get(a_palette, ((255, 102, 178), (0, 128, 128)))
                riso_shift = round(a_param * 6.0 * scale_factor)
                base = apply_risograph(
                    base,
                    color1=riso_color1,
                    color2=riso_color2,
                    shift_x=riso_shift,
                    shift_y=riso_shift,
                    grain_amount=a_param,
                    amount=a_param,
                )
            elif aesthetic == "Xerox Fotokopi":
                base = apply_xerox(
                    base, contrast=1.0 + a_param * 7.0, streak_amount=a_param, toner_noise=a_param, amount=a_param
                )
            elif aesthetic == "Deep Fried Meme":
                base = apply_deep_fried(
                    base,
                    saturation=a_param * 3.0,
                    sharpening=a_param * 5.0,
                    jpeg_quality=int(30 - a_param * 28),
                    amount=a_param,
                )
            elif aesthetic == "CRT Tüplü Ekran":
                base = apply_crt_shadow_mask(
                    base, chromatic_aberration=a_param * 0.8, bulge=a_param * 0.3, mask_intensity=a_param
                )
            elif aesthetic == "Y2K Estetiği":
                base = apply_y2k_aesthetic(base, strength=a_param)
            elif aesthetic == "Glitch Art (Data Bending)":
                base = apply_glitch_art(base, strength=a_param, palette=a_palette)
            elif aesthetic == "Acid Graphics (Neon Map)":
                base = apply_acid_graphics(base, strength=a_param, palette=a_palette)
            elif aesthetic == "Filmic Haze (Golden Smog)":
                base = apply_filmic_haze(base, strength=a_param)
            elif aesthetic == "Noir Push (Gritty B&W)":
                base = apply_noir_push(base, strength=a_param)
            elif aesthetic == "Cobalt Cream Print":
                base = apply_cobalt_cream_print(base, strength=a_param)
            elif aesthetic == "Orton Effect (Dreamy)":
                base = apply_orton_effect(base, strength=a_param)
            elif aesthetic == "Analog Light Leaks":
                base = apply_light_leaks(base, strength=a_param)
            elif aesthetic == "Dust & Scratches":
                base = apply_dust_scratches(base, strength=a_param)
            elif aesthetic == "Retro Date Stamp":
                base = apply_date_stamp(base, amount=a_param)
            elif aesthetic == "Newspaper Print (Gazette)":
                base = apply_newspaper_print(base, strength=a_param)
            elif aesthetic == "Red City NY (Selective Red)":
                base = apply_red_city_ny(base, strength=a_param)
            elif aesthetic == "Red Neon Night (Infrared)":
                base = apply_red_neon_night(base, strength=a_param)
            elif aesthetic == "Blue Hour Towers (NYC)":
                base = apply_blue_hour_towers(base, strength=a_param)
            elif aesthetic == "Fujifilm Film Sim (Chrome)":
                base = apply_fujifilm_sim(base, strength=a_param)
            elif aesthetic == "90s Analog Print (Kodak)":
                base = apply_90s_analog_print(base, strength=a_param)
            elif aesthetic == "Clarity":
                base = apply_clarity(base, strength=a_param)
            elif aesthetic == "Vibrance":
                base = apply_vibrance(base, strength=a_param)
            elif aesthetic == "Solarize":
                base = apply_solarize(base, threshold=0.5, amount=a_param)
            elif aesthetic == "Posterize":
                base = apply_posterize(base, levels=5, amount=a_param)
            elif aesthetic == "Duotone":
                base = apply_duotone(base, balance=0.5, amount=a_param)
            elif aesthetic == "Kodak Portra 400":
                base = apply_kodak_portra_400(base, strength=a_param)
            elif aesthetic == "Kodak Gold 200":
                base = apply_kodak_gold_200(base, strength=a_param)
            elif aesthetic == "Velvet Matte (Sensitometry)":
                base = apply_velvet_matte(base, strength=a_param)
            elif aesthetic == "FD Dispersion (Vintage)":
                base = apply_dispersive_aberration(base, dispersion=a_param)
            elif aesthetic == "Highlight Roll-Off":
                base = apply_highlight_color_volume(base, roll_off=a_param)
            elif aesthetic == "Black Pro-Mist (Moffat)":
                base = apply_moffat_diffusion(
                    base,
                    strength=a_param,
                    radius=max(1.0, (2.0 + 14.0 * a_param) * scale_factor),
                )
            elif aesthetic == "Fraunhofer Starburst":
                base = apply_diffraction_starburst(base, strength=a_param, points=6)
            elif aesthetic == "Petzval Swirl (1840)":
                base = apply_petzval_bokeh(base, strength=a_param, defocus=(1.0 + 15.0 * a_param) * scale_factor)
            elif aesthetic == "CCD Smear (Y2K)":
                base = apply_ccd_smear(base, strength=a_param)
            elif aesthetic == "Entropic OT Grade":
                base = color_transfer_optimal_transport(base, palette=a_palette, strength=a_param)
            elif aesthetic == "Shutter Drag":
                base = apply_shutter_drag(base, strength=a_param)

        base = soft_clip(base, knee=15.0)
        if actual_mask is not None:
            base = Image.composite(base, target, actual_mask)
        return base

    def _save_rendered_image(self, result_image: Image.Image, export_path: str) -> str:
        return save_rendered_image(result_image, export_path)

    def _do_transfer(self, params: dict):
        job_id = params.get("job_id", 0)
        is_full_res = params.get("is_full_res", False)
        started = time.perf_counter()
        logger.debug("Render started (full_res=%s, job=%s)", is_full_res, job_id)
        try:
            if params.get("target") is None:
                return
            if not is_full_res and job_id != self.current_job_id:
                return

            result_image = self._render_pipeline(params)

            if not is_full_res and job_id != self.current_job_id:
                return

            if is_full_res:
                export_path = self._save_rendered_image(result_image, params.get("export_path"))
                self.after(0, self._on_export_done_safe, export_path)
            else:
                self.after(0, self._on_transfer_done_safe, result_image, job_id)
            logger.debug(
                "Render finished in %.1f ms (full_res=%s, job=%s)",
                (time.perf_counter() - started) * 1000.0,
                is_full_res,
                job_id,
            )
        except Exception as e:
            logger.exception("Background transfer failed (full_res=%s, job=%s)", is_full_res, job_id)
            if is_full_res:
                self.after(0, self._on_export_error, str(e))
            else:
                self.after(0, self._on_transfer_error, str(e), job_id)
        return

    def _on_transfer_done_safe(self, result_image, job_id):
        if job_id != self.current_job_id:
            return
        logger.debug("Preview result applied (job=%s)", job_id)
        self.result_img = result_image
        self._result_thumb_cache = None
        self._cleanup_progress()
        self._update_image_meta()
        self._set_view_mode(self.view_mode_var.get())
        self._set_status("Color transfer applied")
        self._check_pending()

    def _on_transfer_error(self, error_msg: str, job_id):
        if job_id != self.current_job_id:
            return
        logger.warning("Preview render failed (job=%s): %s", job_id, error_msg)
        self._cleanup_progress()
        self._set_status(f"Error: {error_msg}")
        self._set_view_mode(self.view_mode_var.get())
        self._check_pending()

    def _cleanup_progress(self):
        self.progress.stop()
        self.progress.pack_forget()
        self.is_processing = False
        self._update_action_buttons()

    def _check_pending(self):
        if self.pending_preview:
            self.pending_preview = False
            self._queue_preview()

    # ── Misc ──

    def _reset(self):
        logger.info("Settings reset to defaults")
        self._invalidate_preview_jobs()
        self.method_var.set("Global (Reinhard)")
        self.k_clusters_var.set(5)
        self.strength_var.set(1.0)
        self.shadows_var.set(0)
        self.midtones_var.set(1.0)
        self.exposure_var.set(0)
        self.saturation_var.set(1.0)
        self.contrast_var.set(1.0)
        self.temp_var.set(0.0)
        self.tint_var.set(0.0)
        self.neutral_protect_var.set(0.0)
        self.preset_var.set("None")
        self.preset_strength_var.set(1.0)
        self.grain_var.set(0.0)
        self.halation_var.set(0.0)
        self.aesthetic_var.set("None")
        self.aesthetic_param_var.set(0.5)
        self.aesthetic_palette_var.set("RGB Split")

        self.lut_var.set("None")
        self.lut_strength_var.set(1.0)
        self.vignette_var.set(0.0)
        self.sharpness_var.set(1.0)
        self.split_highlight_var.set("None")
        self.split_shadow_var.set("None")
        self.split_strength_var.set(0.5)

        self.denoise_var.set(0.0)
        self.dehaze_var.set(0.0)
        self.hsl_color_var.set("Red")
        self.hsl_hue_var.set(0.0)
        self.hsl_sat_var.set(0.0)
        self.hsl_lum_var.set(0.0)

        self.color_range_fuzziness_var.set(50.0)
        self.color_picking_active = False
        self.picked_color = None
        self.mask_enabled_var.set(False)
        self.brush_size_var.set(30)
        self.erase_mode_var.set(False)
        self.mask_feather_var.set(0.0)
        self.mask_opacity_var.set(0.4)
        self.mask_apply_mode_var.set("Apply to Selected")
        # Clear pixels too; disabling alone would resurrect the old selection on re-enable.
        self.mask_img = Image.new("L", self.target_img.size, 0) if self.target_img is not None else None
        self.mask_undo_stack.clear()
        self.mask_redo_stack.clear()
        self._last_aesthetic = "None"
        self._update_aesthetic_ui_state()
        self._update_dependent_control_states()
        self._update_masking_ui_state()

        self._source_thumb_cache = None
        self._target_thumb_cache = None
        self._result_thumb_cache = None
        self._update_image_meta()
        self._update_action_buttons()
        self._set_view_mode(self.view_mode_var.get())
        self._on_method_change()
        self._set_status("Reset")

    def _set_status(self, text: str):
        self.status_label.configure(text=text)

    def _on_close(self):
        if self.is_processing and not messagebox.askyesno(
            "Operation in progress",
            "An image operation is still running. Quit and discard its output?",
            parent=self,
            icon="warning",
            default=messagebox.NO,
        ):
            return
        self.destroy()

    def destroy(self):
        self._is_closing = True
        logger.info("Eikona shutting down")
        try:
            self.unbind("<Configure>")
        except tk.TclError:
            logger.debug("Window already unbound")
        self._invalidate_preview_jobs()
        try:
            super().destroy()
        except tk.TclError:
            logger.debug("Window already destroyed")


class ColorTransferApp(
    ViewportMixin,
    MaskPainterMixin,
    SourceTargetPanelMixin,
    TransferPanelMixin,
    DevelopPanelMixin,
    EffectsPanelMixin,
    _ColorTransferAppCore,
):
    def _build_ui(self):
        toolbar = ttk.Frame(self, style="Toolbar.TFrame", padding=(16, 12, 16, 10))
        toolbar.pack(fill=tk.X)
        brand = ttk.Frame(toolbar, style="Toolbar.TFrame")
        brand.pack(side=tk.LEFT, padx=(0, 18))
        toolbar_logo = self._load_brand_photo(30)
        if toolbar_logo is not None:
            self._toolbar_logo_photo = toolbar_logo
            ttk.Label(brand, image=toolbar_logo, style="Brand.TLabel").pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(brand, text="EIKONA", style="Brand.TLabel").pack(side=tk.LEFT)

        self.open_source_btn = ttk.Button(toolbar, text="Open Source", command=self._open_source)
        self.open_source_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.reset_source_btn = ttk.Button(toolbar, text="Reset Reference", command=self._reset_source)
        self.reset_source_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.open_target_btn = ttk.Button(toolbar, text="Open Target", command=self._open_target)
        self.open_target_btn.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Separator(toolbar, orient=tk.VERTICAL, style="Toolbar.TSeparator").pack(
            side=tk.LEFT, fill=tk.Y, padx=(8, 14), pady=4
        )
        self.apply_btn = ttk.Button(toolbar, text="Apply Transfer", style="Accent.TButton", command=self._manual_apply)
        self.apply_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.save_btn = ttk.Button(toolbar, text="Save Result", command=self._save_result)
        self.save_btn.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Separator(toolbar, orient=tk.VERTICAL, style="Toolbar.TSeparator").pack(
            side=tk.LEFT, fill=tk.Y, padx=(8, 14), pady=4
        )
        self.reset_zoom_btn = ttk.Button(toolbar, text="Reset Zoom", command=self._reset_zoom)
        self.reset_zoom_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.reset_btn = ttk.Button(toolbar, text="Reset", command=self._reset)
        self.reset_btn.pack(side=tk.LEFT)
        self.status_label = ttk.Label(toolbar, text="Ready", anchor=tk.E, style="Status.TLabel")
        self.status_label.pack(side=tk.RIGHT, padx=(12, 0))
        self.progress = ttk.Progressbar(toolbar, mode="indeterminate", length=110)
        ttk.Separator(self, orient=tk.HORIZONTAL, style="Toolbar.TSeparator").pack(fill=tk.X)

        workspace = ttk.Frame(self, style="Toolbar.TFrame")
        workspace.pack(fill=tk.BOTH, expand=True, padx=16, pady=(14, 16))
        workspace.columnconfigure(1, weight=1)
        workspace.rowconfigure(0, weight=1)
        left_panel = ttk.Frame(workspace, width=260, style="Surface.TFrame", padding=(0, 0, 12, 0))
        left_panel.grid(row=0, column=0, sticky="ns")
        left_panel.pack_propagate(False)
        source_canvas = self._build_source_target_panel(left_panel)
        self._build_viewport(workspace, source_canvas)

        right_panel = ttk.Frame(workspace, width=360, style="Surface.TFrame", padding=(12, 0, 0, 0))
        right_panel.grid(row=0, column=2, sticky="ns")
        right_panel.pack_propagate(False)
        scroll_frame = ScrollableFrame(right_panel)
        scroll_frame.pack(fill=tk.BOTH, expand=True)
        sidebar = scroll_frame.scrollable_frame
        self._build_transfer_panel(sidebar)
        self._build_develop_panels(sidebar)
        self._build_effects_panels(sidebar)
        self._build_mask_panel(sidebar)
        self._on_method_change()
        self._update_aesthetic_ui_state()
        self._update_dependent_control_states()
        self._update_masking_ui_state()
        self._update_action_buttons()
        self._update_image_meta()
        self.deiconify()
        self.lift()
        self.focus_force()
        self._refresh_displays()
        logger.info("Eikona window ready")


def main():
    app = ColorTransferApp()
    app.mainloop()


if __name__ == "__main__":
    main()
