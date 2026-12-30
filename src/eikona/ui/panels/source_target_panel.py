import logging
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

from eikona.image_processing import RESAMPLE_FILTER
from eikona.ui.theme.tokens import COLOR_OUTLINE_VARIANT, COLOR_SURFACE_DIM

logger = logging.getLogger(__name__)

THUMB_W, THUMB_H = 160, 120


class SourceTargetPanelMixin:
    def _build_source_target_panel(self, parent):
        ttk.Label(parent, text="REFERENCE PALETTE", style="Section.TLabel").pack(anchor="w", pady=(4, 8))
        frame = ttk.Frame(parent, style="Surface.TFrame")
        frame.pack(fill="both", expand=False, pady=(0, 6))
        canvas = tk.Canvas(
            frame,
            bg=COLOR_SURFACE_DIM,
            highlightthickness=1,
            highlightbackground=COLOR_OUTLINE_VARIANT,
            width=236,
            height=180,
        )
        canvas.pack(fill="both", expand=True)
        self.source_meta_label = ttk.Label(parent, text="No source loaded", style="Muted.TLabel")
        self.source_meta_label.pack(anchor="w", pady=(0, 18))
        ttk.Label(parent, text="LATEST RESULT", style="Section.TLabel").pack(anchor="w", pady=(0, 8))
        self.thumb_frame = ttk.Frame(parent, style="Surface.TFrame")
        self.thumb_frame.pack(fill="both", expand=True)
        ttk.Label(self.thumb_frame, text="(No results yet)", style="Muted.TLabel").pack(anchor="w", pady=4)
        return canvas

    def _format_image_meta(self, label: str, img: Image.Image | None) -> str:
        if img is None:
            return f"No {label.lower()} loaded"
        width, height = img.size
        return f"{label}: {width} x {height} px | {(width * height) / 1_000_000.0:.1f} MP"

    def _update_image_meta(self):
        if hasattr(self, "source_meta_label"):
            self.source_meta_label.configure(text=self._format_image_meta("Source", self.source_img))
        if hasattr(self, "target_meta_label"):
            image, label = (self.result_img, "Result") if self.result_img is not None else (self.target_img, "Target")
            self.target_meta_label.configure(text=self._format_image_meta(label, image))

    def _update_action_buttons(self):
        if not hasattr(self, "apply_btn"):
            return
        busy = self.is_processing
        self.open_source_btn.configure(state="disabled" if busy else "normal")
        self.reset_source_btn.configure(state="normal" if not busy and self.source_img is not None else "disabled")
        self.open_target_btn.configure(state="disabled" if busy else "normal")
        self.apply_btn.configure(state="disabled" if busy or self.target_img is None else "normal")
        self.save_btn.configure(state="disabled" if busy or self.result_img is None else "normal")
        self.reset_zoom_btn.configure(
            state="normal" if not busy and any((self.source_img, self.target_img, self.result_img)) else "disabled"
        )
        self.reset_btn.configure(state="disabled" if busy else "normal")

    def _load_image(self, path: str) -> Image.Image:
        return ImageOps.exif_transpose(Image.open(path)).convert("RGB")

    def _open_source(self):
        self._open_image(
            "Open Source Image (color palette)", r"D:\Downloads", self._on_source_loaded, "Loading source..."
        )

    def _open_target(self):
        self._open_image("Open Target Image", r"D:\Pictures\My photos", self._on_target_loaded, "Loading target...")

    def _open_image(self, title, preferred_dir, loaded_callback, status):
        path = filedialog.askopenfilename(
            title=title,
            initialdir=preferred_dir if os.path.exists(preferred_dir) else None,
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp")],
        )
        if not path:
            return
        logger.info("Opening image: %s", path)
        self._invalidate_preview_jobs()
        self.is_processing = True
        self._update_action_buttons()
        self._set_status(status)
        self.progress.pack(side="right", padx=8)
        self.progress.start(10)
        self.update_idletasks()

        def run():
            try:
                image = self._load_image(path)
                self.after(0, loaded_callback, image)
                logger.info("Image decoded: %s %s", path, image.size)
            except Exception as error:
                logger.exception("Image load failed: %s", path)
                self.after(0, self._on_load_error, str(error))

        threading.Thread(target=run, daemon=True).start()

    def _preview_image(self, image):
        if max(image.size) <= 1600:
            return image.copy()
        scale = 1600 / max(image.size)
        return image.resize((int(image.width * scale), int(image.height * scale)), RESAMPLE_FILTER)

    def _on_source_loaded(self, img_full):
        logger.info("Source ready: %sx%s", img_full.width, img_full.height)
        self._invalidate_preview_jobs()
        self.source_img_full, self.source_img = img_full, self._preview_image(img_full)
        self._source_thumb_cache = None
        self.canvas_states[0] = {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
        self._cleanup_progress()
        self._show_on_canvas(self.canvases[0], self.source_img)
        self._update_image_meta()
        self._update_action_buttons()
        self._set_status("Source loaded")
        self._queue_preview()

    def _on_load_error(self, err_msg):
        self._cleanup_progress()
        messagebox.showerror("Error", err_msg)
        self._set_status("Ready")

    def _reset_source(self):
        self._invalidate_preview_jobs()
        self.source_img_full = self.source_img = None
        self._source_thumb_cache = None
        self.canvas_states[0] = {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
        self._update_image_meta()
        self._update_action_buttons()
        self._refresh_displays()
        self._queue_preview()
        self._set_status("Source cleared")

    def _on_target_loaded(self, img_full):
        logger.info("Target ready: %sx%s", img_full.width, img_full.height)
        self._invalidate_preview_jobs()
        self.target_img_full, self.target_img = img_full, self._preview_image(img_full)
        self.result_img = None
        self.mask_img = Image.new("L", self.target_img.size, 0)
        self.mask_undo_stack.clear()
        self.mask_redo_stack.clear()
        self.picked_color = None
        self._target_thumb_cache = self._result_thumb_cache = None
        self.canvas_states[1] = {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
        self.canvas_states[2] = {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
        self._cleanup_progress()
        self._update_masking_ui_state()
        self._update_image_meta()
        self._update_action_buttons()
        self._set_view_mode(self.view_mode_var.get())
        self._set_status("Target loaded")
        self._queue_preview()

    def _add_history_thumb(self):
        if self.result_img is None:
            return
        for widget in self.thumb_frame.winfo_children():
            widget.destroy()
        thumb = self.result_img.copy()
        thumb.thumbnail((THUMB_W, THUMB_H), RESAMPLE_FILTER)
        tk_thumb = ImageTk.PhotoImage(thumb, master=self.thumb_frame)
        label = ttk.Label(self.thumb_frame, image=tk_thumb, style="Muted.TLabel")
        label.image = tk_thumb
        label.pack(side="top", anchor="w", pady=(0, 6))
        ttk.Label(self.thumb_frame, text="Latest result", style="Muted.TLabel", anchor="w").pack(side="top", anchor="w")
