import logging
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from eikona.image_processing import RESAMPLE_FILTER
from eikona.ui.theme.tokens import (
    COLOR_ON_SURFACE,
    COLOR_ON_SURFACE_VARIANT,
    COLOR_OUTLINE,
    COLOR_OUTLINE_VARIANT,
    COLOR_SURFACE_DIM,
)
from eikona.ui.theme.typography import font_tokens

logger = logging.getLogger(__name__)

BIG_W, BIG_H = 320, 240


class ViewportMixin:
    def _build_viewport(self, main_workspace, source_canvas):
        center_panel = ttk.Frame(main_workspace, style="Surface.TFrame", padding=(4, 0, 4, 0))
        center_panel.grid(row=0, column=1, sticky="nsew")
        center_panel.rowconfigure(1, weight=1)
        center_panel.columnconfigure(0, weight=1)

        center_toolbar = ttk.Frame(center_panel, style="Surface.TFrame", padding=(2, 2, 2, 10))
        center_toolbar.grid(row=0, column=0, sticky="ew")
        self.view_mode_segmented = self._make_view_mode_control(center_toolbar)
        self.view_mode_segmented.pack(side=tk.LEFT, padx=(0, 8))
        self.single_view_btn = self.view_mode_segmented.single_button
        self.split_view_btn = self.view_mode_segmented.split_button
        self.target_meta_label = ttk.Label(center_toolbar, text="No target loaded", style="Muted.TLabel")
        self.target_meta_label.pack(side=tk.RIGHT)

        self.canvas_container = ttk.Frame(center_panel, style="Surface.TFrame")
        self.canvas_container.grid(row=1, column=0, sticky="nsew")
        self.canvas_container.rowconfigure(0, weight=1)
        self.canvases = [source_canvas]

        target_frame = ttk.Frame(self.canvas_container, style="Surface.TFrame")
        target_frame.columnconfigure(0, weight=1)
        target_frame.rowconfigure(0, weight=1)
        target_canvas = tk.Canvas(
            target_frame,
            bg=COLOR_SURFACE_DIM,
            highlightthickness=1,
            highlightbackground=COLOR_OUTLINE_VARIANT,
        )
        target_canvas.grid(row=0, column=0, sticky="nsew")
        target_canvas.grid_forget()
        self.canvases.append(target_canvas)

        result_frame = ttk.Frame(self.canvas_container, style="Surface.TFrame")
        result_frame.columnconfigure(0, weight=1)
        result_frame.rowconfigure(0, weight=1)
        result_canvas = tk.Canvas(
            result_frame,
            bg=COLOR_SURFACE_DIM,
            highlightthickness=1,
            highlightbackground=COLOR_OUTLINE_VARIANT,
        )
        result_frame.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)
        result_canvas.grid(sticky="nsew")
        self.canvases.append(result_canvas)
        self.canvas_container.columnconfigure(0, weight=1)

        target_canvas.bind("<Button-1>", self._on_target_click)
        target_canvas.bind("<B1-Motion>", self._on_target_drag)
        target_canvas.bind("<ButtonRelease-1>", self._on_target_release)
        for index, canvas in enumerate(self.canvases):
            canvas.bind("<MouseWheel>", lambda event, idx=index: self._on_canvas_zoom(event, idx))
            canvas.bind("<Button-4>", lambda event, idx=index: self._on_canvas_zoom(event, idx))
            canvas.bind("<Button-5>", lambda event, idx=index: self._on_canvas_zoom(event, idx))
            canvas.bind("<ButtonPress-3>", lambda event, idx=index: self._start_pan(event, idx))
            canvas.bind("<B3-Motion>", lambda event, idx=index: self._do_pan(event, idx))
        self.bind("<Configure>", self._on_window_resize)

    def _make_view_mode_control(self, parent):
        from eikona.ui.components import M3SegmentedButton

        return M3SegmentedButton(
            parent,
            variable=self.view_mode_var,
            command=lambda: self._set_view_mode(self.view_mode_var.get()),
            single_value="Single",
            split_value="BeforeAfter",
            single_text="Single View",
            split_text="Before / After",
        )

    def _set_single_view(self):
        self._set_view_mode("Single")

    def _set_split_view(self):
        self._set_view_mode("BeforeAfter")

    def _set_view_mode(self, mode: str):
        logger.debug("View mode changed: %s", mode)
        self.view_mode_var.set(mode)
        self.canvases[1].master.grid_forget()
        self.canvases[2].master.grid_forget()
        if mode == "Single":
            canvas = (
                self.canvases[1]
                if self.color_picking_active
                or (self.mask_enabled_var.get() and self.target_img is not None)
                or (self.result_img is None and self.target_img is not None)
                else self.canvases[2]
            )
            canvas.master.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)
            canvas.grid(row=0, column=0, sticky="nsew")
            self.canvas_container.columnconfigure(0, weight=1)
            self.canvas_container.columnconfigure(1, weight=0)
        else:
            self.canvases[1].master.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)
            self.canvases[1].grid(row=0, column=0, sticky="nsew")
            self.canvases[2].master.grid(row=0, column=1, sticky="nsew", padx=2, pady=2)
            self.canvases[2].grid(row=0, column=0, sticky="nsew")
            self.canvas_container.columnconfigure(0, weight=1)
            self.canvas_container.columnconfigure(1, weight=1)
        self.update_idletasks()
        self._refresh_displays()

    def _reset_zoom(self, idx=None):
        if idx is not None:
            self.canvas_states[idx] = {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
            image = (self.source_img, self.target_img, self.result_img)[idx]
            if image:
                self._show_on_canvas(self.canvases[idx], image)
            return
        for index in range(3):
            self.canvas_states[index] = {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
        self._refresh_displays()

    def _on_canvas_zoom(self, event, idx):
        state = self.canvas_states[idx]
        old_zoom = state["zoom"]
        if event.num == 4 or (hasattr(event, "delta") and event.delta > 0):
            new_zoom = min(old_zoom * 1.2, 15.0)
        elif event.num == 5 or (hasattr(event, "delta") and event.delta < 0):
            new_zoom = max(old_zoom / 1.2, 0.1)
        else:
            return
        if old_zoom == new_zoom:
            return
        canvas, image = self.canvases[idx], (self.source_img, self.target_img, self.result_img)[idx]
        if image is None:
            return
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 10 or height < 10:
            width, height = BIG_W, BIG_H
        image_width, image_height = image.size
        base_scale = min(width / image_width, height / image_height) * 0.92
        old_total, new_total = base_scale * old_zoom, base_scale * new_zoom
        image_x = (event.x - ((width - int(image_width * old_total)) // 2 + state["pan_x"])) / old_total
        image_y = (event.y - ((height - int(image_height * old_total)) // 2 + state["pan_y"])) / old_total
        state["zoom"] = new_zoom
        state["pan_x"] = event.x - image_x * new_total - (width - int(image_width * new_total)) // 2
        state["pan_y"] = event.y - image_y * new_total - (height - int(image_height * new_total)) // 2
        self._show_on_canvas(canvas, image)

    def _start_pan(self, event, idx):
        self.canvas_states[idx]["last_x"] = event.x
        self.canvas_states[idx]["last_y"] = event.y

    def _do_pan(self, event, idx):
        state = self.canvas_states[idx]
        if "last_x" not in state:
            return
        state["pan_x"] += event.x - state["last_x"]
        state["pan_y"] += event.y - state["last_y"]
        state["last_x"], state["last_y"] = event.x, event.y
        image = (self.source_img, self.target_img, self.result_img)[idx]
        if image:
            self._show_on_canvas(self.canvases[idx], image)

    def _on_window_resize(self, event):
        if self._is_closing or event.widget != self:
            return
        if self._resize_after:
            try:
                self.after_cancel(self._resize_after)
            except tk.TclError:
                logger.debug("Resize timer already gone while cancelling")
        try:
            self._resize_after = self.after(200, self._refresh_displays)
        except tk.TclError:
            logger.debug("Cannot schedule refresh; window is closing")
            self._resize_after = None

    def _show_on_canvas(self, canvas: tk.Canvas, img: Image.Image):
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 10 or height < 10:
            width, height = BIG_W, BIG_H
        image_width, image_height = img.size
        base_scale = min(width / image_width, height / image_height) * 0.92
        idx = self.canvases.index(canvas) if canvas in self.canvases else -1
        state = self.canvas_states[idx] if idx != -1 else {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
        scale = base_scale * state["zoom"]
        scaled_width, scaled_height = int(image_width * scale), int(image_height * scale)
        if scaled_width <= 0 or scaled_height <= 0:
            return
        x, y = (width - scaled_width) // 2 + int(state["pan_x"]), (height - scaled_height) // 2 + int(state["pan_y"])
        if idx != -1:
            state.update(image_x=x, image_y=y, image_w=scaled_width, image_h=scaled_height, image_scale=scale)

        # Render only the on-screen intersection; zoomed images never allocate an
        # off-screen buffer larger than the viewport.
        left, top = max(0, x), max(0, y)
        right, bottom = min(width, x + scaled_width), min(height, y + scaled_height)
        if right <= left or bottom <= top:
            canvas.delete("all")
            canvas.create_rectangle(0, 0, width, height, fill=COLOR_SURFACE_DIM, outline=COLOR_SURFACE_DIM)
            canvas.create_rectangle(x, y, x + scaled_width, y + scaled_height, outline=COLOR_OUTLINE, width=1)
            canvas._tk_img = None
            return

        view_width, view_height = right - left, bottom - top
        box = (
            (left - x) / scale,
            (top - y) / scale,
            (right - x) / scale,
            (bottom - y) / scale,
        )
        cache_name = ("_source_thumb_cache", "_target_thumb_cache", "_result_thumb_cache")[idx] if idx != -1 else None
        if cache_name:
            cache = getattr(self, cache_name, None)
            ref_name, view_name = f"{cache_name}_img_ref", f"{cache_name}_size"
            view_key = (width, height, x, y, scaled_width, scaled_height)
            # Compare identity, not pixels: PIL.__eq__ copies and compares the whole image.
            if cache is None or getattr(self, ref_name, None) is not img or getattr(self, view_name, None) != view_key:
                cache = img.resize((view_width, view_height), RESAMPLE_FILTER, box=box)
                setattr(self, cache_name, cache)
                setattr(self, ref_name, img)
                setattr(self, view_name, view_key)
            thumb = cache
        else:
            thumb = img.resize((view_width, view_height), RESAMPLE_FILTER, box=box)

        if idx == 1:
            self.target_scale, self.target_x, self.target_y = scale, x, y
            self.target_sw, self.target_sh = scaled_width, scaled_height
            if self.mask_enabled_var.get() and self.mask_img is not None:
                # Resize and blend only the visible mask patch; this runs on every brush move.
                mask = self.mask_img.resize((view_width, view_height), Image.Resampling.BILINEAR, box=box)
                opacity = self.mask_opacity_var.get()
                overlay_mask = mask.point(lambda value: int(value * opacity))
                thumb = Image.composite(Image.new("RGB", thumb.size, (255, 0, 0)), thumb, overlay_mask)

        tk_img = ImageTk.PhotoImage(thumb, master=canvas)
        canvas.delete("all")
        canvas.create_rectangle(0, 0, width, height, fill=COLOR_SURFACE_DIM, outline=COLOR_SURFACE_DIM)
        canvas.create_image(left, top, anchor=tk.NW, image=tk_img)
        canvas.create_rectangle(x, y, x + scaled_width, y + scaled_height, outline=COLOR_OUTLINE, width=1)
        canvas._tk_img = tk_img

    def _draw_placeholder(self, canvas, title, subtitle):
        """Draw a centered empty-state message on a canvas without an image."""
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 10 or height < 10:
            width, height = BIG_W, BIG_H
        canvas.delete("all")
        canvas.create_rectangle(0, 0, width, height, fill=COLOR_SURFACE_DIM, outline=COLOR_SURFACE_DIM)
        fonts = font_tokens(self)
        center_x, center_y = width // 2, height // 2
        wrap_width = max(120, width - 32)
        canvas.create_text(
            center_x,
            center_y - 22,
            text=title,
            fill=COLOR_ON_SURFACE,
            font=fonts["title"],
            width=wrap_width,
            justify=tk.CENTER,
        )
        canvas.create_line(center_x - 18, center_y, center_x + 18, center_y, fill=COLOR_OUTLINE, width=2)
        canvas.create_text(
            center_x,
            center_y + 24,
            text=subtitle,
            fill=COLOR_ON_SURFACE_VARIANT,
            font=fonts["body"],
            width=wrap_width,
            justify=tk.CENTER,
        )
        canvas._tk_img = None

    def _refresh_displays(self):
        if self._is_closing:
            return
        if self.source_img:
            self._show_on_canvas(self.canvases[0], self.source_img)
        else:
            self._draw_placeholder(self.canvases[0], "No reference image", "Open Source to add a color palette.")
        if self.target_img:
            self._show_on_canvas(self.canvases[1], self.target_img)
        else:
            self._draw_placeholder(self.canvases[1], "Open a target image", "Choose a photo to start editing.")
        if self.result_img:
            self._show_on_canvas(self.canvases[2], self.result_img)
        elif self.target_img is None:
            self._draw_placeholder(self.canvases[2], "Nothing to preview yet", "Open a target image to begin.")
        else:
            self._draw_placeholder(self.canvases[2], "No result yet", "Adjust a control to render a preview.")
        self._add_history_thumb()
