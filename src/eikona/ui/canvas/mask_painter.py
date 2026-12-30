import logging
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageDraw, ImageOps

from eikona.image_processing import detect_sky_mask, generate_color_range_mask
from eikona.ui.components import CollapsibleFrame, M3Switch
from eikona.ui.theme.tokens import COLOR_ON_SURFACE, COLOR_ON_SURFACE_VARIANT

logger = logging.getLogger(__name__)


class MaskPainterMixin:
    def _build_mask_panel(self, parent):
        panel = CollapsibleFrame(parent, "Selection & Masking", is_open=False)
        panel.pack(fill="x", expand=True, pady=(0, 8))
        self.mask_enabled_switch = M3Switch(
            panel.content_frame, text="Enable Masking", variable=self.mask_enabled_var, command=self._on_mask_toggle
        )
        self.mask_enabled_switch.grid(row=0, column=0, columnspan=2, sticky="w", pady=2)
        self.erase_cb = M3Switch(panel.content_frame, text="Erase Mode", variable=self.erase_mode_var)
        self.erase_cb.grid(row=0, column=2, sticky="w", pady=2)
        self._create_slider(
            panel.content_frame, "Brush Size", self.brush_size_var, 5, 150, 30, row=1, attr_prefix="brush"
        )
        self._create_slider(
            panel.content_frame,
            "Feather Rad",
            self.mask_feather_var,
            0.0,
            100.0,
            0.0,
            row=2,
            attr_prefix="mask_feather",
        )
        self._create_slider(
            panel.content_frame,
            "Opacity",
            self.mask_opacity_var,
            0.0,
            1.0,
            0.4,
            row=3,
            attr_prefix="mask_opacity",
            command=lambda _: self._on_opacity_slider_change(),
        )
        self.lbl_apply_mode = ttk.Label(panel.content_frame, text="Apply Mode", style="Card.TLabel")
        self.lbl_apply_mode.grid(row=4, column=0, padx=(0, 4), sticky="w")
        self.mask_apply_mode_cb = ttk.Combobox(
            panel.content_frame,
            textvariable=self.mask_apply_mode_var,
            values=["Apply to Selected", "Apply to Outside Selected"],
            state="readonly",
            width=18,
        )
        self.mask_apply_mode_cb.grid(row=4, column=1, columnspan=2, sticky="ew", padx=(0, 8), pady=2)
        self.mask_apply_mode_cb.bind("<<ComboboxSelected>>", lambda _: self._queue_preview())
        self.undo_mask_btn = ttk.Button(panel.content_frame, text="Undo", command=self._undo_mask)
        self.undo_mask_btn.grid(row=5, column=0, sticky="ew", padx=(0, 2), pady=2)
        self.redo_mask_btn = ttk.Button(panel.content_frame, text="Redo", command=self._redo_mask)
        self.redo_mask_btn.grid(row=5, column=1, sticky="ew", padx=(2, 2), pady=2)
        self.invert_mask_btn = ttk.Button(panel.content_frame, text="Invert", command=self._invert_mask)
        self.invert_mask_btn.grid(row=5, column=2, sticky="ew", padx=(2, 8), pady=2)
        self.clear_mask_btn = ttk.Button(panel.content_frame, text="Clear Mask", command=self._clear_mask)
        self.clear_mask_btn.grid(row=6, column=0, columnspan=3, sticky="ew", padx=(0, 8), pady=4)
        self.auto_sky_btn = ttk.Button(panel.content_frame, text="Select Sky", command=self._auto_select_sky)
        self.auto_sky_btn.grid(row=7, column=0, columnspan=3, sticky="ew", padx=(0, 8), pady=4)
        self.color_picker_btn = ttk.Button(
            panel.content_frame, text="Color Picker Mask", command=self._activate_color_picker
        )
        self.color_picker_btn.grid(row=8, column=0, columnspan=3, sticky="ew", padx=(0, 8), pady=4)
        self._create_slider(
            panel.content_frame,
            "Fuzziness",
            self.color_range_fuzziness_var,
            10,
            150,
            50,
            row=9,
            attr_prefix="fuzziness",
            command=lambda _: self._on_fuzziness_slider_change(),
        )

    def _on_target_click(self, event):
        if self.target_img is None:
            return
        if self.color_picking_active:
            if self.target_scale == 0:
                return
            x, y = (
                int((event.x - self.target_x) / self.target_scale),
                int((event.y - self.target_y) / self.target_scale),
            )
            if 0 <= x < self.target_img.width and 0 <= y < self.target_img.height:
                pixel = self.target_img.getpixel((x, y))
                self.picked_color = (pixel, pixel, pixel) if isinstance(pixel, int) else tuple(pixel[:3])
                self.color_picking_active = False
                self.config(cursor="")
                self.mask_enabled_var.set(True)
                self._push_mask_undo()
                self._update_color_range_mask()
                self._update_masking_ui_state()
            return
        if self.mask_enabled_var.get() and self.mask_img is not None:
            self._push_mask_undo()
            self.prev_mask_x = self.prev_mask_y = None
            self._paint_mask(event.x, event.y)

    def _on_target_drag(self, event):
        if (
            not self.color_picking_active
            and self.mask_enabled_var.get()
            and self.target_img is not None
            and self.mask_img is not None
        ):
            self._paint_mask(event.x, event.y)

    def _on_target_release(self, event):
        self.prev_mask_x = self.prev_mask_y = None
        self._update_masking_ui_state()

    def _paint_mask(self, cx, cy):
        if self.target_scale == 0 or self.mask_img is None:
            return
        self._cancel_pending_mask_update()
        x = max(0, min(int((cx - self.target_x) / self.target_scale), self.target_img.width - 1))
        y = max(0, min(int((cy - self.target_y) / self.target_scale), self.target_img.height - 1))
        draw, radius = ImageDraw.Draw(self.mask_img), self.brush_size_var.get()
        color = 0 if self.erase_mode_var.get() else 255
        if self.prev_mask_x is None:
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=color)
        else:
            draw.line([(self.prev_mask_x, self.prev_mask_y), (x, y)], fill=color, width=radius * 2)
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=color)
        self.prev_mask_x, self.prev_mask_y = x, y
        self._show_on_canvas(self.canvases[1], self.target_img)
        self._queue_preview()

    def _push_mask_undo(self):
        if self.mask_img is None:
            return
        self.mask_undo_stack.append(self.mask_img.copy())
        if len(self.mask_undo_stack) > 20:
            self.mask_undo_stack.pop(0)
        self.mask_redo_stack.clear()
        self._update_masking_ui_state()

    def _cancel_pending_mask_update(self):
        """Invalidate in-flight automatic masks and a queued fuzziness update.

        Manual strokes, undo and clear must win over a slower worker result even if that result
        arrives a moment later.
        """
        self._mask_job_id += 1
        if self._fuzziness_after is not None:
            try:
                self.after_cancel(self._fuzziness_after)
            except tk.TclError:
                logger.debug("Fuzziness timer already gone while cancelling")
            self._fuzziness_after = None

    def _undo_mask(self):
        self._cancel_pending_mask_update()
        if self.mask_undo_stack and self.mask_img is not None:
            self.mask_redo_stack.append(self.mask_img.copy())
            if len(self.mask_redo_stack) > 20:
                self.mask_redo_stack.pop(0)
            self.mask_img = self.mask_undo_stack.pop()
            self._update_masking_ui_state()
            self._show_on_canvas(self.canvases[1], self.target_img)
            self._queue_preview()

    def _redo_mask(self):
        self._cancel_pending_mask_update()
        if self.mask_redo_stack and self.mask_img is not None:
            self.mask_undo_stack.append(self.mask_img.copy())
            if len(self.mask_undo_stack) > 20:
                self.mask_undo_stack.pop(0)
            self.mask_img = self.mask_redo_stack.pop()
            self._update_masking_ui_state()
            self._show_on_canvas(self.canvases[1], self.target_img)
            self._queue_preview()

    def _invert_mask(self):
        if self.mask_img is not None:
            self._cancel_pending_mask_update()
            self._push_mask_undo()
            self.mask_img = ImageOps.invert(self.mask_img)
            self._show_on_canvas(self.canvases[1], self.target_img)
            self._queue_preview()
            self._update_masking_ui_state()

    def _clear_mask(self):
        if self.target_img is not None:
            self._cancel_pending_mask_update()
            self._push_mask_undo()
            self.mask_img = Image.new("L", self.target_img.size, 0)
            self.picked_color = None
            self._update_masking_ui_state()
            self._set_view_mode(self.view_mode_var.get())
            self._queue_preview()

    def _on_mask_toggle(self):
        self._update_masking_ui_state()
        if self.target_img:
            self._set_view_mode(self.view_mode_var.get())
        self._queue_preview()

    def _update_masking_ui_state(self):
        enabled = self.mask_enabled_var.get()
        state, color = ("normal", COLOR_ON_SURFACE) if enabled else ("disabled", COLOR_ON_SURFACE_VARIANT)
        self.erase_cb.configure(state=state)
        self.brush_scale.configure(state=state)
        for prefix in ("mask_feather", "mask_opacity"):
            for suffix in ("scale", "lbl_name", "lbl_val"):
                widget = getattr(self, f"{prefix}_{suffix}", None)
                if widget is not None:
                    widget.configure(**({"state": state} if suffix == "scale" else {"foreground": color}))
        self.mask_apply_mode_cb.configure(state="readonly" if enabled else "disabled")
        self.undo_mask_btn.configure(state="normal" if enabled and self.mask_undo_stack else "disabled")
        self.redo_mask_btn.configure(state="normal" if enabled and self.mask_redo_stack else "disabled")
        self.invert_mask_btn.configure(state=state)
        self.clear_mask_btn.configure(state=state)
        self.brush_lbl_name.configure(foreground=color)
        self.brush_lbl_val.configure(foreground=color)
        self.lbl_apply_mode.configure(foreground=color)
        has_target = self.target_img is not None
        self.auto_sky_btn.configure(state="normal" if has_target else "disabled")
        self.color_picker_btn.configure(state="normal" if has_target else "disabled")
        fuzziness_active = enabled and self.picked_color is not None
        fuzziness_state = "normal" if fuzziness_active else "disabled"
        fuzziness_color = COLOR_ON_SURFACE if fuzziness_active else COLOR_ON_SURFACE_VARIANT
        self.fuzziness_scale.configure(state=fuzziness_state)
        self.fuzziness_lbl_name.configure(foreground=fuzziness_color)
        self.fuzziness_lbl_val.configure(foreground=fuzziness_color)

    def _on_opacity_slider_change(self):
        if self.target_img:
            self._show_on_canvas(self.canvases[1], self.target_img)

    def _activate_color_picker(self):
        if self.target_img is not None:
            self.color_picking_active = True
            self.config(cursor="crosshair")
            self._set_status("Click on the target image to pick a color")
            self._set_view_mode(self.view_mode_var.get())

    def _on_fuzziness_slider_change(self):
        if self.picked_color is None or self.target_img is None:
            return
        if self._fuzziness_after is not None:
            try:
                self.after_cancel(self._fuzziness_after)
            except tk.TclError:
                logger.debug("Fuzziness timer already gone while cancelling")
        # Coalesce slider drags into one mask rebuild (and one undo entry).
        self._fuzziness_after = self.after(200, self._apply_fuzziness_change)

    def _apply_fuzziness_change(self):
        self._fuzziness_after = None
        if self._is_closing or self.picked_color is None or self.target_img is None:
            return
        if not self.mask_enabled_var.get():
            return
        self._push_mask_undo()
        self._update_color_range_mask()

    def _update_color_range_mask(self):
        if self.target_img is None or self.picked_color is None:
            return
        self._mask_job_id += 1
        job_id = self._mask_job_id
        target = self.target_img.copy()
        picked_color = tuple(self.picked_color)
        fuzziness = self.color_range_fuzziness_var.get()
        self._set_status("Building color mask...")
        threading.Thread(
            target=self._do_color_range_mask,
            args=(target, picked_color, fuzziness, job_id),
            daemon=True,
        ).start()

    def _do_color_range_mask(self, target, picked_color, fuzziness, job_id):
        try:
            mask_img = generate_color_range_mask(target, picked_color, fuzziness)
            # The UI callback drops results whose job id was superseded by a newer edit.
            self.after(0, self._on_color_range_mask_done, mask_img, job_id)
        except Exception as error:
            logger.exception("Color range mask generation failed")
            self.after(0, self._on_color_range_mask_error, job_id, str(error))

    def _on_color_range_mask_done(self, mask_img, job_id):
        if self._is_closing or job_id != self._mask_job_id or self.target_img is None:
            return
        self.mask_img = mask_img
        self._update_masking_ui_state()
        self._show_on_canvas(self.canvases[1], self.target_img)
        self._queue_preview()
        self._set_status("Color range mask applied")

    def _on_color_range_mask_error(self, job_id, error_msg):
        if self._is_closing or job_id != self._mask_job_id:
            return
        self._set_status("Ready")
        messagebox.showerror("Error", f"Color range mask generation failed: {error_msg}")

    def _auto_select_sky(self):
        if self.target_img is None:
            return
        self._cancel_pending_mask_update()
        self._push_mask_undo()
        self._set_status("Detecting sky...")
        self.update_idletasks()
        try:
            self.mask_img = detect_sky_mask(self.target_img)
            self.mask_enabled_var.set(True)
            self.picked_color = None
            self._update_masking_ui_state()
            self._show_on_canvas(self.canvases[1], self.target_img)
            self._queue_preview()
            self._set_status("Sky mask applied")
            logger.info("Sky mask applied")
        except Exception as error:
            logger.exception("Sky detection failed")
            messagebox.showerror("Error", f"Sky detection failed: {error}")
            self._set_status("Ready")
