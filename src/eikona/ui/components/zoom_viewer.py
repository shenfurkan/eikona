"""Standalone image zoom window."""

import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from eikona.ui.theme.tokens import COLOR_SURFACE_CONTAINER, COLOR_SURFACE_DIM


class ZoomViewer(tk.Toplevel):
    """Pan and zoom a Pillow image in a separate window."""

    def __init__(self, parent, image, title="Preview"):
        super().__init__(parent)
        self.title(title)
        self.geometry("900x700")
        self.minsize(600, 450)
        self.configure(bg=COLOR_SURFACE_CONTAINER)
        self.original_image = image
        self.zoom_level = 1.0
        self.info_label = ttk.Label(self, anchor=tk.CENTER, padding=6)
        self.info_label.pack(fill=tk.X)
        horizontal = ttk.Scrollbar(self, orient=tk.HORIZONTAL, style="M3.Horizontal.TScrollbar")
        horizontal.pack(side=tk.BOTTOM, fill=tk.X)
        vertical = ttk.Scrollbar(self, orient=tk.VERTICAL, style="M3.Vertical.TScrollbar")
        vertical.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas = tk.Canvas(
            self, bg=COLOR_SURFACE_DIM, highlightthickness=0, xscrollcommand=horizontal.set, yscrollcommand=vertical.set
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        horizontal.configure(command=self.canvas.xview)
        vertical.configure(command=self.canvas.yview)
        self.canvas.bind("<ButtonPress-1>", self._start_pan)
        self.canvas.bind("<B1-Motion>", self._pan)
        self.canvas.bind("<Configure>", lambda _event: self._update_display())
        self.bind("<MouseWheel>", self._on_zoom)
        self.bind("<Button-4>", self._on_zoom)
        self.bind("<Button-5>", self._on_zoom)
        self.tk_image = None
        self._update_display()

    def _update_display(self):
        width, height = self.original_image.size
        scaled_size = (max(1, int(width * self.zoom_level)), max(1, int(height * self.zoom_level)))
        resample = Image.Resampling.NEAREST if self.zoom_level > 2.0 else Image.Resampling.BILINEAR
        self.tk_image = ImageTk.PhotoImage(self.original_image.resize(scaled_size, resample), master=self.canvas)
        self.canvas.delete("all")
        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        x = max(0, (canvas_width - scaled_size[0]) // 2)
        y = max(0, (canvas_height - scaled_size[1]) // 2)
        self.canvas.create_image(x, y, anchor=tk.NW, image=self.tk_image)
        self.canvas.configure(
            scrollregion=(0, 0, max(canvas_width, scaled_size[0]), max(canvas_height, scaled_size[1]))
        )
        self.info_label.configure(text=f"Zoom: {self.zoom_level:.0%} | Drag to pan | Scroll wheel to zoom")

    def _start_pan(self, event):
        self.canvas.scan_mark(event.x, event.y)

    def _pan(self, event):
        self.canvas.scan_dragto(event.x, event.y, gain=1)

    def _on_zoom(self, event):
        if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0:
            factor = 1.15
        elif getattr(event, "num", None) == 5 or getattr(event, "delta", 0) < 0:
            factor = 1 / 1.15
        else:
            return
        new_zoom = self.zoom_level * factor
        if 0.1 <= new_zoom <= 10.0:
            self.zoom_level = new_zoom
            self._update_display()
