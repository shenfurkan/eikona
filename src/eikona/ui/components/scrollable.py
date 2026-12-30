"""Scrollable sidebar container."""

import tkinter as tk
from tkinter import ttk

from eikona.ui.theme.tokens import COLOR_SURFACE


class ScrollableFrame(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, style="Sidebar.TFrame")
        self.canvas = tk.Canvas(self, bg=COLOR_SURFACE, highlightthickness=0, bd=0)
        self.scrollbar = ttk.Scrollbar(
            self, orient="vertical", style="M3.Vertical.TScrollbar", command=self.canvas.yview
        )
        self.scrollable_frame = ttk.Frame(self.canvas, style="Sidebar.TFrame")
        self.scrollable_frame.bind(
            "<Configure>", lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        self.canvas_window = self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        # Wheel events bubble to the toplevel, so only scroll while the pointer is inside this panel.
        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.winfo_toplevel().bind(sequence, self._on_mousewheel, add="+")

    def _on_canvas_configure(self, event):
        self.canvas.itemconfig(self.canvas_window, width=event.width)

    def _on_mousewheel(self, event):
        widget = self.winfo_containing(event.x_root, event.y_root)
        while widget is not None and widget is not self:
            widget = getattr(widget, "master", None)
        if widget is None:
            return None
        if event.num == 4 or getattr(event, "delta", 0) > 0:
            self.canvas.yview_scroll(-1, "units")
        elif event.num == 5 or getattr(event, "delta", 0) < 0:
            self.canvas.yview_scroll(1, "units")
        return "break"
