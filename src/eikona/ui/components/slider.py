"""Labeled canvas slider with a live value chip."""

import logging
import tkinter as tk
from tkinter import ttk

from eikona.ui.theme.tokens import (
    COLOR_OUTLINE,
    COLOR_PRIMARY,
    COLOR_SURFACE_CONTAINER_HIGHEST,
    COLOR_SURFACE_CONTAINER_LOW,
)

logger = logging.getLogger(__name__)


class _SliderControl:
    """Small ttk.Scale-compatible facade used by panels for enable/disable."""

    def __init__(self, slider):
        self._slider = slider

    def configure(self, cnf=None, **kw):
        options = dict(cnf or {}, **kw)
        if "state" in options:
            self._slider._set_enabled(options["state"] != "disabled")

    config = configure

    def get(self):
        return self._slider.variable.get()

    def set(self, value):
        self._slider._set_value(value)

    def cget(self, key):
        if key == "state":
            return "normal" if self._slider._enabled else "disabled"
        return self._slider.track.cget(key)


class M3PillSlider(ttk.Frame):
    """A scale bound to an existing Tk variable with double-click reset."""

    TRACK_PAD = 9
    TRACK_HEIGHT = 26

    def __init__(self, parent, name, variable, from_=0.0, to=1.0, default=0.0, command=None, formatter=None, **kwargs):
        kwargs.setdefault("style", "M3Card.TFrame")
        super().__init__(parent, **kwargs)
        self.columnconfigure(0, weight=1)
        self.variable = variable
        self._from = float(from_)
        self._to = float(to)
        self.default = default
        self.command = command
        self.formatter = formatter or (lambda value: f"{value:g}")
        self._integer = isinstance(variable, tk.IntVar)
        self._enabled = True
        self._dragging = False

        self.name_label = ttk.Label(self, text=name, style="M3PillName.TLabel")
        self.name_label.grid(row=0, column=0, sticky="w")
        self.value_label = ttk.Label(self, style="M3PillValue.TLabel", padding=(8, 3))
        self.value_label.grid(row=0, column=1, sticky="e")
        self.track = tk.Canvas(
            self,
            height=self.TRACK_HEIGHT,
            bg=COLOR_SURFACE_CONTAINER_LOW,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self.track.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        self.scale = _SliderControl(self)
        self.track.bind("<Configure>", lambda _: self._draw())
        self.track.bind("<Button-1>", self._on_press)
        self.track.bind("<B1-Motion>", self._on_drag)
        self.track.bind("<ButtonRelease-1>", self._on_release)
        self._trace_id = variable.trace_add("write", self._on_variable_changed)
        for widget in (self.track, self.name_label, self.value_label):
            widget.bind("<Double-Button-1>", self._reset)
        self._update_value()

    def _ratio(self, value):
        span = self._to - self._from
        if span == 0.0:
            return 0.0
        try:
            ratio = (float(value) - self._from) / span
        except TypeError, ValueError:
            return 0.0
        return min(1.0, max(0.0, ratio))

    def _draw(self):
        canvas = self.track
        width = max(1, canvas.winfo_width())
        height = max(1, canvas.winfo_height())
        canvas.delete("all")
        pad = self.TRACK_PAD
        center_y = height / 2.0
        end_x = max(pad, width - pad)
        thumb_x = pad + (end_x - pad) * self._ratio(self.variable.get())
        if self._enabled:
            track, active, thumb = COLOR_SURFACE_CONTAINER_HIGHEST, COLOR_PRIMARY, COLOR_PRIMARY
        else:
            track, active, thumb = COLOR_OUTLINE, COLOR_OUTLINE, COLOR_OUTLINE
        canvas.create_line(pad, center_y, end_x, center_y, width=4, capstyle=tk.ROUND, fill=track)
        if thumb_x > pad:
            canvas.create_line(pad, center_y, thumb_x, center_y, width=4, capstyle=tk.ROUND, fill=active)
        radius = 7
        # A card-colored ring separates the thumb from the filled track.
        canvas.create_oval(
            thumb_x - radius - 1,
            center_y - radius - 1,
            thumb_x + radius + 1,
            center_y + radius + 1,
            fill=COLOR_SURFACE_CONTAINER_LOW,
            outline="",
        )
        canvas.create_oval(
            thumb_x - radius, center_y - radius, thumb_x + radius, center_y + radius, fill=thumb, outline=""
        )

    def _update_value(self):
        try:
            self.value_label.configure(text=self.formatter(float(self.variable.get())))
        except TypeError, ValueError:
            logger.debug("Slider value is not numeric; showing raw value %r", self.variable.get())
            self.value_label.configure(text=str(self.variable.get()))
        self._draw()

    def _set_value(self, value, notify=False):
        if self._integer:
            value = round(float(value))
        else:
            value = round(float(value), 4)
        try:
            changed = self.variable.get() != value
        except tk.TclError:
            changed = False
        if changed:
            self.variable.set(value)
        else:
            self._update_value()
        if notify and self.command:
            self.command(str(value))

    def _set_enabled(self, enabled):
        if enabled == self._enabled:
            return
        self._enabled = enabled
        self._dragging = False
        self.track.configure(cursor="hand2" if enabled else "")
        self._draw()

    def _set_from_x(self, x):
        width = max(1, self.track.winfo_width())
        pad = self.TRACK_PAD
        usable = max(1, width - 2 * pad)
        ratio = min(1.0, max(0.0, (x - pad) / usable))
        self._set_value(self._from + ratio * (self._to - self._from), notify=True)

    def _on_press(self, event):
        if not self._enabled:
            return
        self.track.focus_set()
        self._dragging = True
        self._set_from_x(event.x)

    def _on_drag(self, event):
        if self._enabled and self._dragging:
            self._set_from_x(event.x)

    def _on_release(self, _event):
        self._dragging = False

    def _on_variable_changed(self, *_args):
        self._update_value()

    def _reset(self, _event=None):
        self._set_value(self.default, notify=True)
        return "break"
