"""Accordion card widget."""

from tkinter import ttk

from eikona.ui.theme.icons import get_icon
from eikona.ui.theme.tokens import COLOR_ON_SURFACE_VARIANT, COLOR_PRIMARY


class M3AccordionCard(ttk.Frame):
    """A reusable collapsible card whose children belong in ``content_frame``."""

    def __init__(self, parent, title, icon=None, is_open=True, badge=False, **kwargs):
        kwargs.setdefault("style", "M3Card.TFrame")
        super().__init__(parent, **kwargs)
        self.columnconfigure(0, weight=1)
        self.title = title
        self.is_open = is_open
        self._icon_name = icon

        self.header = ttk.Frame(self, style="M3CardHeader.TFrame", padding=(12, 10))
        self.header.grid(row=0, column=0, sticky="ew")
        self.header.columnconfigure(1, weight=1)
        self.icon_label = ttk.Label(self.header, style="M3Card.TLabel")
        self.icon_label.grid(row=0, column=0, padx=(0, 6))
        self.title_label = ttk.Label(self.header, text=title, style="M3Card.TLabel")
        self.title_label.grid(row=0, column=1, sticky="w")
        self.badge_label = ttk.Label(self.header, text="*", style="M3Badge.TLabel", padding=(4, 0))
        self.chevron_label = ttk.Label(self.header, style="M3Card.TLabel")
        self.chevron_label.grid(row=0, column=3, padx=(6, 0))

        self.content_frame = ttk.Frame(self, style="M3Card.TFrame", padding=(12, 2, 12, 12))
        self.content_frame.columnconfigure(0, weight=0)
        self.content_frame.columnconfigure(1, weight=1)
        for widget in (self.header, self.icon_label, self.title_label, self.badge_label, self.chevron_label):
            widget.configure(cursor="hand2")
            widget.bind("<Button-1>", self._toggle_event)
        self.set_badge(badge)
        self._update_header()
        if self.is_open:
            self.content_frame.grid(row=1, column=0, sticky="nsew")

    def _toggle_event(self, _event):
        self.toggle()

    def _update_header(self):
        color = COLOR_PRIMARY if self.is_open else COLOR_ON_SURFACE_VARIANT
        if self._icon_name:
            self.icon_label.configure(image=get_icon(self._icon_name, color=color, master=self), text="")
        else:
            self.icon_label.configure(image="", text="")
        name = "expand_more" if self.is_open else "chevron_right"
        self.chevron_label.configure(image=get_icon(name, color=color, master=self), text="")

    def set_open(self, is_open):
        if bool(is_open) != self.is_open:
            self.toggle()

    def toggle(self):
        self.is_open = not self.is_open
        if self.is_open:
            self.content_frame.grid(row=1, column=0, sticky="nsew")
        else:
            self.content_frame.grid_remove()
        self._update_header()

    def set_badge(self, visible=True):
        if visible:
            self.badge_label.grid(row=0, column=2, padx=(6, 0))
        else:
            self.badge_label.grid_remove()


class CollapsibleFrame(M3AccordionCard):
    """Backward-compatible name for the Material 3 accordion card."""

    def __init__(self, parent, title, is_open=True, **kwargs):
        super().__init__(parent, title, is_open=is_open, **kwargs)
        self.title_text = title
