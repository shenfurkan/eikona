"""Material-styled ttk checkbutton."""

from tkinter import ttk


class M3Switch(ttk.Checkbutton):
    """ttk.Checkbutton-compatible toggle with the M3 switch style."""

    def __init__(self, parent, variable=None, command=None, **kwargs):
        kwargs.setdefault("style", "M3Switch.TCheckbutton")
        if variable is not None:
            kwargs["variable"] = variable
        if command is not None:
            kwargs["command"] = command
        super().__init__(parent, **kwargs)
