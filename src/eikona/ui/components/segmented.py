"""Two-option segmented control."""

import tkinter as tk
from tkinter import ttk


class M3SegmentedButton(ttk.Frame):
    """Single/split segmented selector exposing both radio buttons."""

    def __init__(
        self,
        parent,
        variable=None,
        command=None,
        single_value="single",
        split_value="split",
        single_text="Single",
        split_text="Split",
        **kwargs,
    ):
        kwargs.setdefault("style", "M3Card.TFrame")
        super().__init__(parent, **kwargs)
        self.variable = variable or tk.StringVar(master=self, value=single_value)
        self.single_button = ttk.Radiobutton(
            self,
            text=single_text,
            value=single_value,
            variable=self.variable,
            command=command,
            style="M3Segmented.TRadiobutton",
        )
        self.split_button = ttk.Radiobutton(
            self,
            text=split_text,
            value=split_value,
            variable=self.variable,
            command=command,
            style="M3Segmented.TRadiobutton",
        )
        self.single_button.grid(row=0, column=0, sticky="ew")
        self.split_button.grid(row=0, column=1, sticky="ew")
        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)
