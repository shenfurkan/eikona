import tkinter as tk
from tkinter import ttk

from eikona.ui.components import CollapsibleFrame, M3PillSlider
from eikona.ui.theme.tokens import COLOR_ON_SURFACE, COLOR_ON_SURFACE_VARIANT


class DevelopPanelMixin:
    def _create_slider(
        self, parent, label_text, var, from_, to, default_val, row, col_start=0, attr_prefix=None, command=None
    ):
        command = command or (lambda _: self._queue_preview())

        def format_value(value):
            if isinstance(var, tk.IntVar):
                return f"{int(value)}"
            if abs(to) <= 3.0:
                return f"{value:+.2f}" if from_ < 0 else f"{value:.2f}"
            return f"{value:+.1f}" if from_ < 0 else f"{value:.1f}"

        slider = M3PillSlider(
            parent, label_text, var, from_=from_, to=to, default=default_val, command=command, formatter=format_value
        )
        slider.grid(row=row, column=col_start, columnspan=3, sticky="ew", padx=(0, 8), pady=4)
        if attr_prefix:
            self.__dict__.update(
                {
                    f"{attr_prefix}_scale": slider.scale,
                    f"{attr_prefix}_lbl_name": slider.name_label,
                    f"{attr_prefix}_lbl_val": slider.value_label,
                }
            )
        return slider.scale

    def _set_slider_enabled(self, attr_prefix: str, enabled: bool):
        color = COLOR_ON_SURFACE if enabled else COLOR_ON_SURFACE_VARIANT
        for suffix, option, value in (
            ("scale", "state", "normal" if enabled else "disabled"),
            ("lbl_name", "foreground", color),
            ("lbl_val", "foreground", color),
        ):
            widget = getattr(self, f"{attr_prefix}_{suffix}", None)
            if widget is not None:
                widget.configure(**{option: value})

    def _build_develop_panels(self, parent):
        basic = CollapsibleFrame(parent, "Basic Adjustments", is_open=True)
        basic.pack(fill="x", expand=True, pady=(0, 8))
        for row, (label, variable, start, end, default) in enumerate(
            (
                ("Temperature", self.temp_var, -100, 100, 0.0),
                ("Tint", self.tint_var, -100, 100, 0.0),
                ("Exposure (EV)", self.exposure_var, -3.0, 3.0, 0.0),
                ("Contrast", self.contrast_var, 0.2, 2.0, 1.0),
                ("Shadows", self.shadows_var, 0, 100, 0.0),
                ("Midtones", self.midtones_var, 0.2, 5.0, 1.0),
                ("Saturation", self.saturation_var, 0.0, 2.0, 1.0),
            )
        ):
            self._create_slider(basic.content_frame, label, variable, start, end, default, row=row)

        hsl = CollapsibleFrame(parent, "HSL Selective Color", is_open=False)
        hsl.pack(fill="x", expand=True, pady=(0, 8))
        ttk.Label(hsl.content_frame, text="Target Color", style="Card.TLabel").grid(
            row=0, column=0, padx=(0, 4), sticky="w"
        )
        hsl_color_cb = ttk.Combobox(
            hsl.content_frame,
            textvariable=self.hsl_color_var,
            values=["Red", "Orange", "Yellow", "Green", "Aqua/Blue", "Purple/Magenta"],
            state="readonly",
            width=16,
        )
        hsl_color_cb.grid(row=0, column=1, columnspan=2, sticky="ew", padx=(0, 8), pady=4)
        hsl_color_cb.bind("<<ComboboxSelected>>", lambda _: self._queue_preview())
        self._create_slider(hsl.content_frame, "HSL Hue", self.hsl_hue_var, -180.0, 180.0, 0.0, row=1)
        self._create_slider(hsl.content_frame, "HSL Saturation", self.hsl_sat_var, -1.0, 1.0, 0.0, row=2)
        self._create_slider(hsl.content_frame, "HSL Luminance", self.hsl_lum_var, -1.0, 1.0, 0.0, row=3)

        split = CollapsibleFrame(parent, "Split Toning", is_open=False)
        split.pack(fill="x", expand=True, pady=(0, 8))
        self._make_split_combo(
            split.content_frame,
            "Highlight Tint",
            self.split_highlight_var,
            ["None", "Golden", "Blue", "Green", "Magenta"],
            0,
            "highlight_cb",
        )
        self._make_split_combo(
            split.content_frame,
            "Shadow Tint",
            self.split_shadow_var,
            ["None", "Teal", "Warm", "Green", "Purple"],
            1,
            "shadow_cb",
        )
        self._create_slider(
            split.content_frame,
            "Split Strength",
            self.split_strength_var,
            0.0,
            1.0,
            0.5,
            row=2,
            attr_prefix="split_strength",
        )

        detail = CollapsibleFrame(parent, "Detail & Denoise", is_open=False)
        detail.pack(fill="x", expand=True, pady=(0, 8))
        self._create_slider(detail.content_frame, "Sharpness", self.sharpness_var, 0.0, 3.0, 1.0, row=0)
        self._create_slider(detail.content_frame, "Denoise", self.denoise_var, 0.0, 1.0, 0.0, row=1)
        self._create_slider(detail.content_frame, "Dehaze", self.dehaze_var, 0.0, 1.0, 0.0, row=2)
        self._create_slider(
            detail.content_frame, "Vignette", self.vignette_var, -1.0, 1.0, 0.0, row=3, attr_prefix="vignette"
        )

    def _make_split_combo(self, parent, label, variable, values, row, attr):
        ttk.Label(parent, text=label, style="Card.TLabel").grid(row=row, column=0, padx=(0, 4), sticky="w")
        combo = ttk.Combobox(parent, textvariable=variable, values=values, state="readonly", width=16)
        combo.grid(row=row, column=1, columnspan=2, sticky="ew", padx=(0, 8), pady=4)
        combo.bind("<<ComboboxSelected>>", lambda _: self._on_split_toning_change())
        setattr(self, attr, combo)

    def _update_split_toning_ui_state(self):
        self._set_slider_enabled(
            "split_strength", self.split_highlight_var.get() != "None" or self.split_shadow_var.get() != "None"
        )

    def _on_split_toning_change(self):
        self._update_split_toning_ui_state()
        self._queue_preview()
