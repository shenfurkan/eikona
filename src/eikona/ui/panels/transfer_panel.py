import logging
import tkinter as tk
from tkinter import ttk

from eikona.ui.components import CollapsibleFrame, M3Switch
from eikona.ui.theme.tokens import COLOR_ON_SURFACE, COLOR_ON_SURFACE_VARIANT

logger = logging.getLogger(__name__)


class TransferPanelMixin:
    def _build_transfer_panel(self, parent):
        panel = CollapsibleFrame(parent, "Color Transfer Settings", is_open=True)
        panel.pack(fill="x", expand=True, pady=(0, 8))
        ttk.Label(panel.content_frame, text="Method", style="Card.TLabel").grid(
            row=0, column=0, padx=(0, 4), sticky="w"
        )
        self.method_cb = ttk.Combobox(
            panel.content_frame,
            textvariable=self.method_var,
            values=["Global (Reinhard)", "3D Covariance (OT)", "Histogram Match", "Local (K-Means ML)"],
            state="readonly",
            width=16,
        )
        self.method_cb.grid(row=0, column=1, columnspan=2, sticky="ew", padx=(0, 8), pady=4)
        self.method_cb.bind("<<ComboboxSelected>>", lambda _: self._on_method_change())
        self.k_scale = self._create_slider(
            panel.content_frame, "Clusters (K)", self.k_clusters_var, 2, 10, 5, row=1, attr_prefix="k"
        )
        self._create_slider(panel.content_frame, "Strength", self.strength_var, 0.0, 1.0, 1.0, row=2)
        self._create_slider(panel.content_frame, "Neutral Protect", self.neutral_protect_var, 0.0, 1.0, 0.0, row=3)
        self.live_var = tk.BooleanVar(value=True)
        self.live_preview_switch = M3Switch(panel.content_frame, text="Live Preview", variable=self.live_var)
        self.live_preview_switch.grid(row=4, column=0, columnspan=3, sticky="w", pady=(4, 0))

    def _on_method_change(self):
        logger.debug("Transfer method: %s", self.method_var.get())
        enabled = self.method_var.get() == "Local (K-Means ML)"
        self.k_scale.configure(state="normal" if enabled else "disabled")
        color = COLOR_ON_SURFACE if enabled else COLOR_ON_SURFACE_VARIANT
        self.k_lbl_name.configure(foreground=color)
        self.k_lbl_val.configure(foreground=color)
        self._queue_preview()
