import logging
import os
import threading
from tkinter import filedialog, messagebox, ttk

from eikona.core.transfer.optimal_transport import PALETTES as OT_PALETTES
from eikona.image_processing import parse_cube_file
from eikona.ui.components import CollapsibleFrame
from eikona.ui.theme.tokens import (
    COLOR_ON_SURFACE,
    COLOR_ON_SURFACE_VARIANT,
    COLOR_OUTLINE,
    COLOR_SURFACE_CONTAINER,
    COLOR_SURFACE_DIM,
)

logger = logging.getLogger(__name__)


class EffectsPanelMixin:
    def _build_effects_panels(self, parent):
        cinema = CollapsibleFrame(parent, "Cinematic Settings", is_open=False)
        cinema.pack(fill="x", expand=True, pady=(0, 8))
        self._make_combo(
            cinema.content_frame,
            "Look Type",
            self.preset_var,
            ["None", "Teal & Orange", "Vintage Matte", "Bleach Bypass"],
            0,
            "preset_cb",
            self._on_preset_change,
        )
        self._create_slider(
            cinema.content_frame,
            "Look Strength",
            self.preset_strength_var,
            0.0,
            1.0,
            1.0,
            row=1,
            attr_prefix="preset_strength",
        )
        self._create_slider(cinema.content_frame, "Film Grain", self.grain_var, 0.0, 1.0, 0.0, row=2)
        self._create_slider(cinema.content_frame, "Halation", self.halation_var, 0.0, 1.0, 0.0, row=3)
        self._make_combo(
            cinema.content_frame,
            "3D LUT",
            self.lut_var,
            ["None", "Warm Amber (Built-in)", "Cool Teal (Built-in)", "Contrast B&W (Built-in)", "Load Custom LUT..."],
            4,
            "lut_cb",
            self._on_lut_change,
        )
        self._create_slider(
            cinema.content_frame,
            "LUT Strength",
            self.lut_strength_var,
            0.0,
            1.0,
            1.0,
            row=5,
            attr_prefix="lut_strength",
        )

        aesthetic = CollapsibleFrame(parent, "Aesthetic Filters", is_open=False)
        aesthetic.pack(fill="x", expand=True, pady=(0, 8))
        self._make_combo(
            aesthetic.content_frame,
            "Filter Type",
            self.aesthetic_var,
            [
                "None",
                "Bayer Dithering",
                "Floyd-Steinberg Dither",
                "Halftone Dots",
                "Scanlines",
                "Pixel Sorting",
                "Threshold",
                "Risograph Baskı (Riso)",
                "Xerox Fotokopi",
                "Deep Fried Meme",
                "CRT Tüplü Ekran",
                "Y2K Estetiği",
                "Glitch Art (Data Bending)",
                "Acid Graphics (Neon Map)",
                "Filmic Haze (Golden Smog)",
                "Noir Push (Gritty B&W)",
                "Cobalt Cream Print",
                "Orton Effect (Dreamy)",
                "Analog Light Leaks",
                "Dust & Scratches",
                "Retro Date Stamp",
                "Newspaper Print (Gazette)",
                "Red City NY (Selective Red)",
                "Red Neon Night (Infrared)",
                "Blue Hour Towers (NYC)",
                "Fujifilm Film Sim (Chrome)",
                "90s Analog Print (Kodak)",
                "Clarity",
                "Vibrance",
                "Solarize",
                "Posterize",
                "Duotone",
                "Kodak Portra 400",
                "Kodak Gold 200",
                "Velvet Matte (Sensitometry)",
                "FD Dispersion (Vintage)",
                "Highlight Roll-Off",
                "Black Pro-Mist (Moffat)",
                "Fraunhofer Starburst",
                "Petzval Swirl (1840)",
                "CCD Smear (Y2K)",
                "Entropic OT Grade",
                "Shutter Drag",
            ],
            0,
            "aesthetic_cb",
            self._on_aesthetic_change,
        )
        self._create_slider(
            aesthetic.content_frame, "Amount", self.aesthetic_param_var, 0.0, 1.0, 0.5, row=1, attr_prefix="aesthetic"
        )
        self.aesthetic_palette_lbl = ttk.Label(aesthetic.content_frame, text="Color Palette", style="Card.TLabel")
        self.aesthetic_palette_lbl.grid(row=2, column=0, padx=(0, 4), sticky="w")
        self.aesthetic_palette_cb = ttk.Combobox(
            aesthetic.content_frame,
            textvariable=self.aesthetic_palette_var,
            values=[
                "RGB Split",
                "Acid Pop",
                "Cyber Cyan/Magenta",
                "Toxic Green",
                "Solar Rave",
                "Riso Pink/Teal",
                "Riso Blue/Red",
                "Riso Purple/Green",
                "Mono Chrome",
                "Nordic",
                "Old Money",
                "Film Noir",
                "Golden Hour",
            ],
            state="readonly",
            width=16,
        )
        self.aesthetic_palette_cb.grid(row=2, column=1, columnspan=2, sticky="ew", padx=(0, 8), pady=4)
        self.aesthetic_palette_cb.bind("<<ComboboxSelected>>", lambda _: self._on_palette_change())
        import tkinter as tk

        self.palette_swatch = tk.Canvas(
            aesthetic.content_frame,
            height=18,
            bg=COLOR_SURFACE_CONTAINER,
            highlightthickness=1,
            highlightbackground=COLOR_OUTLINE,
        )
        self.palette_swatch.grid(row=3, column=1, columnspan=2, sticky="ew", padx=(0, 8), pady=(0, 6))
        self.palette_swatch.bind("<Configure>", lambda _: self._draw_palette_swatch())

    def _make_combo(self, parent, label, variable, values, row, attr, command):
        ttk.Label(parent, text=label, style="Card.TLabel").grid(row=row, column=0, padx=(0, 4), sticky="w")
        combo = ttk.Combobox(parent, textvariable=variable, values=values, state="readonly", width=16)
        combo.grid(row=row, column=1, columnspan=2, sticky="ew", padx=(0, 8), pady=4)
        combo.bind("<<ComboboxSelected>>", lambda _: command())
        setattr(self, attr, combo)

    def _update_cinematic_ui_state(self):
        self._set_slider_enabled("preset_strength", self.preset_var.get() != "None")

    def _update_lut_ui_state(self):
        self._set_slider_enabled("lut_strength", self.lut_var.get() != "None")

    def _update_dependent_control_states(self):
        self._update_cinematic_ui_state()
        self._update_lut_ui_state()
        self._update_split_toning_ui_state()

    def _on_preset_change(self):
        self._update_cinematic_ui_state()
        self._queue_preview()

    def _palette_preview_colors(self, palette_name: str):
        palettes = {
            "RGB Split": ["#ff3b4f", "#35ff80", "#2bc7ff"],
            "Acid Pop": ["#0a001c", "#5c0082", "#41ff00", "#ff14be", "#00ebff", "#fff519"],
            "Cyber Cyan/Magenta": ["#000012", "#001c5c", "#00e6ff", "#ff00d2", "#fff5ff"],
            "Toxic Green": ["#000800", "#004116", "#78ff00", "#d7ff00", "#ffff55"],
            "Solar Rave": ["#190005", "#780055", "#ff4100", "#ffd200", "#2dffdc"],
            "Riso Pink/Teal": ["#ff66b2", "#008080", "#fbf9f5"],
            "Riso Blue/Red": ["#2d91ff", "#eb2d37", "#fff8eb"],
            "Riso Purple/Green": ["#8c4bd2", "#1eb95f", "#fcfaeb"],
            "Mono Chrome": ["#000000", "#55555f", "#aaaaB2", "#ffffff"],
        }
        for name, colors in OT_PALETTES.items():
            palettes[name] = [self._rgb_to_hex(color) for color in colors]
        return palettes.get(palette_name, palettes["RGB Split"])

    def _draw_palette_swatch(self):
        if not hasattr(self, "palette_swatch"):
            return
        canvas = self.palette_swatch
        canvas.delete("all")
        width, height = max(120, canvas.winfo_width()), max(12, canvas.winfo_height())
        if self.aesthetic_palette_cb.cget("state") == "disabled":
            canvas.create_rectangle(0, 0, width, height, fill=COLOR_SURFACE_DIM, outline=COLOR_OUTLINE)
            return
        colors = [self._hex_to_rgb(color) for color in self._palette_preview_colors(self.aesthetic_palette_var.get())]
        for x in range(width):
            position = (x / max(1, width - 1)) * (len(colors) - 1)
            index = min(int(position), len(colors) - 2)
            ratio = position - index
            mixed = tuple(
                int(colors[index][channel] * (1 - ratio) + colors[index + 1][channel] * ratio) for channel in range(3)
            )
            canvas.create_line(x, 0, x, height, fill=self._rgb_to_hex(mixed))

    def _hex_to_rgb(self, color: str):
        color = color.lstrip("#")
        return tuple(int(color[index : index + 2], 16) for index in (0, 2, 4))

    def _rgb_to_hex(self, color):
        return "#{:02x}{:02x}{:02x}".format(*color)

    def _on_palette_change(self):
        self._draw_palette_swatch()
        self._queue_preview()

    def _on_aesthetic_change(self):
        aesthetic, palette = self.aesthetic_var.get(), self.aesthetic_palette_var.get()
        if aesthetic == "Acid Graphics (Neon Map)" and palette == "RGB Split":
            self.aesthetic_palette_var.set("Acid Pop")
        elif aesthetic == "Risograph Baskı (Riso)" and palette in ("RGB Split", "Acid Pop"):
            self.aesthetic_palette_var.set("Riso Pink/Teal")
        elif aesthetic == "Glitch Art (Data Bending)" and self._last_aesthetic == "None":
            self.aesthetic_palette_var.set("RGB Split")
        elif aesthetic == "Entropic OT Grade" and palette not in OT_PALETTES:
            self.aesthetic_palette_var.set("Old Money")
        self._last_aesthetic = aesthetic
        self._update_aesthetic_ui_state()
        self._queue_preview()

    def _update_aesthetic_ui_state(self):
        if not hasattr(self, "aesthetic_palette_cb"):
            return
        aesthetic = self.aesthetic_var.get()
        enabled = aesthetic in {
            "Risograph Baskı (Riso)",
            "Glitch Art (Data Bending)",
            "Acid Graphics (Neon Map)",
            "Entropic OT Grade",
        }
        self.aesthetic_palette_cb.configure(state="readonly" if enabled else "disabled")
        self.aesthetic_palette_lbl.configure(foreground=COLOR_ON_SURFACE if enabled else COLOR_ON_SURFACE_VARIANT)
        self.palette_swatch.configure(bg=COLOR_SURFACE_CONTAINER if enabled else COLOR_SURFACE_DIM)
        labels = {
            "None": "Amount",
            "Bayer Dithering": "Dither Amount",
            "Floyd-Steinberg Dither": "Dither Amount",
            "Halftone Dots": "Print Amount",
            "Scanlines": "Line Amount",
            "Pixel Sorting": "Sort Amount",
            "Threshold": "Threshold Amount",
            "Risograph Baskı (Riso)": "Print Amount",
            "Xerox Fotokopi": "Copy Wear",
            "Deep Fried Meme": "Fry Amount",
            "CRT Tüplü Ekran": "Signal Wear",
            "Y2K Estetiği": "Chrome Pop",
            "Glitch Art (Data Bending)": "Glitch Amount",
            "Acid Graphics (Neon Map)": "Neon Blend",
            "Filmic Haze (Golden Smog)": "Haze Amount",
            "Noir Push (Gritty B&W)": "Push Amount",
            "Cobalt Cream Print": "Ink Amount",
            "Fujifilm Film Sim (Chrome)": "Film Strength",
            "90s Analog Print (Kodak)": "Print Strength",
            "Clarity": "Clarity Amount",
            "Vibrance": "Vibrance Amount",
            "Solarize": "Solarize Strength",
            "Posterize": "Posterize Amount",
            "Duotone": "Duotone Blend",
            "Kodak Portra 400": "Film Strength",
            "Kodak Gold 200": "Film Strength",
            "Velvet Matte (Sensitometry)": "Matte Lift",
            "FD Dispersion (Vintage)": "Dispersion",
            "Highlight Roll-Off": "Roll-Off",
            "Black Pro-Mist (Moffat)": "Diffusion",
            "Fraunhofer Starburst": "Sparkle",
            "Petzval Swirl (1840)": "Swirl",
            "CCD Smear (Y2K)": "Smear",
            "Entropic OT Grade": "Palette Mix",
            "Shutter Drag": "Trail",
        }
        active = aesthetic != "None"
        self.aesthetic_scale.configure(state="normal" if active else "disabled")
        self.aesthetic_lbl_name.configure(
            text=labels.get(aesthetic, "Amount"), foreground=COLOR_ON_SURFACE if active else COLOR_ON_SURFACE_VARIANT
        )
        self.aesthetic_lbl_val.configure(foreground=COLOR_ON_SURFACE if active else COLOR_ON_SURFACE_VARIANT)
        self._draw_palette_swatch()

    def _on_lut_change(self):
        if self.lut_var.get() == "Load Custom LUT...":
            path = filedialog.askopenfilename(
                title="Select .cube 3D LUT File", filetypes=[("Adobe CUBE LUT", "*.cube")]
            )
            if path:
                logger.info("Loading LUT: %s", path)
                self._set_status("Loading LUT...")
                self._update_lut_ui_state()
                threading.Thread(target=self._load_lut_task, args=(path,), daemon=True).start()
                return
            self.lut_var.set("None")
            self._set_status("Ready")
        self._update_lut_ui_state()
        self._queue_preview()

    def _load_lut_task(self, path: str):
        try:
            self.after(0, self._on_lut_loaded, path, *parse_cube_file(path))
        except Exception as error:
            logger.exception("LUT parse failed: %s", path)
            self.after(0, self._on_lut_load_error, path, str(error))

    def _on_lut_loaded(self, path: str, lut_size, lut_data, d_min, d_max):
        logger.info("LUT loaded: %s (size=%s)", path, lut_size)
        key = f"Custom: {os.path.basename(path)}"
        self.loaded_luts[key] = (lut_size, lut_data, d_min, d_max)
        values = list(self.lut_cb["values"])
        if key not in values:
            values.insert(-1, key)
            self.lut_cb["values"] = values
        self.lut_var.set(key)
        self._set_status(f"LUT loaded: {os.path.basename(path)}")
        self._update_lut_ui_state()
        self._queue_preview()

    def _on_lut_load_error(self, path: str, error_msg: str):
        messagebox.showerror("Error Loading LUT", f"Failed to load LUT from {os.path.basename(path)}:\n{error_msg}")
        self.lut_var.set("None")
        self._set_status("LUT load failed")
        self._update_lut_ui_state()
        self._queue_preview()
