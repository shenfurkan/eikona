"""ttk styles for the Material 3 dark theme."""

from tkinter import ttk

from PIL import Image, ImageDraw, ImageTk

from .tokens import (
    COLOR_ON_PRIMARY,
    COLOR_ON_SURFACE,
    COLOR_ON_SURFACE_VARIANT,
    COLOR_OUTLINE,
    COLOR_OUTLINE_VARIANT,
    COLOR_PRIMARY,
    COLOR_PRIMARY_CONTAINER,
    COLOR_PRIMARY_HOVER,
    COLOR_SURFACE,
    COLOR_SURFACE_CONTAINER_HIGH,
    COLOR_SURFACE_CONTAINER_HIGHEST,
    COLOR_SURFACE_CONTAINER_LOW,
)
from .typography import font_tokens

# Keep references so Tk images created for ttk elements are not garbage-collected.
_ELEMENT_IMAGES = {}


def _switch_image(selected: bool, disabled: bool) -> Image.Image:
    """Render an antialiased M3 switch track and thumb."""
    scale = 4
    width, height = 40, 22
    image = Image.new("RGBA", (width * scale, height * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    if disabled:
        track, thumb = COLOR_SURFACE_CONTAINER_HIGH, "#5C606B"
    elif selected:
        track, thumb = COLOR_PRIMARY, COLOR_ON_PRIMARY
    else:
        track, thumb = COLOR_SURFACE_CONTAINER_HIGHEST, COLOR_ON_SURFACE_VARIANT
    draw.rounded_rectangle([0, 0, width * scale - 1, height * scale - 1], radius=height * scale // 2, fill=track)
    thumb_radius = (height - 6) // 2
    center_x = (width - 3 - thumb_radius) if selected else (3 + thumb_radius)
    center_y = height // 2
    draw.ellipse(
        [
            (center_x - thumb_radius) * scale,
            (center_y - thumb_radius) * scale,
            (center_x + thumb_radius) * scale,
            (center_y + thumb_radius) * scale,
        ],
        fill=thumb,
    )
    return image.resize((width, height), Image.Resampling.LANCZOS)


def _chevron_image(color: str, size: int = 14) -> Image.Image:
    """Render a small dropdown chevron with a transparent background."""
    scale = 4
    image = Image.new("RGBA", (size * scale, size * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.line(
        [(4 * scale, 5 * scale), (7 * scale, 8 * scale), (10 * scale, 5 * scale)],
        fill=color,
        width=2 * scale,
        joint="curve",
    )
    return image.resize((size, size), Image.Resampling.LANCZOS)


def _photo(image: Image.Image, root, key: str):
    photo = ImageTk.PhotoImage(image, master=root)
    _ELEMENT_IMAGES[key] = photo
    return photo


def _install_switch(style, root):
    if "M3Switch.indicator" in style.element_names():
        return
    style.element_create(
        "M3Switch.indicator",
        "image",
        _photo(_switch_image(False, False), root, "switch-off"),
        ("selected", _photo(_switch_image(True, False), root, "switch-on")),
        ("disabled", _photo(_switch_image(False, True), root, "switch-off-disabled")),
        ("selected", "disabled", _photo(_switch_image(True, True), root, "switch-on-disabled")),
        sticky="",
    )
    style.layout(
        "M3Switch.TCheckbutton",
        [
            (
                "Checkbutton.padding",
                {
                    "sticky": "nswe",
                    "children": [
                        ("M3Switch.indicator", {"side": "left", "sticky": ""}),
                        (
                            "Checkbutton.focus",
                            {
                                "side": "left",
                                "sticky": "w",
                                "children": [("Checkbutton.label", {"sticky": "nswe"})],
                            },
                        ),
                    ],
                },
            )
        ],
    )


def _install_combobox(style, root):
    if "M3.combobox.downarrow" in style.element_names():
        return
    style.element_create(
        "M3.combobox.downarrow",
        "image",
        _photo(_chevron_image(COLOR_ON_SURFACE_VARIANT), root, "combobox-arrow"),
        sticky="",
    )
    style.layout(
        "TCombobox",
        [
            (
                "Combobox.field",
                {
                    "sticky": "nswe",
                    "children": [
                        ("M3.combobox.downarrow", {"side": "right", "sticky": "ns"}),
                        (
                            "Combobox.padding",
                            {
                                "expand": "1",
                                "sticky": "nswe",
                                "children": [("Combobox.textarea", {"sticky": "nswe"})],
                            },
                        ),
                    ],
                },
            )
        ],
    )


def _install_scrollbars(style):
    for orientation in ("Vertical", "Horizontal"):
        axis = "nswe"
        style.layout(
            f"M3.{orientation}.TScrollbar",
            [
                (
                    f"{orientation}.Scrollbar.trough",
                    {
                        "sticky": axis,
                        "children": [
                            (f"{orientation}.Scrollbar.thumb", {"expand": "1", "sticky": axis}),
                        ],
                    },
                )
            ],
        )
        style.configure(
            f"M3.{orientation}.TScrollbar",
            background=COLOR_SURFACE_CONTAINER_HIGHEST,
            troughcolor=COLOR_SURFACE,
            bordercolor=COLOR_SURFACE,
            lightcolor=COLOR_SURFACE_CONTAINER_HIGHEST,
            darkcolor=COLOR_SURFACE_CONTAINER_HIGHEST,
            gripcount=0,
            relief="flat",
            borderwidth=0,
        )
        style.map(
            f"M3.{orientation}.TScrollbar",
            background=[("active", COLOR_PRIMARY)],
        )


def _install_segmented(style):
    style.layout(
        "M3Segmented.TRadiobutton",
        [
            (
                "Radiobutton.padding",
                {
                    "sticky": "nswe",
                    "children": [("Radiobutton.label", {"sticky": "nswe"})],
                },
            )
        ],
    )


def apply_m3_styles(style=None, root=None):
    """Apply Eikona's M3 styles and return the configured style object.

    ttk style configuration is idempotent, so applications may safely call
    this after creating a root or when rebuilding a view.
    """
    style = style or ttk.Style()
    fonts = font_tokens(root)
    style.configure(".", background=COLOR_SURFACE, foreground=COLOR_ON_SURFACE, font=fonts["body"])
    style.configure("TFrame", background=COLOR_SURFACE)
    style.configure("TLabel", background=COLOR_SURFACE, foreground=COLOR_ON_SURFACE)
    style.configure("Surface.TFrame", background=COLOR_SURFACE)
    style.configure("Toolbar.TFrame", background=COLOR_SURFACE)
    style.configure("Sidebar.TFrame", background=COLOR_SURFACE)
    style.configure("Muted.TLabel", background=COLOR_SURFACE, foreground=COLOR_ON_SURFACE_VARIANT)
    style.configure(
        "Section.TLabel",
        background=COLOR_SURFACE,
        foreground=COLOR_ON_SURFACE_VARIANT,
        font=fonts["badge"],
    )
    style.configure(
        "Brand.TLabel",
        background=COLOR_SURFACE,
        foreground=COLOR_ON_SURFACE,
        font=fonts["brand"],
    )
    style.configure("Status.TLabel", background=COLOR_SURFACE, foreground=COLOR_ON_SURFACE_VARIANT)
    style.configure("Toolbar.TSeparator", background=COLOR_OUTLINE_VARIANT)

    style.configure("M3Card.TFrame", background=COLOR_SURFACE_CONTAINER_LOW)
    style.configure("M3CardHeader.TFrame", background=COLOR_SURFACE_CONTAINER_LOW)
    style.configure(
        "M3Card.TLabel",
        background=COLOR_SURFACE_CONTAINER_LOW,
        foreground=COLOR_ON_SURFACE,
        font=fonts["card_title"],
    )
    style.configure("Card.TLabel", background=COLOR_SURFACE_CONTAINER_LOW, foreground=COLOR_ON_SURFACE)
    style.configure(
        "M3Badge.TLabel",
        background=COLOR_PRIMARY_CONTAINER,
        foreground=COLOR_PRIMARY,
        font=fonts["badge"],
    )
    style.configure(
        "M3PillName.TLabel",
        background=COLOR_SURFACE_CONTAINER_LOW,
        foreground=COLOR_ON_SURFACE_VARIANT,
        font=fonts["body"],
    )
    style.configure(
        "M3PillValue.TLabel",
        background=COLOR_SURFACE_CONTAINER_HIGH,
        foreground=COLOR_ON_SURFACE,
        font=fonts["label"],
    )

    _install_segmented(style)
    style.configure(
        "M3Segmented.TRadiobutton",
        background=COLOR_SURFACE_CONTAINER_LOW,
        foreground=COLOR_ON_SURFACE_VARIANT,
        font=fonts["label"],
        padding=(14, 7),
        anchor="center",
    )
    style.map(
        "M3Segmented.TRadiobutton",
        background=[
            ("selected", COLOR_PRIMARY_CONTAINER),
            ("active", COLOR_SURFACE_CONTAINER_HIGH),
        ],
        foreground=[("selected", COLOR_PRIMARY), ("disabled", COLOR_ON_SURFACE_VARIANT)],
    )

    style.configure(
        "M3Switch.TCheckbutton",
        background=COLOR_SURFACE_CONTAINER_LOW,
        foreground=COLOR_ON_SURFACE,
        font=fonts["body"],
        padding=(0, 4),
    )
    style.map(
        "M3Switch.TCheckbutton",
        foreground=[("selected", COLOR_PRIMARY), ("disabled", COLOR_ON_SURFACE_VARIANT)],
    )

    style.configure(
        "TCombobox",
        fieldbackground=COLOR_SURFACE_CONTAINER_HIGH,
        background=COLOR_SURFACE_CONTAINER_HIGH,
        foreground=COLOR_ON_SURFACE,
        arrowcolor=COLOR_ON_SURFACE_VARIANT,
        bordercolor=COLOR_OUTLINE,
        lightcolor=COLOR_SURFACE_CONTAINER_HIGH,
        darkcolor=COLOR_SURFACE_CONTAINER_HIGH,
        selectbackground=COLOR_PRIMARY_CONTAINER,
        selectforeground=COLOR_PRIMARY,
        font=fonts["body"],
        padding=(10, 6),
    )
    style.map(
        "TCombobox",
        fieldbackground=[
            ("disabled", COLOR_SURFACE_CONTAINER_LOW),
            ("readonly", COLOR_SURFACE_CONTAINER_HIGH),
        ],
        foreground=[("disabled", COLOR_ON_SURFACE_VARIANT), ("readonly", COLOR_ON_SURFACE)],
        background=[
            ("disabled", COLOR_SURFACE_CONTAINER_LOW),
            ("active", COLOR_SURFACE_CONTAINER_HIGHEST),
            ("readonly", COLOR_SURFACE_CONTAINER_HIGH),
        ],
        bordercolor=[("focus", COLOR_PRIMARY), ("active", COLOR_OUTLINE)],
    )

    style.configure(
        "TButton",
        background=COLOR_SURFACE_CONTAINER_HIGH,
        foreground=COLOR_ON_SURFACE,
        bordercolor=COLOR_SURFACE_CONTAINER_HIGH,
        lightcolor=COLOR_SURFACE_CONTAINER_HIGH,
        darkcolor=COLOR_SURFACE_CONTAINER_HIGH,
        focuscolor=COLOR_SURFACE_CONTAINER_HIGH,
        relief="flat",
        borderwidth=0,
        font=fonts["label"],
        padding=(14, 7),
    )
    style.map(
        "TButton",
        background=[
            ("disabled", COLOR_SURFACE_CONTAINER_LOW),
            ("pressed", COLOR_SURFACE_CONTAINER_HIGHEST),
            ("active", COLOR_SURFACE_CONTAINER_HIGHEST),
        ],
        foreground=[("disabled", COLOR_ON_SURFACE_VARIANT)],
        bordercolor=[
            ("disabled", COLOR_SURFACE_CONTAINER_LOW),
            ("active", COLOR_SURFACE_CONTAINER_HIGHEST),
        ],
        lightcolor=[("active", COLOR_SURFACE_CONTAINER_HIGHEST)],
        darkcolor=[("active", COLOR_SURFACE_CONTAINER_HIGHEST)],
    )
    style.configure(
        "Accent.TButton",
        background=COLOR_PRIMARY,
        foreground=COLOR_ON_PRIMARY,
        bordercolor=COLOR_PRIMARY,
        lightcolor=COLOR_PRIMARY,
        darkcolor=COLOR_PRIMARY,
        focuscolor=COLOR_PRIMARY,
        font=(fonts["body"][0], 11, "bold"),
        padding=(18, 7),
    )
    style.map(
        "Accent.TButton",
        background=[
            ("disabled", COLOR_PRIMARY_CONTAINER),
            ("pressed", COLOR_PRIMARY),
            ("active", COLOR_PRIMARY_HOVER),
        ],
        foreground=[("disabled", COLOR_ON_SURFACE_VARIANT)],
        bordercolor=[
            ("disabled", COLOR_PRIMARY_CONTAINER),
            ("active", COLOR_PRIMARY_HOVER),
        ],
        lightcolor=[("active", COLOR_PRIMARY_HOVER)],
        darkcolor=[("active", COLOR_PRIMARY_HOVER)],
    )

    style.configure("TCheckbutton", background=COLOR_SURFACE_CONTAINER_LOW, foreground=COLOR_ON_SURFACE)
    style.configure(
        "TLabelframe",
        background=COLOR_SURFACE_CONTAINER_LOW,
        foreground=COLOR_ON_SURFACE,
        bordercolor=COLOR_OUTLINE,
    )
    style.configure(
        "TLabelframe.Label",
        background=COLOR_SURFACE_CONTAINER_LOW,
        foreground=COLOR_PRIMARY,
        font=(fonts["body"][0], 10, "bold"),
    )
    style.configure(
        "Horizontal.TProgressbar",
        background=COLOR_PRIMARY,
        troughcolor=COLOR_SURFACE_CONTAINER_HIGH,
        bordercolor=COLOR_SURFACE_CONTAINER_HIGH,
        lightcolor=COLOR_PRIMARY,
        darkcolor=COLOR_PRIMARY,
        borderwidth=0,
    )

    if root is not None:
        _install_switch(style, root)
        _install_combobox(style, root)
        root.option_add("*TCombobox*Listbox.background", COLOR_SURFACE_CONTAINER_HIGH)
        root.option_add("*TCombobox*Listbox.foreground", COLOR_ON_SURFACE)
        root.option_add("*TCombobox*Listbox.selectBackground", COLOR_PRIMARY_CONTAINER)
        root.option_add("*TCombobox*Listbox.selectForeground", COLOR_PRIMARY)
        root.option_add("*TCombobox*Listbox.font", fonts["body"])
    _install_scrollbars(style)
    return style
