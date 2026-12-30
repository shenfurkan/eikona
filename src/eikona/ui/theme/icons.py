"""Small cached Pillow icon renderer that does not require Material font assets."""

from functools import lru_cache

from PIL import Image, ImageDraw, ImageTk

from .tokens import COLOR_ON_SURFACE_VARIANT


@lru_cache(maxsize=128)
def render_icon(name, size=18, color=COLOR_ON_SURFACE_VARIANT):
    """Return a transparent Pillow icon for a Material-symbol name.

    The geometric fallback is deliberately used when no Material Symbols font
    is bundled, keeping the component library usable on every supported host.
    """
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    width = max(1, size // 9)
    margin = max(2, size // 5)
    center = size // 2

    if name in {"expand_more", "chevron_down"}:
        draw.line((margin, center - 2, center, center + 2, size - margin, center - 2), fill=color, width=width)
    elif name in {"chevron_right", "expand_less"}:
        draw.line((center - 2, margin, center + 2, center, center - 2, size - margin), fill=color, width=width)
    elif name == "add_photo_alternate":
        draw.rectangle((margin, margin, size - margin, size - margin), outline=color, width=width)
        draw.line(
            (margin + 2, size - margin - 2, center - 1, center + 1, size - margin - 2, size - margin - 4),
            fill=color,
            width=width,
        )
        draw.line((center, margin + 1, center, center - 2), fill=color, width=width)
        draw.line((center - 2, center - 5, center + 2, center - 5), fill=color, width=width)
    elif name in {"single", "crop_free"}:
        draw.rectangle((margin, margin, size - margin, size - margin), outline=color, width=width)
    elif name in {"split", "compare"}:
        draw.rectangle((margin, margin, size - margin, size - margin), outline=color, width=width)
        draw.line((center, margin, center, size - margin), fill=color, width=width)
    elif name in {"restart_alt", "undo", "redo"}:
        draw.arc((margin, margin, size - margin, size - margin), 35, 305, fill=color, width=width)
        if name == "redo":
            draw.polygon(
                (size - margin, center, size - margin - 4, center - 3, size - margin - 4, center + 3), fill=color
            )
        else:
            draw.polygon((margin, center, margin + 4, center - 3, margin + 4, center + 3), fill=color)
    else:
        draw.ellipse((margin, margin, size - margin, size - margin), outline=color, width=width)
        draw.line((center, margin + 3, center, size - margin - 3), fill=color, width=width)
        draw.line((margin + 3, center, size - margin - 3, center), fill=color, width=width)
    return image


class MaterialIconEngine:
    """Create Tk images from cached Pillow icon rasters."""

    def __init__(self):
        self._photos = {}

    def get(self, name, size=18, color=COLOR_ON_SURFACE_VARIANT, master=None):
        root = master.winfo_toplevel() if master is not None else None
        key = (name, size, color, id(root))
        if key not in self._photos:
            self._photos[key] = ImageTk.PhotoImage(render_icon(name, size, color), master=master)
        return self._photos[key]


icons = MaterialIconEngine()


def get_icon(name, size=18, color=COLOR_ON_SURFACE_VARIANT, master=None):
    """Return a cached Tk image; geometric rendering is the font-free fallback."""
    return icons.get(name, size, color, master)
