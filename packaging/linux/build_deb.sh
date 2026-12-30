#!/usr/bin/env bash
# Build an installable .deb from the PyInstaller onedir bundle in dist/eikona.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUNDLE_DIR="${1:-$ROOT/dist/eikona}"
OUT_DIR="${2:-$ROOT/dist}"
VERSION="${VERSION:?VERSION is required}"
ARCH="${ARCH:-amd64}"
MAINTAINER="${MAINTAINER:-Eikona <eikona@users.noreply.github.com>}"
PYTHON="${PYTHON:-python3}"

if [ ! -x "$BUNDLE_DIR/eikona" ]; then
    echo "Missing PyInstaller bundle: $BUNDLE_DIR/eikona" >&2
    exit 1
fi

PKG_ROOT="$(mktemp -d)"
trap 'rm -rf "$PKG_ROOT"' EXIT

mkdir -p \
    "$PKG_ROOT/DEBIAN" \
    "$PKG_ROOT/opt/eikona" \
    "$PKG_ROOT/usr/bin" \
    "$PKG_ROOT/usr/share/applications" \
    "$PKG_ROOT/usr/share/icons/hicolor/256x256/apps"

cp -a "$BUNDLE_DIR/." "$PKG_ROOT/opt/eikona/"
ln -s /opt/eikona/eikona "$PKG_ROOT/usr/bin/eikona"

"$PYTHON" - "$ROOT/src/eikona/assets/logo.png" \
    "$PKG_ROOT/usr/share/icons/hicolor/256x256/apps/eikona.png" <<'PY'
import sys
from PIL import Image

image = Image.open(sys.argv[1]).convert("RGBA")
image.thumbnail((256, 256), Image.Resampling.LANCZOS)
image.save(sys.argv[2])
PY

cat > "$PKG_ROOT/usr/share/applications/eikona.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Eikona
Comment=Physics-Based Aesthetics Engine
Exec=/usr/bin/eikona %f
Icon=eikona
Terminal=false
Categories=Graphics;Photography;
StartupWMClass=Eikona
EOF

INSTALLED_KB="$(du -sk "$PKG_ROOT/usr" | cut -f1)"
cat > "$PKG_ROOT/DEBIAN/control" <<EOF
Package: eikona
Version: $VERSION
Section: graphics
Priority: optional
Architecture: $ARCH
Installed-Size: $INSTALLED_KB
Depends: libc6, libx11-6, libxft2, libfontconfig1, libfreetype6, libglib2.0-0, libgl1, libsm6, libice6, libxext6, libxrender1
Maintainer: $MAINTAINER
Description: Physics-based color transfer and cinematic filter editor
 Eikona is a desktop photo editor for color transfer, masks, film looks,
 and aesthetic filters.
EOF

mkdir -p "$OUT_DIR"
deb_path="$OUT_DIR/eikona_${VERSION}_${ARCH}.deb"
dpkg-deb --build --root-owner-group "$PKG_ROOT" "$deb_path"
echo "Built $deb_path"
