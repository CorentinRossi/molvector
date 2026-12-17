#!/usr/bin/env bash
# Wrap dist/Molvector/ (pyinstaller output) into a single AppImage.
#
#   packaging/linux/build_appimage.sh <output.AppImage>
#
# Build on the oldest distro you want to support (glibc is not bundled):
# an AppImage built on Ubuntu 22.04 runs on 22.04 and anything newer.
set -euo pipefail

OUT="${1:?usage: build_appimage.sh <output.AppImage>}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ARCH="$(uname -m)"
[ -d dist/Molvector ] || { echo "dist/Molvector not found: run pyinstaller first" >&2; exit 1; }

APPDIR="build/Molvector.AppDir"
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/share/applications" "$APPDIR/usr/share/icons/hicolor/256x256/apps"
cp -a dist/Molvector "$APPDIR/Molvector"
cp "$HERE/molvector.desktop" "$APPDIR/molvector.desktop"
cp "$HERE/molvector.desktop" "$APPDIR/usr/share/applications/"
cp build/icons/molvector.png "$APPDIR/molvector.png"
cp build/icons/molvector.png "$APPDIR/usr/share/icons/hicolor/256x256/apps/"
ln -sf molvector.png "$APPDIR/.DirIcon"
cat > "$APPDIR/AppRun" <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/Molvector/Molvector" "$@"
EOF
chmod +x "$APPDIR/AppRun"

TOOL="build/appimagetool-$ARCH.AppImage"
if [ ! -x "$TOOL" ]; then
    curl -fsSL -o "$TOOL" \
        "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-$ARCH.AppImage"
    chmod +x "$TOOL"
fi
# --appimage-extract-and-run: works where FUSE is unavailable (CI containers)
ARCH="$ARCH" "$TOOL" --appimage-extract-and-run "$APPDIR" "$OUT"
echo "Created $OUT"
