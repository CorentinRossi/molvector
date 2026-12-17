#!/usr/bin/env bash
# Sign (optional), package and notarize (optional) dist/Molvector.app as a DMG.
#
#   packaging/macos/build_dmg.sh <output.dmg>
#
# Unsigned unless MACOS_SIGN_IDENTITY is set, e.g.
#   MACOS_SIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)"
# Notarized as well when these are set too (App Store Connect API key):
#   NOTARY_KEY_PATH  NOTARY_KEY_ID  NOTARY_ISSUER_ID
set -euo pipefail

OUT="${1:?usage: build_dmg.sh <output.dmg>}"
HERE="$(cd "$(dirname "$0")" && pwd)"
APP="dist/Molvector.app"
ENT="$HERE/entitlements.plist"

[ -d "$APP" ] || { echo "$APP not found: run pyinstaller first" >&2; exit 1; }

if [ -n "${MACOS_SIGN_IDENTITY:-}" ]; then
    echo "Signing with: $MACOS_SIGN_IDENTITY"
    sign() { codesign --force --timestamp --options runtime --entitlements "$ENT" \
                      --sign "$MACOS_SIGN_IDENTITY" "$@"; }
    # Inside-out: every Mach-O file first (including OpenBabel's plugins,
    # bundled as data), then the main executable, then the bundle.
    find "$APP/Contents" -type f ! -path "*/MacOS/Molvector" -print0 |
        while IFS= read -r -d '' f; do
            if file -b "$f" | grep -q "Mach-O"; then sign "$f"; fi
        done
    sign "$APP/Contents/MacOS/Molvector"
    sign "$APP"
    codesign --verify --deep --strict --verbose=2 "$APP"
else
    echo "MACOS_SIGN_IDENTITY not set: building an UNSIGNED dmg"
fi

STAGE="$(mktemp -d)"
cp -R "$APP" "$STAGE/"
ln -s /Applications "$STAGE/Applications"
rm -f "$OUT"
hdiutil create -volname "Molvector" -srcfolder "$STAGE" -fs HFS+ -format UDZO -ov "$OUT"
rm -rf "$STAGE"

if [ -n "${MACOS_SIGN_IDENTITY:-}" ]; then
    codesign --force --timestamp --sign "$MACOS_SIGN_IDENTITY" "$OUT"
fi

if [ -n "${MACOS_SIGN_IDENTITY:-}" ] && [ -n "${NOTARY_KEY_PATH:-}" ]; then
    echo "Notarizing (takes a few minutes)..."
    xcrun notarytool submit "$OUT" --wait \
        --key "$NOTARY_KEY_PATH" --key-id "$NOTARY_KEY_ID" --issuer "$NOTARY_ISSUER_ID"
    xcrun stapler staple "$OUT"
fi

echo "Created $OUT"
