# Building the Molvector apps

Standalone builds for people who don't use Python, made with PyInstaller.
Each platform has to be built on that platform; GitHub Actions does all of them
(`.github/workflows/release.yml`).

| Platform | File | Built on |
|---|---|---|
| Windows x64 | `Molvector-Windows-x64.exe` (installer), `-portable.zip` | `windows-latest` |
| macOS Apple Silicon | `Molvector-macOS-arm64.dmg` | `macos-15` |
| macOS Intel | `Molvector-macOS-x64.dmg` | `macos-15-intel` |
| Linux x64 | `Molvector-Linux-x86_64.AppImage` | `ubuntu-22.04` |

All builds bundle RDKit, OpenBabel and matplotlib.

## Making a release

1. Bump `version` in `pyproject.toml` and commit.
2. Tag and push:
   ```bash
   git tag v1.13.2 && git push origin v1.13.2
   ```
3. The workflow builds every platform, runs `Molvector --selftest` on each, and
   publishes a GitHub Release with the files and `SHA256SUMS.txt`.

The tag must match the version in `pyproject.toml`, or the build stops.
To build without releasing, run the workflow by hand from the Actions tab and
download the files from the run's Artifacts.

## Website download links

File names carry no version, so these links always point at the newest release:

```
https://github.com/CorentinRossi/Molvector/releases/latest/download/Molvector-Windows-x64.exe
https://github.com/CorentinRossi/Molvector/releases/latest/download/Molvector-macOS-arm64.dmg
https://github.com/CorentinRossi/Molvector/releases/latest/download/Molvector-macOS-x64.dmg
https://github.com/CorentinRossi/Molvector/releases/latest/download/Molvector-Linux-x86_64.AppImage
```

## Building locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install pyinstaller pillow ".[spectra,openbabel,chemvector]"
python packaging/make_icons.py
pyinstaller packaging/molvector.spec --noconfirm --workpath build/pyinstaller
dist/Molvector.app/Contents/MacOS/Molvector --selftest     # macOS
packaging/macos/build_dmg.sh dist/Molvector-macOS-arm64.dmg
```

On Linux, run `dist/Molvector/Molvector --selftest`, then
`packaging/linux/build_appimage.sh dist/Molvector-Linux-x86_64.AppImage`.
On Windows, install [Inno Setup 6](https://jrsoftware.org/isinfo.php) and run
`iscc /DAppVersion=1.13.1 packaging\windows\molvector.iss`.

## Code signing

Unsigned builds work, but users see warnings:

- **macOS**: Gatekeeper blocks the app ("cannot be opened" / "damaged").
  Users can right-click → Open, or run
  `xattr -dr com.apple.quarantine /Applications/Molvector.app`.
  To remove the warning, join the Apple Developer Program ($99/year), create a
  *Developer ID Application* certificate and an App Store Connect API key, and
  add the secrets listed at the top of `release.yml`. The workflow then signs
  and notarizes the DMG automatically.
- **Windows**: SmartScreen shows "Windows protected your PC" → *More info* →
  *Run anyway*. The cheapest fix is Azure Trusted Signing (about $10/month).
  It is not wired up yet.
- **Linux**: needs no signing. Users `chmod +x` the AppImage and run it.
  On very minimal systems Qt may need `libxcb-cursor0`.
