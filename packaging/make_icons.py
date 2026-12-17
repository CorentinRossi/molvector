"""Make the app icons the installers need from the 1024 px PNG in molvector/assets.

    python packaging/make_icons.py      ->  build/icons/molvector.{ico,icns,png}

Generated at build time so no binary icon files live in the repository.
Needs Pillow (installed with matplotlib, or `pip install pillow`).
"""
import os

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "molvector", "assets", "molvector_macos.png")
OUT = os.path.join(ROOT, "build", "icons")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    img = Image.open(SRC).convert("RGBA")
    side = max(img.size)
    if img.size != (side, side):  # pad to a square, centred
        square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        square.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
        img = square

    img.save(os.path.join(OUT, "molvector.ico"),
             sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    img.resize((1024, 1024), Image.LANCZOS).save(os.path.join(OUT, "molvector.icns"))
    img.resize((256, 256), Image.LANCZOS).save(os.path.join(OUT, "molvector.png"))
    print("icons written to", OUT)


if __name__ == "__main__":
    main()
