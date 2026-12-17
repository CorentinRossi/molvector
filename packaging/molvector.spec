# PyInstaller spec for Molvector — one file for Windows, macOS and Linux.
#
#   python packaging/make_icons.py
#   pyinstaller packaging/molvector.spec --noconfirm
#
# Output (one-folder build, starts fast and trips antivirus less than --onefile):
#   Windows / Linux   dist/Molvector/Molvector[.exe]
#   macOS             dist/Molvector.app
#
# molvector must be installed in the build environment (`pip install .[...]`),
# so its version metadata can be bundled.  Optional extras (rdkit,
# openbabel-wheel, matplotlib) are bundled when installed, skipped otherwise.
import os
import sys
import importlib.util

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

ROOT = os.path.dirname(SPECPATH)
ICONS = os.path.join(ROOT, "build", "icons")
IS_MAC = sys.platform == "darwin"
IS_WIN = sys.platform == "win32"


def installed(pkg):
    return importlib.util.find_spec(pkg) is not None


# __version__ comes from importlib.metadata
datas = copy_metadata("molvector")
datas += collect_data_files("molvector")          # assets/, catalog/, test_files/
datas += collect_data_files("mol_strudel")
datas += collect_data_files("cclib")
hiddenimports = ["molvector.gui"]
hiddenimports += collect_submodules("cclib.parser") + collect_submodules("cclib.io")
hiddenimports += collect_submodules("mol_strudel")

if installed("openbabel"):
    # openbabel-wheel finds its format/force-field plugins and data files
    # (UFF.prm, ...) next to its __init__.py: openbabel/{lib,share,bin}.
    # Copy those trees verbatim so the relative paths and the plugins' links
    # to libopenbabel stay as the wheel built them.
    ob_dir = os.path.dirname(importlib.util.find_spec("openbabel").origin)
    for sub in ("lib", "share", "bin"):
        tree = os.path.join(ob_dir, sub)
        if os.path.isdir(tree):
            for dirpath, _dirs, files in os.walk(tree):
                rel = os.path.relpath(dirpath, ob_dir)
                for f in files:
                    datas.append((os.path.join(dirpath, f), os.path.join("openbabel", rel)))
    hiddenimports += ["openbabel.openbabel", "openbabel.pybel"]

if installed("matplotlib"):
    hiddenimports += ["matplotlib.backends.backend_qtagg"]

excludes = [
    "tkinter", "_tkinter", "PyQt5", "PySide2", "PySide6",
    "IPython", "jupyter", "notebook", "pytest",
    # cclib bridges Molvector never uses (see native_guard: cclib block list)
    "pyscf", "ase", "Bio", "iodata", "psi4", "PyQuante",
    # matplotlib backends other than QtAgg
    "matplotlib.backends.backend_tkagg", "matplotlib.backends.backend_gtk3agg",
    "matplotlib.backends.backend_wxagg", "matplotlib.backends.backend_webagg",
]

a = Analysis(
    [os.path.join(SPECPATH, "molvector_launcher.py")],
    pathex=[ROOT],
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

if IS_WIN:
    icon = os.path.join(ICONS, "molvector.ico")
elif IS_MAC:
    icon = os.path.join(ICONS, "molvector.icns")
else:
    icon = None

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Molvector",
    console=False,               # GUI app: no terminal window on Windows
    icon=icon,
    upx=False,                   # UPX-packed Qt DLLs break and alarm antivirus
    argv_emulation=False,
    # macOS signing is done afterwards by packaging/macos/build_dmg.sh: it must
    # also cover OpenBabel's plugins, which are bundled as data files.
)

coll = COLLECT(exe, a.binaries, a.datas, name="Molvector", upx=False)

if IS_MAC:
    from importlib.metadata import version
    app = BUNDLE(
        coll,
        name="Molvector.app",
        icon=icon,
        bundle_identifier="io.github.corentinrossi.molvector",
        version=version("molvector"),
        info_plist={
            "CFBundleName": "Molvector",
            "CFBundleDisplayName": "Molvector",
            "NSHighResolutionCapable": True,
            "NSRequiresAquaSystemAppearance": False,   # follow dark mode
            "LSMinimumSystemVersion": "11.0",
            "CFBundleDocumentTypes": [{
                "CFBundleTypeName": "Molecule file",
                "CFBundleTypeRole": "Viewer",
                "LSHandlerRank": "Alternate",
                "CFBundleTypeExtensions": ["xyz", "gjf", "pdb", "mol"],
            }],
        },
    )
