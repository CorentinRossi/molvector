"""Entry script for the frozen (PyInstaller) build; same as the `molvector` command.

`Molvector --selftest` checks the bundle instead of opening the GUI: it loads
every optional library, uses OpenBabel's data files and plugins, reads the
bundled test files, builds the main window off-screen, and exits 0 (all fine)
or 1.  The release workflow runs it on every platform before packaging.
"""
import sys


def selftest() -> int:
    import os
    if sys.stdout is None:  # windowed Windows build: no console to print to
        sys.stdout = sys.stderr = open("molvector-selftest.log", "w", encoding="utf-8")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["MOLVECTOR_CONFIG_DIR"] = os.path.join(
        __import__("tempfile").mkdtemp(prefix="molvector-selftest-"), "cfg")

    failures = []

    def check(name, fn):
        try:
            detail = fn()
            print(f"  ok    {name}" + (f": {detail}" if detail else ""))
        except Exception as exc:  # report every failure, not just the first
            failures.append(name)
            print(f"  FAIL  {name}: {exc!r}")

    import molvector
    from molvector import gui, render, chemvector

    print(f"Molvector {molvector.__version__} self-test ({sys.platform})")
    check("version metadata", lambda: None if molvector.__version__ != "unknown"
          else (_ for _ in ()).throw(RuntimeError("version unknown")))

    def openbabel():
        if not render.ensure_openbabel():
            raise RuntimeError("OpenBabel unusable: " + render.openbabel_unavailable_message())
        from openbabel import openbabel as ob
        mol, conv = ob.OBMol(), ob.OBConversion()
        if not conv.SetInFormat("smi") or not conv.ReadString(mol, "c1ccccc1O"):
            raise RuntimeError("SMILES format plugin missing")
        ff = ob.OBForceField.FindForceField("UFF")
        if ff is None or not ff.Setup(mol):
            raise RuntimeError("UFF force field plugin/data missing")
        return f"{mol.NumAtoms()} atoms, data in {render._OB_DATA_DIR}"
    check("openbabel", openbabel)

    def rdkit():
        if not chemvector.HAS_RDKIT:
            raise RuntimeError("RDKit not loaded")
        from rdkit import Chem
        return Chem.MolToInchi(Chem.MolFromSmiles("CCO"))
    check("rdkit", rdkit)

    check("cclib", lambda: None if render.native_guard.load("cclib") is not None
          else (_ for _ in ()).throw(RuntimeError("cclib not loaded")))
    check("matplotlib", lambda: None if gui.HAS_MPL
          else (_ for _ in ()).throw(RuntimeError("matplotlib not loaded")))

    from PyQt6.QtWidgets import QApplication
    app = QApplication(sys.argv[:1])
    win = gui.MainWindow()
    win.LAST_MOLECULE_FILE = os.path.join(os.environ["MOLVECTOR_CONFIG_DIR"], "last.json")
    test_dir = os.path.join(os.path.dirname(gui.__file__), "test_files")
    for f in ("c5h6.xyz", "Fluorene.mol", "C9H8_input.com", "coroneneH_freq.log"):
        check(f"open {f}", lambda f=f: win._load_and_display(os.path.join(test_dir, f)))
    check("render", lambda: None if not win.grab().isNull()
          else (_ for _ in ()).throw(RuntimeError("empty grab")))
    win.close()
    app.processEvents()

    print("self-test", "FAILED: " + ", ".join(failures) if failures else "passed")
    return 1 if failures else 0


if __name__ == "__main__":
    if "--selftest" in sys.argv[1:]:
        sys.exit(selftest())
    from molvector import main
    main()
