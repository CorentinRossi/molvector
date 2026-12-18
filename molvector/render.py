"""
molvector_render.py — Renderer + Parsers + Force Field library
==============================================================
Ball-and-stick SVG renderer for molecules.

Parsers:
  parse_xyz(text, name)       — standard XYZ format
  parse_gaussian(text)        — Gaussian .gjf / .com input
  parse_gaussian_log(text)    — Gaussian .log / .out output (cclib-backed, legacy fallback)
  parse_pdb(text)             — standard PDB format
  parse_mol(text, name)       — MDL Molfile V2000 / V3000 format
  infer_bonds(mol)            — distance-threshold bond detection

Renderer:
  render_molecule(mol, ...)   — produces an SVG file

Writers:
  save_xyz(mol)               — returns XYZ string
  save_gaussian_input(mol)    — returns GJF string
  save_pdb(mol)               — returns PDB string
  save_mol(mol)               — returns MDL Molfile V2000 string

Force Field:
  optimize_geometry(mol, ...) — OpenBabel-backed MMFF94s/UFF geometry optimization

Properties:
  calculate_dipole_moment(mol, ...) — Gasteiger-charge dipole moment estimation
"""

import math, random, re, string, os, sys, tempfile, threading, functools
import numpy as np
import svgwrite
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import mol_strudel as strudel

from molvector import native_guard

# ── Optional native libraries ────────────────────────────────────────────────
# OpenBabel and cclib are NEVER imported at module level.  On Linux, loading
# openbabel-wheel next to PyQt6 / SciPy / RDKit can SEGFAULT, which kills the
# GUI (a segfault cannot be caught by try/except).  They are loaded on first
# use through molvector.native_guard, which first replays this process's
# native state in a throw-away child and only imports the library here if
# the child survived.  cclib in particular must go through the guard: its
# `import cclib` silently imports openbabel, pyscf, ase, ... ("bridges").

_HAS_CCLIB = native_guard.is_installed("cclib")
cclib = None                 # type: ignore[assignment]  # set by _load_cclib()


def _load_cclib():
    """Return the cclib module, or None if unavailable / unsafe here."""
    global cclib
    if cclib is None:
        cclib = native_guard.load("cclib")
    return cclib


# OpenBabel is not thread-safe (force fields and charge models are shared
# singletons), and Clean runs it on a worker thread: every entry point that
# touches it holds this lock.
_OB_LOCK = threading.RLock()


def _ob_locked(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with _OB_LOCK:
            return func(*args, **kwargs)
    return wrapper


_OB_DATA_DIR = None          # path to the directory containing UFF.prm
_HAS_OPENBABEL_DATA = False  # True if UFF.prm was located
openbabel = None             # type: ignore[assignment]  # set by ensure_openbabel()
_ob_checked = False


def _setup_openbabel_data() -> None:
    """Locate OpenBabel data files (UFF.prm etc.) on disk."""
    global _OB_DATA_DIR, _HAS_OPENBABEL_DATA
    _IS_WIN = sys.platform == 'win32'
    _OB_VERSIONS = ('3.1.1', '3.1.0', '3.0.0')

    _OB_CANDIDATES = []

    _ob_file = getattr(openbabel, '__file__', None) or ''
    _OB_PKG_DIR = os.path.dirname(_ob_file)
    _is_single_module = os.path.isfile(_ob_file) and not os.path.isdir(
        os.path.join(_OB_PKG_DIR, os.path.splitext(os.path.basename(_ob_file))[0])
    )

    _ENV_DATADIR = os.environ.get('BABEL_DATADIR')
    if _ENV_DATADIR and os.path.isfile(os.path.join(_ENV_DATADIR, 'UFF.prm')):
        _OB_CANDIDATES.append(_ENV_DATADIR)

    for ver in _OB_VERSIONS:
        _OB_CANDIDATES.append(os.path.join(_OB_PKG_DIR, 'share', 'openbabel', ver))
    _OB_CANDIDATES += [
        os.path.join(_OB_PKG_DIR, 'bin', 'data'),
        os.path.join(_OB_PKG_DIR, 'data'),
    ]
    if _is_single_module:
        _mod_stem = os.path.splitext(os.path.basename(_ob_file))[0]
        _mod_dir = os.path.join(_OB_PKG_DIR, _mod_stem)
        for ver in _OB_VERSIONS:
            _OB_CANDIDATES.append(os.path.join(_mod_dir, 'share', 'openbabel', ver))
        _OB_CANDIDATES += [
            os.path.join(_mod_dir, 'bin', 'data'),
            os.path.join(_mod_dir, 'data'),
        ]

    if _IS_WIN:
        _p = _OB_PKG_DIR
        for _ in range(3):
            _p = os.path.dirname(_p)
            _OB_CANDIDATES.append(os.path.join(_p, 'openbabel', 'data'))
            _OB_CANDIDATES.append(os.path.join(_p, 'data'))

    for _prefix in dict.fromkeys([sys.prefix, getattr(sys, 'base_prefix', sys.prefix)]):
        for ver in _OB_VERSIONS:
            _OB_CANDIDATES.append(os.path.join(_prefix, 'share', 'openbabel', ver))
            if _IS_WIN:
                _OB_CANDIDATES.append(os.path.join(_prefix, 'Library', 'share', 'openbabel', ver))
        _OB_CANDIDATES.append(os.path.join(_prefix, 'data'))

    _OB_PARENT = _OB_PKG_DIR
    for _ in range(6):
        _OB_PARENT = os.path.dirname(_OB_PARENT)
        for ver in _OB_VERSIONS:
            _OB_CANDIDATES.append(os.path.join(_OB_PARENT, 'share', 'openbabel', ver))
            if _IS_WIN:
                _OB_CANDIDATES.append(os.path.join(_OB_PARENT, 'Library', 'share', 'openbabel', ver))

    if _IS_WIN:
        for pf_var in ('PROGRAMFILES', 'PROGRAMFILES(X86)'):
            pf = os.environ.get(pf_var, '')
            if pf:
                for ver in _OB_VERSIONS:
                    _OB_CANDIDATES.append(os.path.join(pf, 'OpenBabel', ver, 'data'))
                    _OB_CANDIDATES.append(os.path.join(pf, 'OpenBabel', 'share', 'openbabel', ver))
        for data_var in ('APPDATA', 'PROGRAMDATA', 'LOCALAPPDATA'):
            d = os.environ.get(data_var, '')
            if d:
                for ver in _OB_VERSIONS:
                    _OB_CANDIDATES.append(os.path.join(d, 'openbabel', ver))
                    _OB_CANDIDATES.append(os.path.join(d, 'openbabel', 'share', 'openbabel', ver))
    else:
        for prefix in ('/opt/homebrew', '/usr/local', '/usr'):
            for ver in _OB_VERSIONS:
                _OB_CANDIDATES.append(os.path.join(prefix, 'share', 'openbabel', ver))

    for d in _OB_CANDIDATES:
        if d and os.path.isfile(os.path.join(d, 'UFF.prm')):
            _OB_DATA_DIR = d
            break
    if _OB_DATA_DIR:
        os.environ['BABEL_DATADIR'] = _OB_DATA_DIR
    _HAS_OPENBABEL_DATA = _OB_DATA_DIR is not None



@_ob_locked
def ensure_openbabel() -> bool:
    """Load OpenBabel on first use; return True if it is usable.

    Safe to call repeatedly: the (possibly slow) crash probe runs once per
    session at most, and its verdict is cached on disk across sessions.
    """
    global openbabel, _ob_checked
    if _ob_checked:
        return openbabel is not None and _HAS_OPENBABEL_DATA
    _ob_checked = True
    if native_guard.load("openbabel") is None:
        return False
    import openbabel as _ob_pkg  # package already loaded by the guard
    openbabel = _ob_pkg
    try:
        _setup_openbabel_data()
    except Exception:
        pass
    return _HAS_OPENBABEL_DATA


def openbabel_unavailable_message() -> str:
    """User-facing explanation of why OpenBabel features are disabled."""
    if native_guard.crashed("openbabel"):
        return (
            "OpenBabel is installed, but loading it in Molvector would crash\n"
            "the application in this environment (native library conflict),\n"
            "so it was disabled.\n\n"
            "Fixes to try:\n"
            "  1. Use a fresh virtual environment:\n"
            "       pip install molvector openbabel-wheel\n"
            "  2. If RDKit is installed in the same environment, try without it.\n"
            "  3. After changing packages, run:  molvector-setup"
        )
    if not native_guard.is_installed("openbabel") or openbabel is None:
        reason = native_guard.failure_reason("openbabel") or ""
        msg = (
            "OpenBabel is not available.\n\n"
            "Install it with:  pip install openbabel-wheel\n\n"
            "Then restart Molvector."
        )
        if reason and reason != "not installed":
            msg += f"\n\nDetails: {reason}"
        return msg
    msg = (
        "OpenBabel is installed but its data files (e.g. UFF.prm)\n"
        "could not be found.\n\n"
    )
    if _OB_DATA_DIR:
        msg += f"Detected data dir: {_OB_DATA_DIR}\n\n"
    msg += (
        "Fixes to try:\n"
        "  1. Set the BABEL_DATADIR environment variable to the\n"
        "     folder containing UFF.prm, then restart Molvector.\n"
        "  2. Reinstall into the same environment:\n"
        "       pip install --force-reinstall openbabel-wheel\n"
        "  3. Use a virtual environment to avoid path conflicts."
    )
    return msg


# ── Suppress OpenBabel stderr (incl. C-level fd 2 on Windows) ────────────────
from contextlib import contextmanager

@contextmanager
def _suppress_ob_stderr():
    """Context manager that silences both Python-level and C-level stderr.

    OpenBabel's SWIG bindings may write error messages directly to file
    descriptor 2, bypassing Python's ``sys.stderr``.  On Windows this is
    common.  We save/redirect the real fd 2 to ``os.devnull`` while also
    replacing ``sys.stderr``.
    """
    import os, sys, io
    old_stderr = sys.stderr
    sys.stderr = io.StringIO()
    fd2 = None
    try:
        fd2 = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)
    except Exception:
        fd2 = None
    try:
        yield
    finally:
        sys.stderr = old_stderr
        if fd2 is not None:
            try:
                os.dup2(fd2, 2)
                os.close(fd2)
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────────────────
# DATA MODEL
# ─────────────────────────────────────────────────────────────────────────────

# Calcs: layers of atom colors over the default (element) colors, drawn
# bottom to top in this order. The paint is the atoms' own colors (Paint
# mode, the legend); Mulliken colors every atom by its charge.
CALC_MULLIKEN = "mulliken"
CALC_PAINT = "paint"
CALC_ORDER = (CALC_MULLIKEN, CALC_PAINT)


@dataclass
class Atom:
    element: str
    x: float
    y: float
    z: float
    color: Optional[str] = None
    # 2D label style set with the Text tool (None: default color / bold)
    label_color: Optional[str] = None
    label_bold: Optional[bool] = None
    # 2D only: draw this atom's hydrogens explicitly even with Show
    # Hydrogens off (2D Viewer > Show/Hide H on Selected Atoms).
    show_h: bool = False
    # 2D only: draw a "*" beside the atom (a stereocenter mark; 2D Viewer >
    # Toggle * on Selected Atoms / Mark Stereocenters).
    stereo_mark: bool = False
    # Formal charge typed on the atom's label (Text tool, "NH_4^+"); setting
    # it shifts the molecule's total Molecule.charge by the same amount.
    charge: int = 0
    # Numbers the file gave this atom, by source ("Gaussian input": 3, ...);
    # they stay with the atom when others are added or deleted.  See
    # atom_numberings / atom_number_labels.
    numbers: Dict[str, int] = field(default_factory=dict)
    # Name of the group the atom belongs to (None: no group).  A group's
    # atoms are kept next to each other in the atom list (see
    # contiguous_group_order); a pasted or Shift+dropped molecule is one.
    group: Optional[str] = None
    # The atom's paint while Atom.color shows something else (Mulliken
    # charges shown, or the paint hidden); see colors_overridden / atom_paint.
    base_color: Optional[str] = None

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])


@dataclass
class Bond:
    i: int
    j: int
    order: int = 1
    # 2D-drawn stereo bond: "wedge" (toward the viewer) or "hash" (away),
    # narrow end at atom i; "wavy" (unknown stereochemistry) or "dashed";
    # "plain" is drawn plain whatever the 3D geometry.
    # None lets the 2D layout perceive it from 3D.
    stereo: Optional[str] = None


@dataclass
class ExcitedState:
    index: int
    energy_ev: float
    wavelength_nm: float
    oscillator_strength: float
    symmetry: str


@dataclass
class VibrationalMode:
    index: int
    frequency: float  # cm^-1
    intensity: float = 0.0 # IR Intensity
    displacements: np.ndarray = None # (N, 3)



@dataclass
class Molecule:
    name: str
    atoms: List[Atom] = field(default_factory=list)
    bonds: List[Bond] = field(default_factory=list)
    charge: int = 0
    # Spin multiplicity read from a file (None: not given).  Use
    # spin_multiplicity(mol), which also checks it against the electron count.
    multiplicity: Optional[int] = None
    excited_states: List[ExcitedState] = field(default_factory=list)
    vibrational_modes: List[VibrationalMode] = field(default_factory=list)
    g16_nproc: Optional[int] = None
    g16_mem: Optional[str] = None
    g16_route: Optional[str] = None
    g16_chk: Optional[str] = None
    g16_dipole: Optional[Tuple[float, float, float, float]] = None
    g16_rotconst: Optional[Tuple[float, float, float]] = None
    g16_scf_energy: Optional[float] = None
    g16_opt_energy: Optional[float] = None
    g16_point_group: Optional[str] = None
    g16_zpve: Optional[float] = None
    g16_enthalpy: Optional[float] = None
    g16_entropy: Optional[float] = None
    g16_freeenergy: Optional[float] = None
    g16_temperature: Optional[float] = None
    mulliken_charges: Optional[List[float]] = None
    # 2D whiteboard annotations (Chemvector only — the 3D view ignores them):
    #   ring_bonds: {"ring": [atom indices], "atom": idx} — a substituent bond
    #     drawn from a ring's center (undetermined ortho/meta/para position)
    ring_bonds: List[dict] = field(default_factory=list)
    # Calcs shown over the default colors, bottom to top (see CALC_ORDER),
    # and each calc's last display settings by calc key.
    shown_calcs: List[str] = field(default_factory=lambda: [CALC_PAINT])
    calc_settings: Dict[str, tuple] = field(default_factory=dict)



# ─────────────────────────────────────────────────────────────────────────────
# CHEMISTRY HELPERS
# ─────────────────────────────────────────────────────────────────────────────

# Standard atomic weights (g/mol), most common isotope / IUPAC 2021
ATOMIC_MASSES: Dict[str, float] = {
    "H":1.008,  "D":2.014,  "T":3.016,  "He":4.003, "Li":6.941, "Be":9.012, "B":10.811,
    "C":12.011, "13C":13.003, "14C":14.003, "N":14.007, "15N":15.000, "O":15.999, "F":18.998, "Ne":20.180,
    "Na":22.990,"Mg":24.305,"Al":26.982,"Si":28.086,"P":30.974,
    "S":32.065, "Cl":35.453,"Ar":39.948,"K":39.098, "Ca":40.078,
    "Fe":55.845,"Ni":58.693,"Cu":63.546,"Zn":65.38, "Br":79.904,
    "I":126.904,"Au":196.967,"Hg":200.592,
}

# Atomic number to element symbol (full periodic table, Z=1..118)
Z_TO_SYM: Dict[int, str] = {
     1:"H",  2:"He",  3:"Li",  4:"Be",  5:"B",  6:"C",  7:"N",  8:"O",
     9:"F", 10:"Ne", 11:"Na", 12:"Mg", 13:"Al", 14:"Si", 15:"P", 16:"S",
    17:"Cl",18:"Ar", 19:"K", 20:"Ca", 21:"Sc", 22:"Ti", 23:"V", 24:"Cr",
    25:"Mn",26:"Fe", 27:"Co", 28:"Ni", 29:"Cu", 30:"Zn", 31:"Ga", 32:"Ge",
    33:"As",34:"Se", 35:"Br", 36:"Kr", 37:"Rb", 38:"Sr", 39:"Y", 40:"Zr",
    41:"Nb",42:"Mo", 43:"Tc", 44:"Ru", 45:"Rh", 46:"Pd", 47:"Ag", 48:"Cd",
    49:"In",50:"Sn", 51:"Sb", 52:"Te", 53:"I", 54:"Xe", 55:"Cs", 56:"Ba",
    57:"La",58:"Ce", 59:"Pr", 60:"Nd", 61:"Pm", 62:"Sm", 63:"Eu", 64:"Gd",
    65:"Tb",66:"Dy", 67:"Ho", 68:"Er", 69:"Tm", 70:"Yb", 71:"Lu", 72:"Hf",
    73:"Ta",74:"W",  75:"Re", 76:"Os", 77:"Ir", 78:"Pt", 79:"Au", 80:"Hg",
    81:"Tl",82:"Pb", 83:"Bi", 84:"Po", 85:"At", 86:"Rn", 87:"Fr", 88:"Ra",
    89:"Ac",90:"Th", 91:"Pa", 92:"U",  93:"Np", 94:"Pu", 95:"Am", 96:"Cm",
    97:"Bk",98:"Cf", 99:"Es",100:"Fm",101:"Md",102:"No",103:"Lr",104:"Rf",
   105:"Db",106:"Sg",107:"Bh",108:"Hs",109:"Mt",110:"Ds",111:"Rg",112:"Cn",
   113:"Nh",114:"Fl",115:"Mc",116:"Lv",117:"Ts",118:"Og",
}

# Element symbol to atomic number (inverse of Z_TO_SYM, full Z=1..118)
_SYM_TO_Z: Dict[str, int] = {sym: z for z, sym in Z_TO_SYM.items()}

# Isotope labels Molvector uses as element symbols -> (element, mass number)
ISOTOPES: Dict[str, Tuple[str, int]] = {
    "D": ("H", 2), "T": ("H", 3), "13C": ("C", 13), "14C": ("C", 14), "15N": ("N", 15),
}
_ISOTOPE_LABEL: Dict[Tuple[str, int], str] = {v: k for k, v in ISOTOPES.items()}


def base_element(sym: str) -> str:
    """Chemical element of a Molvector symbol: "13C" -> "C", "D" -> "H"."""
    return ISOTOPES.get(sym, (sym, 0))[0]


# Atom numbering "source" that numbers the atoms in their current order.
SEQUENTIAL_NUMBERING = ""


def atom_numberings(mol: "Molecule") -> List[Tuple[str, Dict[int, int]]]:
    """
    The distinct atom numberings the molecule's files gave (Atom.numbers),
    as [(name, {atom index: number})].  Sources that number every atom the
    same way are merged into one entry, their names joined by " / ".
    """
    by_numbers: Dict[tuple, List[str]] = {}
    for src in dict.fromkeys(s for a in mol.atoms for s in a.numbers):
        nums = {i: a.numbers[src] for i, a in enumerate(mol.atoms) if src in a.numbers}
        by_numbers.setdefault(tuple(sorted(nums.items())), []).append(src)
    return [(" / ".join(names), dict(key)) for key, names in by_numbers.items()]


def atom_number_labels(mol: "Molecule", source: str = SEQUENTIAL_NUMBERING) -> Dict[int, str]:
    """
    {atom index: number text} for one numbering: SEQUENTIAL_NUMBERING (the
    atoms' current order, from 1) or a name from atom_numberings.  Atoms the
    source doesn't number (e.g. added since loading) get none; a source this
    molecule doesn't have falls back to sequential.
    """
    if source != SEQUENTIAL_NUMBERING:
        for name, nums in atom_numberings(mol):
            if name == source:
                return {i: str(n) for i, n in nums.items()}
    return {i: str(i + 1) for i in range(len(mol.atoms))}


def atomic_number(sym: str) -> int:
    """Atomic number of a Molvector symbol (isotopes included), 0 if unknown."""
    return _SYM_TO_Z.get(base_element(sym), 0)


def gaussian_atom_label(sym: str) -> str:
    """Atom label for a Gaussian input: "13C" -> "C(Iso=13)", "D" -> "H(Iso=2)"."""
    if sym in ISOTOPES:
        el, mass = ISOTOPES[sym]
        return f"{el}(Iso={mass})"
    return sym


def _split_numbered_label(tok: str) -> Tuple[str, Optional[int]]:
    """A numbered atom label as (element, number): "C12" -> ("C", 12);
    anything else is returned unchanged with None."""
    m = re.fullmatch(r"([A-Za-z]{1,2})(\d+)", tok)
    if m:
        return m.group(1), int(m.group(2))
    return tok, None


def _parse_gaussian_atom_label(tok: str) -> str:
    """Inverse of gaussian_atom_label; drops other per-atom options such as
    Fragment=n ("C(Fragment=1)" -> "C") and a label's number ("C12" -> "C")."""
    if "(" not in tok:
        return _split_numbered_label(tok)[0]
    el, opts = tok.split("(", 1)
    el = _split_numbered_label(el)[0]
    m = re.search(r"\biso\s*=\s*(\d+)", opts, re.IGNORECASE)
    if m:
        return _ISOTOPE_LABEL.get((el, int(m.group(1))), el)
    return el


def electron_count(mol: "Molecule") -> int:
    return sum(atomic_number(a.element) for a in mol.atoms) - mol.charge


def spin_multiplicity(mol: "Molecule") -> int:
    """The molecule's spin multiplicity, consistent with its electron count.

    The multiplicity read from a file is kept while it fits (2S+1 and the
    electron count must have opposite parity); otherwise, e.g. after the
    charge was edited, the lowest one that fits: singlet or doublet.
    """
    n = electron_count(mol)
    m = mol.multiplicity
    if m is not None and m >= 1 and (m - 1) % 2 == n % 2 and m - 1 <= max(n, 0):
        return m
    return 1 if n % 2 == 0 else 2

# Hill order: C first, H second, then alphabetical
_HILL_PRIORITY = {"C": 0, "H": 1}

def chemical_formula(mol: "Molecule") -> str:
    """Return Hill-order chemical formula, e.g. C60Ca."""
    from collections import Counter
    counts = Counter(a.element for a in mol.atoms)
    elems = sorted(counts.keys(),
                   key=lambda e: (_HILL_PRIORITY.get(e, 2), e))
    formula = "".join(f"{e}{counts[e] if counts[e] > 1 else ''}" for e in elems)
    return formula

def molecular_mass(mol: "Molecule") -> float:
    """Return the monoisotopic-approximate molecular mass in Da (g/mol)."""
    return sum(ATOMIC_MASSES.get(a.element, 0.0) for a in mol.atoms)

def calculate_rotational_constants(mol: "Molecule") -> Tuple[float, float, float]:
    """Return the rotational constants (A, B, C) in MHz for the molecule."""
    coords = []
    masses = []
    for atom in mol.atoms:
        coords.append((atom.x, atom.y, atom.z))
        masses.append(ATOMIC_MASSES.get(atom.element, 0.0))

    coords = np.array(coords)
    masses = np.array(masses)

    coords_principal_axes = strudel.transform_to_principal_axes(coords, masses)
    moments_of_inertia, _ = strudel.diagonalize_I_tensor(coords_principal_axes, masses)
    rot_consts = strudel.moments_of_inertia_to_rotational_constants(moments_of_inertia)
    return rot_consts

# ─────────────────────────────────────────────────────────────────────────────
# PARSERS
# ─────────────────────────────────────────────────────────────────────────────

def parse_xyz(text: str, name: str = "molecule") -> Molecule:
    """Standard XYZ: <N>\n<comment>\n<elem x y z> x N"""
    lines = [l.strip() for l in text.strip().splitlines()]
    n = int(lines[0])
    comment = lines[1] if len(lines) > 1 else ""
    
    # Try to extract charge from comment line (e.g. "charge=1" or "charge 1")
    import re
    charge = 0
    charge_match = re.search(r"charge\s*[:=]?\s*([+-]?\d+)", comment, re.IGNORECASE)
    if charge_match:
        try:
            charge = int(charge_match.group(1))
        except ValueError:
            pass

    atoms = []
    for line in lines[2:2 + n]:
        p = line.split()
        if len(p) >= 4:
            elem, num = _split_numbered_label(p[0])
            atom = Atom(elem, float(p[1]), float(p[2]), float(p[3]))
            if num is not None:
                atom.numbers["XYZ labels"] = num
            atoms.append(atom)
    
    if not atoms:
        raise ValueError("No valid atoms found in XYZ.")
        
    mol = Molecule(name=name, atoms=atoms, charge=charge)
    mol.name = chemical_formula(mol)
    return mol


def parse_pdb(text: str, name: str = "PDB Molecule") -> Molecule:
    """Basic PDB parser for ATOM/HETATM and CONECT records."""
    lines = text.splitlines()
    atoms = []
    bonds = []
    seen_bonds = set()
    serial_to_idx = {}
    import re
    
    for line in lines:
        if line.startswith(("ATOM  ", "HETATM")):
            try:
                # Fixed-width column parsing
                serial_str = line[6:11].strip()
                if not serial_str: continue
                serial = int(serial_str)
                
                atom_name = line[12:16].strip()
                x_str = line[30:38].strip()
                y_str = line[38:46].strip()
                z_str = line[46:54].strip()
                x, y, z = float(x_str), float(y_str), float(z_str)
                
                # Element symbol at 77-78, or infer from name
                elem = line[76:78].strip()
                if not elem:
                    elem = re.sub(r'[^a-zA-Z]', '', atom_name)
                    if len(elem) > 1 and elem[1].islower():
                        elem = elem[:2]
                    else:
                        elem = elem[:1]
                
                if len(elem) == 1: elem = elem.upper()
                else: elem = elem.capitalize()
                
                serial_to_idx[serial] = len(atoms)
                atom = Atom(elem, x, y, z, numbers={"PDB serial": serial})
                name_num = re.search(r"(\d+)$", atom_name)
                if name_num:
                    atom.numbers["PDB atom names"] = int(name_num.group(1))
                atoms.append(atom)
            except (ValueError, IndexError):
                continue
        
        elif line.startswith("CONECT"):
            try:
                # CONECT serial1 serial2 serial3...
                # Columns: 7-11, 12-16, 17-21, 22-26, 27-31
                parts = []
                for i in range(6, len(line), 5):
                    s = line[i:i+5].strip()
                    if s: parts.append(s)
                
                if not parts: continue
                src_serial = int(parts[0])
                if src_serial not in serial_to_idx: continue
                src_idx = serial_to_idx[src_serial]
                
                for target_str in parts[1:]:
                    target_serial = int(target_str)
                    if target_serial not in serial_to_idx: continue
                    target_idx = serial_to_idx[target_serial]
                    
                    key = (src_idx, target_idx) if src_idx < target_idx else (target_idx, src_idx)
                    if key not in seen_bonds:
                        seen_bonds.add(key)
                        bonds.append(Bond(key[0], key[1]))
            except (ValueError, IndexError):
                continue

    if not atoms:
        raise ValueError("No valid ATOM or HETATM records found in PDB.")

    mol = Molecule(name=name, atoms=atoms, bonds=bonds)
    # Refine name from HEADER or TITLE
    for line in lines:
        if line.startswith("HEADER") and len(line) > 10:
            mol.name = line[10:50].strip() or name
            break
        elif line.startswith("TITLE ") and len(line) > 10:
            mol.name = line[10:70].strip() or name
            break
    
    return mol


def parse_gaussian(text: str) -> Molecule:
    """
    Gaussian .gjf / .com input file.
    Sections separated by blank lines:
      route  ->  title  ->  charge/mult + coords
    """
    lines = text.strip().splitlines()
    sections, cur = [], []
    for l in lines:
        if l.strip() == "":
            if cur:
                sections.append(cur)
                cur = []
        else:
            cur.append(l.strip())
    if cur:
        sections.append(cur)

    name = sections[1][0] if len(sections) > 1 else "molecule"
    mol = Molecule(name=name)

    # Extract header info from route section
    if sections:
        for line in sections[0]:
            low = line.strip().lower()
            if low.startswith("%nprocshared=") or low.startswith("%nproc="):
                try:
                    mol.g16_nproc = int(line.split("=", 1)[1].strip())
                except ValueError:
                    pass
            elif low.startswith("%mem="):
                mol.g16_mem = line.split("=", 1)[1].strip()
            elif line.strip().startswith("#"):
                mol.g16_route = line.strip()

    if len(sections) >= 3:
        # First line of section 3 is "charge multiplicity"
        try:
            charge_mult = sections[2][0].split()
            mol.charge = int(charge_mult[0])
            mol.multiplicity = int(charge_mult[1])
        except (IndexError, ValueError):
            pass
        for line in sections[2][1:]:
            p = line.split()
            if len(p) >= 4:
                try:
                    elem = _parse_gaussian_atom_label(p[0])
                    if elem.isdigit() or (elem.startswith('-') and elem[1:].isdigit()):
                        z = int(elem)
                        elem = Z_TO_SYM.get(z, f"X{z}")
                    atom = Atom(elem, float(p[1]), float(p[2]), float(p[3]),
                                numbers={"Gaussian input": len(mol.atoms) + 1})
                    label_num = _split_numbered_label(p[0].split("(", 1)[0])[1]
                    if label_num is not None:
                        atom.numbers["Gaussian input labels"] = label_num
                    mol.atoms.append(atom)
                except ValueError:
                    pass
    
    if not mol.atoms:
        raise ValueError("No valid atoms found in Gaussian input.")

    # Override name with formula for consistency
    mol.name = chemical_formula(mol)
    return mol


def parse_mol(text: str, name: str = "Molecule") -> Molecule:
    """
    MDL Molfile V2000 / V3000 parser.
    Supports both V2000 and V3000 formats.
    """
    lines = text.splitlines()
    if len(lines) < 4:
        raise ValueError("Too few lines for a Molfile.")

    name = lines[0].strip() or name

    # Detect V3000: the "V3000" marker appears on the counts line (4th line),
    # but files may have blank lines. Check first 10 lines for the marker.
    is_v3000 = any("V3000" in line for line in lines[:10])

    if is_v3000:
        return _parse_mol_v3000(text, name)
    return _parse_mol_v2000(text, name)


def _parse_mol_v2000(text: str, name: str) -> Molecule:
    lines = text.splitlines()
    counts_line = ""
    counts_idx = -1
    for i, line in enumerate(lines):
        s = line.strip()
        if s and "V2000" in s:
            counts_line = s
            counts_idx = i
            break
    if counts_idx < 0:
        raise ValueError("Could not find V2000 counts line in MOL file.")
    counts_parts = counts_line.split()
    if not counts_parts:
        raise ValueError("Could not parse counts line in MOL file.")
    n_atoms = int(counts_parts[0])
    n_bonds = int(counts_parts[1]) if len(counts_parts) > 1 else 0

    atom_lines = []
    bond_lines = []
    props_start = counts_idx + 1 + n_atoms + n_bonds

    for i in range(counts_idx + 1, counts_idx + 1 + n_atoms):
        if i < len(lines):
            atom_lines.append(lines[i])
    for i in range(counts_idx + 1 + n_atoms, counts_idx + 1 + n_atoms + n_bonds):
        if i < len(lines):
            bond_lines.append(lines[i])

    atoms = []
    for line in atom_lines:
        try:
            x = float(line[0:10].strip())
            y = float(line[10:20].strip())
            z = float(line[20:30].strip())
            elem = line[31:34].strip()
            if not elem:
                elem = line[30:33].strip()
            if not elem or not elem.isalpha():
                raise ValueError(f"Invalid element in atom line: {line}")
            elem = elem.capitalize()
            atoms.append(Atom(elem, x, y, z))
        except (ValueError, IndexError):
            continue

    if not atoms:
        raise ValueError("No valid atoms found in MOL file.")

    bonds = []
    seen_bonds = set()
    for line in bond_lines:
        try:
            parts = line.split()
            if len(parts) < 3:
                continue
            i = int(parts[0]) - 1
            j = int(parts[1]) - 1
            order = int(parts[2])
            if order == 4:
                order = 5  # aromatic -> our resonance bond type
            # Stereo: 1 wedge, 6 hash, narrow end at the first atom (as Bond.stereo)
            stereo = {1: "wedge", 6: "hash", 4: "wavy"}.get(int(parts[3]) if len(parts) > 3 else 0)
            if i < len(atoms) and j < len(atoms) and i != j:
                key = (min(i, j), max(i, j))
                if key not in seen_bonds:
                    seen_bonds.add(key)
                    bonds.append(Bond(i, j, order, stereo) if stereo else Bond(*key, order))
        except (ValueError, IndexError):
            continue

    # Parse properties block for charge
    import re
    mol_charge = 0
    for line in lines[props_start:]:
        s = line.strip()
        if s == "M  END":
            break
        if s.startswith("M  CHG"):
            parts = s.split()
            # M  CHG n a1 c1 a2 c2 ...
            try:
                n = int(parts[2])
                for k in range(n):
                    aidx = int(parts[3 + k * 2]) - 1
                    chg = int(parts[4 + k * 2])
                    mol_charge += chg
                    if 0 <= aidx < len(atoms):
                        atoms[aidx].charge = chg
            except (ValueError, IndexError):
                pass
        elif s.startswith("M  ISO"):
            # M  ISO n a1 m1 a2 m2 ...  (isotope mass numbers)
            parts = s.split()
            try:
                for k in range(int(parts[2])):
                    aidx = int(parts[3 + k * 2]) - 1
                    label = _ISOTOPE_LABEL.get((atoms[aidx].element, int(parts[4 + k * 2])))
                    if label:
                        atoms[aidx].element = label
            except (ValueError, IndexError):
                pass

    mol = Molecule(name=name, atoms=atoms, bonds=bonds, charge=mol_charge)
    mol.name = chemical_formula(mol)
    return mol


def _parse_mol_v3000(text: str, name: str) -> Molecule:
    lines = text.splitlines()
    atoms, bonds = [], []
    seen_bonds = set()
    mol_charge = 0
    in_atom_block = False
    in_bond_block = False

    for line in lines:
        s = line.strip()
        if "BEGIN ATOM" in s:
            in_atom_block = True
            continue
        if "BEGIN BOND" in s:
            in_bond_block = True
            continue
        if "END ATOM" in s:
            in_atom_block = False
            continue
        if "END BOND" in s:
            in_bond_block = False
            continue

        if in_atom_block:
            try:
                parts = s.split()
                if len(parts) >= 7:
                    elem = parts[3]
                    x = float(parts[4])
                    y = float(parts[5])
                    z = float(parts[6])
                    atoms.append(Atom(elem, x, y, z))
            except (ValueError, IndexError):
                continue

        if in_bond_block:
            try:
                parts = s.split()
                if len(parts) >= 6:
                    order = int(parts[3])
                    i = int(parts[4]) - 1
                    j = int(parts[5]) - 1
                    if order == 4:
                        order = 5
                    if i < len(atoms) and j < len(atoms) and i != j:
                        a, b = min(i, j), max(i, j)
                        key = (a, b)
                        if key not in seen_bonds:
                            seen_bonds.add(key)
                            bonds.append(Bond(a, b, order))
            except (ValueError, IndexError):
                continue

        # Parse charge from V3000 properties
        if "M  CHG" in s or "M  V30" in s:
            import re
            chg_match = re.search(r"CHG\s+(\d+)\s+(-?\d+)", s)
            if chg_match:
                try:
                    aidx = int(chg_match.group(1)) - 1
                    chg = int(chg_match.group(2))
                    mol_charge += chg
                except (ValueError, IndexError):
                    pass

    if not atoms:
        raise ValueError("No valid atoms found in V3000 MOL file.")

    mol = Molecule(name=name, atoms=atoms, bonds=bonds, charge=mol_charge)
    mol.name = chemical_formula(mol)
    return mol


# ── cclib-backed Gaussian log parser ─────────────────────────────────────────

def _parse_gaussian_log_cclib(text: str) -> Molecule:
    """
    Parse a Gaussian .log / .out file using cclib.

    Falls through to the legacy parser if cclib is unavailable or fails.
    """
    if _load_cclib() is None:
        raise ImportError("cclib is not available")

    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".log", delete=False) as f:
        f.write(text)
        tmp_path = f.name

    try:
        with _suppress_ob_stderr():
            data = cclib.io.ccread(tmp_path)
    finally:
        os.unlink(tmp_path)

    if data is None:
        raise ValueError("cclib could not parse this file")

    # ── Atoms ────────────────────────────────────────────────────────────
    atomcoords = np.array(data.atomcoords)
    atomnos = np.array(data.atomnos)
    atoms = []
    for i in range(len(atomnos)):
        z = int(atomnos[i])
        elem = Z_TO_SYM.get(z, f"X{z}")
        x, y, z_pos = atomcoords[-1][i]  # last geometry step
        atoms.append(Atom(elem, float(x), float(y), float(z_pos)))

    if not atoms:
        raise ValueError("cclib parsed no atoms from the file")

    # ── Charge & multiplicity ────────────────────────────────────────────
    charge = int(data.charge) if hasattr(data, "charge") else 0
    multiplicity = int(data.mult) if hasattr(data, "mult") else None

    # ── Name from metadata or chemical formula ───────────────────────────
    name = "Gaussian output"
    if hasattr(data, "metadata") and data.metadata:
        comments = data.metadata.get("comments", None)
        if comments:
            name = comments.strip().splitlines()[0][:80]

    # ── Header info from raw text (cclib doesn't parse Link0 / route) ────
    nproc = None
    mem = None
    chk = None
    route_str = None
    lines = text.splitlines()
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("%nprocshared="):
            try:
                nproc = int(stripped.split("=", 1)[1])
            except ValueError:
                pass
        elif stripped.startswith("%nproc="):
            try:
                nproc = int(stripped.split("=", 1)[1])
            except ValueError:
                pass
        elif stripped.startswith("%mem="):
            mem = stripped.split("=", 1)[1]
        elif stripped.startswith("%chk="):
            chk = stripped.split("=", 1)[1]
        elif stripped.startswith("#"):
            route_parts = [stripped.lstrip("#").strip()]
            for j in range(i + 1, min(i + 30, len(lines))):
                s = lines[j].strip()
                if not s or s.startswith("-") or s.startswith("*"):
                    break
                if s.startswith("#"):
                    route_parts.append(s.lstrip("#").strip())
                elif s.startswith("%"):
                    break
                else:
                    if s and route_parts[-1] and (s[0].isupper() or s[0] in "(+-*"):
                        route_parts[-1] = route_parts[-1] + s
                    else:
                        route_parts[-1] = route_parts[-1] + " " + s
            route_str = "# " + " ".join(route_parts)
            break

    # ── SCF energy (eV → Hartree) ────────────────────────────────────────
    scf_energy = None
    if hasattr(data, "scfenergies") and data.scfenergies is not None and len(data.scfenergies) > 0:
        scf_energy = float(data.scfenergies[-1]) / 27.211386245988

    # ── Optimization energy (from metadata or SCF) ───────────────────────
    opt_energy = None
    # cclib doesn't separate opt energy; use last SCF for opt jobs
    if scf_energy is not None:
        opt_energy = scf_energy

    # ── Dipole moment (Debye) ────────────────────────────────────────────
    dipole_moment = None
    if hasattr(data, "moments") and data.moments is not None and len(data.moments) > 1:
        dip_vec = np.array(data.moments[1])
        if len(dip_vec) >= 3:
            dip_total = float(np.linalg.norm(dip_vec[:3]))
            dipole_moment = (float(dip_vec[0]), float(dip_vec[1]), float(dip_vec[2]), dip_total)

    # ── Rotational constants (MHz) ───────────────────────────────────────
    rot_constants = None
    if hasattr(data, "rotationalconstants") and data.rotationalconstants is not None:
        rc = np.array(data.rotationalconstants)
        if rc.ndim == 2 and len(rc) > 0:
            rc = rc[-1]  # last step
        if len(rc) >= 3:
            rot_constants = (float(rc[0]), float(rc[1]), float(rc[2]))

    # ── Vibrational modes ────────────────────────────────────────────────
    vibrational_modes = []
    if hasattr(data, "vibfreqs") and data.vibfreqs is not None:
        freqs = np.array(data.vibfreqs)
        ir_ints = np.array(data.vibirs) if hasattr(data, "vibirs") and data.vibirs is not None else np.zeros_like(freqs)
        disps = np.array(data.vibdisps) if hasattr(data, "vibdisps") and data.vibdisps is not None else None
        for i, freq in enumerate(freqs):
            disp = disps[i] if disps is not None and i < len(disps) else None
            vibrational_modes.append(VibrationalMode(
                index=i + 1,
                frequency=float(freq),
                intensity=float(ir_ints[i]) if i < len(ir_ints) else 0.0,
                displacements=disp,
            ))

    # ── Excited states (TD-DFT) ──────────────────────────────────────────
    excited_states = []
    if hasattr(data, "etenergies") and data.etenergies is not None:
        et_energies = np.array(data.etenergies)  # in cm^-1
        et_oscs = np.array(data.etoscs) if hasattr(data, "etoscs") and data.etoscs is not None else np.zeros_like(et_energies)
        et_syms = data.etsyms if hasattr(data, "etsyms") and data.etsyms is not None else ["" for _ in et_energies]
        for i, e_cm in enumerate(et_energies):
            e_ev = float(e_cm) * 1.2398419843320025e-4  # cm^-1 → eV
            wl_nm = 1e7 / float(e_cm) if float(e_cm) > 0 else 0.0  # cm^-1 → nm
            sym = et_syms[i] if i < len(et_syms) else ""
            excited_states.append(ExcitedState(
                index=i + 1,
                energy_ev=e_ev,
                wavelength_nm=wl_nm,
                oscillator_strength=float(et_oscs[i]) if i < len(et_oscs) else 0.0,
                symmetry=str(sym),
            ))

    # ── Thermochemistry ──────────────────────────────────────────────────
    zpve = float(data.zpve) if hasattr(data, "zpve") and data.zpve is not None else None
    enthalpy = float(data.enthalpy) if hasattr(data, "enthalpy") and data.enthalpy is not None else None
    entropy = float(data.entropy) if hasattr(data, "entropy") and data.entropy is not None else None
    freeenergy = float(data.freeenergy) if hasattr(data, "freeenergy") and data.freeenergy is not None else None
    temperature = float(data.temperature) if hasattr(data, "temperature") and data.temperature is not None else None

    # ── Point group (from metadata) ──────────────────────────────────────
    point_group = None
    if hasattr(data, "metadata") and data.metadata:
        sym = data.metadata.get("symmetry_detected", None)
        if sym:
            point_group = str(sym)

    # ── Mulliken charges ──────────────────────────────────────────────────
    mulliken_charges = None
    if hasattr(data, "atomcharges") and data.atomcharges:
        mulliken = data.atomcharges.get("mulliken")
        if mulliken is not None and len(mulliken) == len(atoms):
            mulliken_charges = [float(q) for q in mulliken]

    # ── Build Molecule ───────────────────────────────────────────────────
    mol = Molecule(
        name=name,
        atoms=atoms,
        charge=charge,
        multiplicity=multiplicity,
        excited_states=excited_states,
        vibrational_modes=vibrational_modes,
    )
    mol.g16_nproc = nproc
    mol.g16_mem = mem
    mol.g16_dipole = dipole_moment
    mol.g16_rotconst = rot_constants
    mol.g16_scf_energy = scf_energy
    mol.g16_opt_energy = opt_energy
    mol.g16_point_group = point_group
    mol.g16_zpve = zpve
    mol.g16_enthalpy = enthalpy
    mol.g16_entropy = entropy
    mol.g16_freeenergy = freeenergy
    mol.g16_temperature = temperature
    mol.mulliken_charges = mulliken_charges
    if chk:
        mol.g16_chk = chk
    if route_str:
        mol.g16_route = route_str
    mol.name = chemical_formula(mol)
    return mol


def parse_gaussian_log(text: str) -> Molecule:
    """
    Gaussian .log / .out output file.

    Tries the cclib-backed parser first for robust parsing and extra data
    (thermochemistry, etc.).  Falls back to the legacy hand-written parser
    if cclib is unavailable or fails on this particular file.
    """
    mol = None
    if _HAS_CCLIB:
        try:
            mol = _parse_gaussian_log_cclib(text)
        except Exception:
            pass  # fall through to legacy
    if mol is None:
        mol = _parse_gaussian_log_legacy(text)
    # Gaussian's center numbers (orientation tables, Mulliken charges, ...)
    # follow the atoms' order in the output.
    for i, a in enumerate(mol.atoms):
        a.numbers["Gaussian output"] = i + 1
    return mol


def _parse_gaussian_log_legacy(text: str) -> Molecule:
    """
    Gaussian .log / .out output file.

    Finds the LAST 'Standard orientation:' block (or 'Input orientation:'
    if standard is absent) — this is the final / optimised geometry.

    The coordinate table columns are:
      Center#  AtomicNum  AtomicType  X  Y  Z
    Atomic number is converted to element symbol via a built-in table.
    """
    lines = text.splitlines()

    # Extract header info (nproc, mem, chk, route)
    nproc = None
    mem = None
    chk = None
    route_str = None
    name = "Gaussian output"
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("%nprocshared="):
            try:
                nproc = int(stripped.split("=", 1)[1])
            except ValueError:
                pass
        elif stripped.startswith("%nproc="):
            try:
                nproc = int(stripped.split("=", 1)[1])
            except ValueError:
                pass
        elif stripped.startswith("%mem="):
            mem = stripped.split("=", 1)[1]
        elif stripped.startswith("%chk="):
            chk = stripped.split("=", 1)[1]
        elif stripped.startswith("#"):
            route_parts = [stripped.lstrip("#").strip()]
            for j in range(i + 1, min(i + 30, len(lines))):
                s = lines[j].strip()
                if not s or s.startswith("-") or s.startswith("*"):
                    break
                if s.startswith("#"):
                    route_parts.append(s.lstrip("#").strip())
                elif s.startswith("%"):
                    break
                else:
                    if s and route_parts[-1] and (s[0].isupper() or s[0] in "(+-*"):
                        route_parts[-1] = route_parts[-1] + s
                    else:
                        route_parts[-1] = route_parts[-1] + " " + s
            route_str = "# " + " ".join(route_parts)
            # Extract job title after route card
            for j in range(i + 1, min(i + 30, len(lines))):
                s = lines[j].strip()
                if s and not s.startswith("-") and not s.startswith("#") \
                        and not s.startswith("%") and not s.startswith("*") \
                        and len(s) > 2:
                    name = s
                    break
            break

    # Find all orientation block header positions
    MARKERS = ["Standard orientation:", "Input orientation:", "Z-Matrix orientation:"]
    block_starts = []
    for i, line in enumerate(lines):
        for marker in MARKERS:
            if marker in line:
                block_starts.append((i, marker))
                break

    if not block_starts:
        raise ValueError(
            "No orientation block found in this file.\n"
            "Make sure it is a Gaussian output (.log/.out) with geometry data."
        )

    # Prefer last Standard orientation; fall back to last of any kind
    std = [b for b in block_starts if "Standard" in b[1]]
    chosen_idx = (std or block_starts)[-1][0]

    # The table starts 5 lines after the marker:
    #  +0  "Standard orientation:"
    #  +1  "------..."
    #  +2  column header line 1
    #  +3  column header line 2
    #  +4  "------..."
    #  +5  first data row
    data_start = chosen_idx + 5

    atoms = []
    for line in lines[data_start:]:
        s = line.strip()
        if s.startswith("-"):
            break
        parts = s.split()
        if len(parts) >= 6:
            try:
                atomic_num = int(parts[1])
                x, y, z = float(parts[3]), float(parts[4]), float(parts[5])
                elem = Z_TO_SYM.get(atomic_num, f"X{atomic_num}")
                atoms.append(Atom(elem, x, y, z))
            except ValueError:
                continue

    if not atoms:
        raise ValueError(
            "Could not parse atom coordinates from the orientation block.\n"
            "The file may be truncated or use an unexpected format."
        )

    # Extract charge from "Charge = X  Multiplicity = Y" line
    charge = 0
    multiplicity = None
    for line in lines:
        if "Charge =" in line and "Multiplicity =" in line:
            try:
                charge = int(line.split("Charge =")[1].split()[0])
                multiplicity = int(line.split("Multiplicity =")[1].split()[0])
            except (IndexError, ValueError):
                pass
            break

    # Check if this is a SelectNormalModes output (non-standard freq format)
    import re
    has_select_modes = False
    for line in lines[:200]:
        if "SelectNormalModes" in line:
            has_select_modes = True
            break

    # Extract excited states (TDDFT)
    excited_states = []
    for line in lines:
        # Excited State   1:  2.002-?Sym    0.1463 eV 8473.13 nm  f=0.0000  <S**2>=0.752
        m = re.search(r"Excited State\s+(\d+):\s+(.+?)\s+([\d.]+) eV\s+([\d.]+) nm\s+f=([\d.]+)", line)
        if m:
            idx, sym, ev, nm, f = m.groups()
            excited_states.append(ExcitedState(int(idx), float(ev.strip()), float(nm.strip()), float(f.strip()), sym.strip()))

    # Extract vibrational modes
    vibrational_modes = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("Frequencies --"):
            # Handle cases with -- or ---
            after_marker = line.split("--", 1)[1].lstrip("-")
            freqs = [float(f) for f in after_marker.split()]
            n_freqs = len(freqs)
            
            # Find IR intensities if present
            intensities = [0.0] * n_freqs
            j = i + 1
            while j < i + 15 and j < len(lines):
                if "IR Inten    --" in lines[j]:
                    try:
                        after_marker_ir = lines[j].split("--", 1)[1].lstrip("-")
                        intensities = [float(x) for x in after_marker_ir.split()]
                    except ValueError:
                        pass
                    break
                j += 1

            # Find the start of the displacement table
            has_coord_atom = False
            while i < len(lines):
                if "  Atom  AN      X      Y      Z" in lines[i]:
                    has_coord_atom = False
                    break
                if " Coord Atom Element:" in lines[i]:
                    has_coord_atom = True
                    break
                i += 1
            i += 1 # skip header
            
            disps = [[] for _ in range(n_freqs)]
            if has_coord_atom:
                # Format: 3 lines per atom (X, then Y, then Z)
                for _ in range(len(atoms)):
                    # X line
                    parts_x = lines[i].split(); i += 1
                    # Y line
                    parts_y = lines[i].split(); i += 1
                    # Z line
                    parts_z = lines[i].split(); i += 1
                    
                    for f_idx in range(n_freqs):
                        dx = float(parts_x[3 + f_idx])
                        dy = float(parts_y[3 + f_idx])
                        dz = float(parts_z[3 + f_idx])
                        disps[f_idx].append([dx, dy, dz])
            else:
                # Standard format: 1 line per atom
                for _ in range(len(atoms)):
                    if i >= len(lines): break
                    parts = lines[i].split()
                    for f_idx in range(n_freqs):
                        dx = float(parts[2 + f_idx*3])
                        dy = float(parts[3 + f_idx*3])
                        dz = float(parts[4 + f_idx*3])
                        disps[f_idx].append([dx, dy, dz])
                    i += 1
            
            # Clear existing modes if we found a "fresh" set (index 1 to 3/5)
            # Gaussian usually restarts numbering for a new frequency block.
            if vibrational_modes and vibrational_modes[-1].index >= freqs[0]:
                vibrational_modes = []
            
            for f_idx in range(n_freqs):
                vibrational_modes.append(VibrationalMode(
                    index=len(vibrational_modes) + 1,
                    frequency=freqs[f_idx],
                    intensity=intensities[f_idx] if f_idx < len(intensities) else 0.0,
                    displacements=np.array(disps[f_idx])
                ))
            continue
        i += 1

    # ── SelectNormalModes fallback ──────────────────────────────────────
    if has_select_modes and not vibrational_modes:
        try:
            _parse_select_modes(text, atoms, vibrational_modes)
        except Exception:
            pass

    # ── Extract last-iteration results ──────────────────────────────────
    dipole_moment = None  # (X, Y, Z, Total) in Debye
    rot_constants = None  # (A, B, C) in MHz
    scf_energy = None     # in Hartree
    opt_energy = None     # from optimization ! line, in Hartree
    point_group = None
    for line in reversed(lines):
        stripped = line.strip()
        if dipole_moment is None and "Dipole moment (field-independent basis, Debye):" in line:
            continue
        if dipole_moment is None and "Dipole moment (Debye):" in line:
            continue
        if dipole_moment is None and "X=" in stripped and "Y=" in stripped and "Z=" in stripped and "Tot=" in stripped:
            try:
                parts = stripped.replace("=", " ").split()
                x = float(parts[parts.index("X") + 1])
                y = float(parts[parts.index("Y") + 1])
                z = float(parts[parts.index("Z") + 1])
                t = float(parts[parts.index("Tot") + 1])
                dipole_moment = (x, y, z, t)
            except (ValueError, IndexError):
                pass
        if rot_constants is None and "Rotational constants (MHz):" in stripped:
            try:
                vals = stripped.split(":")[1].strip().split()
                a, b, c = float(vals[0]), float(vals[1]), float(vals[2])
                rot_constants = (a, b, c)
            except (ValueError, IndexError):
                pass
        if scf_energy is None and stripped.startswith("SCF Done:"):
            try:
                e_part = stripped.split("=")[1].strip().split()[0]
                scf_energy = float(e_part)
            except (ValueError, IndexError):
                pass
        if opt_energy is None and stripped.startswith("!") and "E=" in stripped:
            try:
                after_E = stripped.split("E=")[1].strip().split()[0]
                opt_energy = float(after_E)
            except (ValueError, IndexError):
                pass
        if dipole_moment is not None and rot_constants is not None and scf_energy is not None and opt_energy is not None:
            break

    # Scan forward for point group (single occurrence, typically near start)
    for line in lines:
        if "Full point group" in line:
            try:
                pg = line.split("Full point group")[1].strip().split()[0]
                point_group = pg
            except (IndexError, ValueError):
                pass
            break

    mol = Molecule(name=name, atoms=atoms, charge=charge, multiplicity=multiplicity,
                   excited_states=excited_states, 
                   vibrational_modes=vibrational_modes)
    mol.g16_nproc = nproc
    mol.g16_mem = mem
    mol.g16_dipole = dipole_moment
    mol.g16_rotconst = rot_constants
    mol.g16_scf_energy = scf_energy
    mol.g16_opt_energy = opt_energy
    mol.g16_point_group = point_group
    mol.mulliken_charges = _parse_mulliken_charges_text(lines, len(atoms))
    if chk:
        mol.g16_chk = chk
    if route_str:
        mol.g16_route = route_str
    mol.name = chemical_formula(mol)
    return mol


def _parse_mulliken_charges_text(lines: List[str], n_atoms: int) -> Optional[List[float]]:
    """
    Parse the last per-atom "Mulliken charges:" (or "... and spin densities:")
    block in a Gaussian log, skipping the "with hydrogens summed into heavy
    atoms" variant. Returns None if no matching block is found.
    """
    block_start = None
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("Mulliken charges") and "summed into heavy atoms" not in s:
            block_start = i
    if block_start is None:
        return None

    charges = [None] * n_atoms
    for line in lines[block_start + 2:]:
        parts = line.split()
        if len(parts) < 3:
            break
        try:
            idx = int(parts[0]) - 1
            charge = float(parts[2])
        except ValueError:
            break
        if 0 <= idx < n_atoms:
            charges[idx] = charge

    if any(c is None for c in charges):
        return None
    return charges


def _parse_select_modes(text: str, atoms: list, vibrational_modes: list):
    """
    Parse Gaussian log output produced with ``freq=(SelectNormalModes, SaveNormalModes)``.

    This keyword suppresses the usual ``Frequencies --`` lines and packs mode
    data into the route section.  Frequencies are recovered from the
    ``Vibrational temperatures`` (Kelvin) block.
    """
    import re
    import numpy as np

    n_atoms = len(atoms)
    n_vib = 3 * n_atoms - 6

    # ── 1.  Vibrational temperatures → frequencies (cm⁻¹) ──────────────
    K_TO_CM1 = 0.695028
    freqs = []
    lines = text.splitlines()

    for i, line in enumerate(lines):
        if "Vibrational temperatures:" not in line:
            continue
        vals = []
        after = line.split(":", 1)[1].strip()
        if after:
            vals.extend(float(x) for x in after.split())
        for j in range(i + 1, min(i + 20, len(lines))):
            s = lines[j].strip()
            if not s:
                break
            for tok in s.split():
                try:
                    vals.append(float(tok))
                except ValueError:
                    pass
            if len(vals) >= n_vib:
                break
        freqs = [v * K_TO_CM1 for v in vals[:n_vib]]
        break

    if not freqs:
        raise ValueError(
            "Could not parse frequencies from Vibrational temperatures."
        )

    # ── 2.  Route section: displacement vectors ────────────────────────
    disp_data = None
    start = text.find("NImag=0")
    if start >= 0:
        bs = text.find("\\\\", start)
        if bs >= 0:
            sep = text.find("\\\\", bs + 2)
            if sep >= 0:
                raw = text[bs + 2:sep]
                flat = re.sub(r"\s+", "", raw)
                parts = flat.split(",")
                vals = []
                for p in parts:
                    if p:
                        try:
                            vals.append(float(p))
                        except ValueError:
                            pass
                if len(vals) == 1485:
                    disp_data = np.array(vals).reshape(27, 55)[:, :54]

    # ── 3.  Build mode objects ─────────────────────────────────────────
    zero = np.zeros((n_atoms, 3))
    n_avail = len(disp_data) if disp_data is not None else 0

    for idx in range(len(freqs)):
        if idx < n_avail:
            displacements = disp_data[idx].reshape(n_atoms, 3)
        else:
            displacements = zero.copy()
        vibrational_modes.append(
            VibrationalMode(
                index=idx + 1,
                frequency=freqs[idx],
                intensity=0.0,
                displacements=displacements,
            )
        )


# ─────────────────────────────────────────────────────────────────────────────
# BOND INFERENCE
# ─────────────────────────────────────────────────────────────────────────────

COVALENT_RADII: Dict[str, float] = {
    "H":0.31,"D":0.31,"T":0.31,"C":0.76,"13C":0.76,"14C":0.76,"N":0.71,"15N":0.71,"O":0.66,"F":0.57,
    "S":1.05,"P":1.07,"Cl":1.02,"Br":1.20,"I":1.39,
    "B":0.82,"Si":1.11,
}

def infer_bonds(mol: Molecule, tol: float = 0.40) -> None:
    atoms = mol.atoms
    existing = {(b.i, b.j) for b in mol.bonds}

    new_bonds = []
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            ri = COVALENT_RADII.get(atoms[i].element, 0.77)
            rj = COVALENT_RADII.get(atoms[j].element, 0.77)
            dist = np.linalg.norm(atoms[i].pos - atoms[j].pos)
            if dist <= ri + rj + tol:
                r_single = ri + rj
                if dist <= r_single * 0.85:
                    order = 3
                elif dist <= r_single * 0.95:
                    order = 2
                else:
                    order = 1
                if (i, j) in existing:
                    for b in mol.bonds:
                        if b.i == i and b.j == j:
                            b.order = order
                            break
                else:
                    new_bonds.append(Bond(i, j, order))

    mol.bonds.extend(new_bonds)


# ─────────────────────────────────────────────────────────────────────────────
# CPK COLOURS
# ─────────────────────────────────────────────────────────────────────────────

CPK_BASE: Dict[str, str] = {
    # Main-group / organic elements (unchanged)
    "H":"#d4d4d4","D":"#fffec7","T":"#fffeab","C":"#444444","13C":"#2f494a","14C":"#2f494a","N":"#2050d0","15N":"#232f8b","O":"#cc1111",
    "F":"#66cc22","S":"#ddcc00","P":"#ff8800","Cl":"#11bb22",
    "Br":"#882200","I":"#660099","B":"#ffaa33","Si":"#8888aa",
    # Noble gases (unchanged)
    "He":"#e0fefe","Ne":"#c2e9ee","Ar":"#a4d4de","Kr":"#86bfce","Xe":"#68aabe","Rn":"#4a95ae","Og":"#2c809e",
    # Poor / post-transition metals (shades of the #abad98 grey; Al & Tl keep it exactly)
    "Al":"#abad98","Ga":"#9a9c89","In":"#a2a490","Sn":"#b4b6a0","Tl":"#abad98","Pb":"#919381","Bi":"#bcbea7","Po":"#898a7a","Nh":"#969886","Fl":"#aeb09b","Mc":"#9d9f8c","Lv":"#828374",
    # Alkali metals (Jmol / CPK colours)
    "Li":"#cc80ff","Na":"#ab5cf2","K":"#8f40d4","Rb":"#702eb0","Cs":"#57178f","Fr":"#420066",
    # Alkaline earth metals (Jmol / CPK colours)
    "Be":"#c2ff00","Mg":"#8aff00","Ca":"#3dff00","Sr":"#00ff00","Ba":"#00c900","Ra":"#007d00",
    # Transition metals (Jmol / CPK colours)
    "Sc":"#e6e6e6","Ti":"#bfc2c7","V":"#a6a6ab","Cr":"#8a99c7","Mn":"#9c7ac7","Fe":"#e06633","Co":"#f090a0","Ni":"#50d050","Cu":"#c88033","Zn":"#7d80b0",
    "Y":"#94ffff","Zr":"#94e0e0","Nb":"#73c2c9","Mo":"#54b5b5","Tc":"#3b9e9e","Ru":"#248f8f","Rh":"#0a7d8c","Pd":"#006985","Ag":"#c0c0c0","Cd":"#ffd98f",
    "Hf":"#4dc2ff","Ta":"#4da6ff","W":"#2194d6","Re":"#267dab","Os":"#266696","Ir":"#175487","Pt":"#d0d0e0","Au":"#ffd123","Hg":"#b8b8d0",
    "Rf":"#cc0059","Db":"#d1004f","Sg":"#d90045","Bh":"#e00038","Hs":"#e6002e","Mt":"#eb0026",
    # Metalloids / remaining non-metals (Jmol / CPK colours)
    "Ge":"#668f8f","As":"#bd80e3","Se":"#ffa100","Sb":"#9e63b5","Te":"#d47a00","At":"#754f45",
    # Lanthanides (Jmol / CPK colours)
    "La":"#70d4ff","Ce":"#ffffc7","Pr":"#d9ffc7","Nd":"#c7ffc7","Pm":"#a3ffc7","Sm":"#8fffc7","Eu":"#61ffc7","Gd":"#45ffc7","Tb":"#30ffc7","Dy":"#1fffc7","Ho":"#00ff9c","Er":"#00e675","Tm":"#00d452","Yb":"#00bf38","Lu":"#00ab24",
    # Actinides (Jmol / CPK colours)
    "Ac":"#70abfa","Th":"#00baff","Pa":"#00a1ff","U":"#008fff","Np":"#0080ff","Pu":"#006bff","Am":"#545cf2","Cm":"#785ce3","Bk":"#8a4fe3","Cf":"#a136d4","Es":"#b31fd4","Fm":"#b31fba","Md":"#b30da6","No":"#bd0d87","Lr":"#c70066",
}

CPK_DARK: Dict[str, str] = {
    # Main-group / organic elements (unchanged)
    "H":"#888888","D":"#595845","T":"#59583b","C":"#111111","13C":"#101919","14C":"#101919","N":"#0a1a60","15N":"#0c1030","O":"#550000",
    "F":"#224400","S":"#554400","P":"#441100","Cl":"#003300",
    "Br":"#330000","I":"#220033","B":"#664400","Si":"#333344",
    # Noble gases (unchanged)
    "He":"#4e5858","Ne":"#435153","Ar":"#394a4d","Kr":"#2e4248","Xe":"#243b42","Rn":"#19343c","Og":"#0f2c37",
    # Poor / post-transition metals (shades of the grey; Al & Tl keep it exactly)
    "Al":"#3b3c35","Ga":"#3b3b34","In":"#3e3e37","Sn":"#44453d","Tl":"#3b3c35","Pb":"#373831","Bi":"#47483f","Po":"#34342e","Nh":"#393a33","Fl":"#42433b","Mc":"#3c3c35","Lv":"#31322c",
    # Alkali metals
    "Li":"#4d3060","Na":"#40225b","K":"#361850","Rb":"#2a1142","Cs":"#210836","Fr":"#190026",
    # Alkaline earth metals
    "Be":"#496000","Mg":"#346000","Ca":"#176000","Sr":"#006000","Ba":"#004c00","Ra":"#002f00",
    # Transition metals
    "Sc":"#575757","Ti":"#48494b","V":"#3f3f40","Cr":"#343a4b","Mn":"#3b2e4b","Fe":"#552613","Co":"#5b363c","Ni":"#1e4f1e","Cu":"#4c3013","Zn":"#2f3042",
    "Y":"#386060","Zr":"#385555","Nb":"#2b494c","Mo":"#1f4444","Tc":"#163c3c","Ru":"#0d3636","Rh":"#032f35","Pd":"#002732","Ag":"#484848","Cd":"#605236",
    "Hf":"#1d4960","Ta":"#1d3f60","W":"#0c3851","Re":"#0e2f40","Os":"#0e2639","Ir":"#081f33","Pt":"#4f4f55","Au":"#604f0d","Hg":"#45454f",
    "Rf":"#4d0021","Db":"#4f001e","Sg":"#52001a","Bh":"#550015","Hs":"#570011","Mt":"#59000e",
    # Metalloids / remaining non-metals
    "Ge":"#263636","As":"#473056","Se":"#603d00","Sb":"#3c2544","Te":"#502e00","At":"#2c1e1a",
    # Lanthanides
    "La":"#2a5060","Ce":"#60604b","Pr":"#52604b","Nd":"#4b604b","Pm":"#3d604b","Sm":"#36604b","Eu":"#24604b","Gd":"#1a604b","Tb":"#12604b","Dy":"#0b604b","Ho":"#00603b","Er":"#00572c","Tm":"#00501f","Yb":"#004815","Lu":"#00400d",
    # Actinides
    "Ac":"#2a405f","Th":"#004660","Pa":"#003d60","U":"#003660","Np":"#003060","Pu":"#002860","Am":"#1f225b","Cm":"#2d2256","Bk":"#341e56","Cf":"#3d1450","Es":"#440b50","Fm":"#440b46","Md":"#44043f","No":"#470433","Lr":"#4b0026",
}

# Fallback for any element not listed above (e.g. exotic / unrecognised symbols): pink.
DEFAULT_BASE = "#ff77bb"
DEFAULT_DARK = "#602d47"

VDW_RADII: Dict[str, float] = {
    "H":0.53,"D":0.53,"T":0.53,"C":0.77,"13C":0.77,"14C":0.77,"N":0.75,"15N":0.75,"O":0.73,"F":0.71,
    "S":1.02,"P":1.06,"Cl":0.99,"Br":1.14,"I":1.33,
    "B":0.87,"Si":1.10,
}
DEFAULT_VDW = 0.80


# ─────────────────────────────────────────────────────────────────────────────
# COLOUR HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def hex_to_rgb(h: str) -> Tuple[int,int,int]:
    h = h.lstrip("#")
    return (int(h[0:2],16), int(h[2:4],16), int(h[4:6],16))

def rgb_to_hex(r, g, b) -> str:
    return "#{:02x}{:02x}{:02x}".format(max(0,min(255,int(r))), max(0,min(255,int(g))), max(0,min(255,int(b))))

def lighten(hex_color: str, factor: float) -> str:
    r,g,b = hex_to_rgb(hex_color)
    return rgb_to_hex(r+(255-r)*factor, g+(255-g)*factor, b+(255-b)*factor)

def darken(hex_color: str, factor: float) -> str:
    r,g,b = hex_to_rgb(hex_color)
    return rgb_to_hex(r*(1-factor), g*(1-factor), b*(1-factor))

def auto_dark(base: str) -> str:
    return darken(base, 0.65)

def interpolate_color(c1: str, c2: str, t: float) -> str:
    r1, g1, b1 = hex_to_rgb(c1)
    r2, g2, b2 = hex_to_rgb(c2)
    return rgb_to_hex(r1 + (r2-r1)*t, g1 + (g2-g1)*t, b1 + (b2-b1)*t)

MULLIKEN_NEGATIVE_COLOR = "#c62828"  # red
MULLIKEN_ZERO_COLOR = "#000000"      # black
MULLIKEN_POSITIVE_COLOR = "#2e7d32"  # green

def mulliken_gradient_color(
    charge: float, range_min: float, range_max: float,
    negative_color: str = MULLIKEN_NEGATIVE_COLOR,
    zero_color: str = MULLIKEN_ZERO_COLOR,
    positive_color: str = MULLIKEN_POSITIVE_COLOR,
    center: float = 0.0,
) -> str:
    """
    Diverging colour (negative_color -> zero_color -> positive_color) for a
    Mulliken charge, scaled linearly and independently against ``range_min``
    (<= center) and ``range_max`` (>= center) so that a charge equal to
    ``center`` (by default 0, but typically the mean charge) always maps to
    ``zero_color``. Charges outside [range_min, range_max] clamp to the full
    negative_color/positive_color.
    """
    if charge >= center:
        denom = (range_max - center) if range_max > center else 1e-9
        t = max(0.0, min(1.0, (charge - center) / denom))
        return interpolate_color(zero_color, positive_color, t)
    else:
        denom = (range_min - center) if range_min < center else -1e-9
        t = max(0.0, min(1.0, (charge - center) / denom))
        return interpolate_color(zero_color, negative_color, t)

def default_mulliken_settings(charges) -> tuple:
    """The Mulliken calc's display settings before any change: red at the
    lowest charge, green at the highest, black at the mean, with the
    gradient legend shown on the canvas (not in exports).  The tuple is
    (min, max, center, neg_color, zero_color, pos_color, legend, in_export)."""
    return (min(charges), max(charges), sum(charges) / len(charges),
            MULLIKEN_NEGATIVE_COLOR, MULLIKEN_ZERO_COLOR, MULLIKEN_POSITIVE_COLOR,
            True, False)


def colors_overridden(mol: "Molecule") -> bool:
    """Does Atom.color show something other than the paint?  Then the
    paint is kept in Atom.base_color."""
    return CALC_MULLIKEN in mol.shown_calcs or CALC_PAINT not in mol.shown_calcs


def atom_paint(mol: "Molecule", atom: "Atom") -> Optional[str]:
    """*atom*'s paint (its own color), whatever calcs are shown."""
    return atom.base_color if colors_overridden(mol) else atom.color


def apply_calcs(mol: "Molecule", paints: Optional[List[Optional[str]]] = None) -> None:
    """Set every Atom.color from the calcs shown: the paint over the
    Mulliken colors over the default colors (None).  *paints*: the atoms'
    paint, read before mol.shown_calcs changed (default: read now)."""
    if paints is None:
        paints = [atom_paint(mol, a) for a in mol.atoms]
    over = colors_overridden(mol)
    show_paint = CALC_PAINT in mol.shown_calcs
    charges = mol.mulliken_charges if CALC_MULLIKEN in mol.shown_calcs else None
    if charges is not None and len(charges) != len(mol.atoms):
        charges = None
    st = (mol.calc_settings.get(CALC_MULLIKEN) or default_mulliken_settings(charges)) if charges else None
    for i, (atom, paint) in enumerate(zip(mol.atoms, paints)):
        color = None
        if charges is not None:
            color = mulliken_gradient_color(charges[i], st[0], st[1], st[3], st[4], st[5], st[2])
        if show_paint and paint:
            color = paint
        atom.color = color
        atom.base_color = paint if over else None


def set_shown_calcs(mol: "Molecule", shown) -> None:
    """Show the calcs *shown* (keys of CALC_ORDER), hide the others."""
    paints = [atom_paint(mol, a) for a in mol.atoms]
    mol.shown_calcs = [k for k in CALC_ORDER if k in shown]
    apply_calcs(mol, paints)


def paint_atoms(mol: "Molecule", indices, color: Optional[str]) -> None:
    """Paint the atoms at *indices* with *color* (None: remove their paint),
    showing the Paint calc so the change is seen."""
    paints = [atom_paint(mol, a) for a in mol.atoms]
    for i in indices:
        paints[i] = color
    if CALC_PAINT not in mol.shown_calcs:
        mol.shown_calcs = [k for k in CALC_ORDER if k in mol.shown_calcs or k == CALC_PAINT]
    apply_calcs(mol, paints)


def compute_gradient_stops(
    base: str, dark: str, li: float,
    roughness: float = 1.0,
    edge_fn=None,
):
    if edge_fn is None:
        edge_fn = lambda b, d, l: darken(b, 0.65 * l)
    r = max(0.0, roughness)
    spread = 0.3 + r * 0.7
    hi = max(0.0, 1.0 - r * 0.4)
    ef = max(0.0, 1.0 - r * 0.35)
    p1 = min(0.18 * spread, 0.35)
    p2 = min(0.48 * spread, 0.65)
    p3 = min(0.78 * spread, 0.85)
    return [
        (0.00,  lighten(base, 0.70 * li * hi)),
        (p1,    lighten(base, 0.40 * li * hi)),
        (p2,    lighten(base, 0.15 * li * hi)),
        (p3,    base),
        (1.00,  edge_fn(base, dark, li * ef)),
    ]

# Light position presets: maps name -> (gradient_cx, gradient_cy, Lx, Ly, Lz)
LIGHT_POSITIONS = {
    "top-left":      ("0.33", "0.28",  -0.34, -0.44,  0.83),
    "top":           ("0.50", "0.10",   0.00, -0.50,  0.87),
    "top-right":     ("0.67", "0.28",   0.34, -0.44,  0.83),
    "left":          ("0.10", "0.50",  -0.50,  0.00,  0.87),
    "center":        ("0.50", "0.50",   0.00,  0.00,  1.00),
    "right":         ("0.90", "0.50",   0.50,  0.00,  0.87),
    "bottom-left":   ("0.33", "0.72",  -0.34,  0.44,  0.83),
    "bottom":        ("0.50", "0.90",   0.00,  0.50,  0.87),
    "bottom-right":  ("0.67", "0.72",   0.34,  0.44,  0.83),
}

# ─────────────────────────────────────────────────────────────────────────────
# WRITERS
# ─────────────────────────────────────────────────────────────────────────────

def save_xyz(mol: "Molecule") -> str:
    """Produce standard XYZ string."""
    lines = [str(len(mol.atoms)), mol.name]
    for a in mol.atoms:
        lines.append(f"{a.element:3s} {a.x:12.6f} {a.y:12.6f} {a.z:12.6f}")
    return "\n".join(lines)

def save_gaussian_input(mol: "Molecule") -> str:
    """Produce a basic Gaussian input (.gjf) string."""
    lines = [
        "%nprocshared=4",
        "%mem=4GB",
        f"# p opt freq b3lyp/6-31g(d)",
        "",
        mol.name or chemical_formula(mol) or "Molvector",
        "",
        f"{mol.charge} {spin_multiplicity(mol)}"
    ]
    for a in mol.atoms:
        lines.append(f"{gaussian_atom_label(a.element):3s} {a.x:12.6f} {a.y:12.6f} {a.z:12.6f}")
    lines.append("")  # Gaussian needs trailing blank line
    return "\n".join(lines)

def save_pdb(mol: "Molecule") -> str:
    """Produce a basic PDB string."""
    lines = [f"HEADER    {mol.name[:40]:<40}", f"TITLE     {mol.name}"]
    for i, a in enumerate(mol.atoms):
        serial = (i + 1) % 100000
        line = f"HETATM{serial:5d} {a.element:<3s}  UNL A   1    {a.x:8.3f}{a.y:8.3f}{a.z:8.3f}  1.00  0.00          {base_element(a.element):>2s}"
        lines.append(line)
    
    for b in mol.bonds:
        lines.append(f"CONECT{b.i+1:5d}{b.j+1:5d}")
        
    lines.append("END")
    return "\n".join(lines)

def save_mol(mol: "Molecule") -> str:
    """Produce an MDL Molfile V2000 string."""
    lines = [
        mol.name[:80],
        "  Molvector",
        "",
        f" {len(mol.atoms):3d}{len(mol.bonds):3d}  0  0  0  0  0  0  0  0999 V2000",
    ]
    for a in mol.atoms:
        lines.append(
            f"{a.x:10.4f}{a.y:10.4f}{a.z:10.4f} {base_element(a.element):<3s} 0  0  0  0  0  0  0  0  0  0  0  0"
        )
    for b in mol.bonds:
        bo = 4 if b.order == 5 else b.order if b.order in (1, 2, 3) else 1  # 5: resonance -> aromatic
        # narrow end at b.i; 4 = "either" (wavy). V2000 has no dashed bond.
        stereo = {"wedge": 1, "hash": 6, "wavy": 4}.get(b.stereo, 0)
        lines.append(f"{b.i+1:3d}{b.j+1:3d}{bo:3d}{stereo:3d}  0  0  0")
    # Formal charges: the atoms' own (Text tool, read from a Molfile).  A total
    # charge with no atom to carry it (e.g. read from Gaussian) goes on the
    # first atom(s), so the Molfile still holds the molecule's charge.
    charges = [a.charge for a in mol.atoms]
    rest = mol.charge - sum(charges)
    for i in range(abs(rest) if charges else 0):
        charges[i % len(charges)] += 1 if rest > 0 else -1
    chg_parts = [f"{i+1:4d}{c:4d}" for i, c in enumerate(charges) if c != 0]
    for start in range(0, len(chg_parts), 8):   # M  CHG holds up to 8 pairs
        chunk = chg_parts[start:start + 8]
        lines.append("M  CHG" + f"{len(chunk):3d}" + "".join(chunk))
    iso = [f"{i + 1:4d}{ISOTOPES[a.element][1]:4d}" for i, a in enumerate(mol.atoms) if a.element in ISOTOPES]
    for start in range(0, len(iso), 8):
        chunk = iso[start:start + 8]
        lines.append("M  ISO" + f"{len(chunk):3d}" + "".join(chunk))
    lines.append("M  END")
    return "\n".join(lines) + "\n"


# ─────────────────────────────────────────────────────────────────────────────
# GEOMETRY HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def rotation_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    cx,sx = math.cos(rx),math.sin(rx)
    cy,sy = math.cos(ry),math.sin(ry)
    cz,sz = math.cos(rz),math.sin(rz)
    Rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    Rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
    return Rz @ Ry @ Rx
def center_positions(atoms: List[Atom], origin: Optional[np.ndarray] = None) -> np.ndarray:
    """Atom positions relative to *origin* (default: their centroid), the
    point the 3D view is centred on."""
    if not atoms:
        return np.zeros((0, 3))
    pos = np.array([a.pos for a in atoms])
    return pos - (pos.mean(axis=0) if origin is None else origin)

# ─────────────────────────────────────────────────────────────────────────────
# GROUPS AND FRAGMENTS  (combining molecules: copy/paste, Shift+drop, groups)
# ─────────────────────────────────────────────────────────────────────────────

FRAGMENT_MIME = "application/x-molvector-fragment"


def molecule_groups(mol: "Molecule") -> List[str]:
    """The molecule's group names, in atom-list order."""
    return list(dict.fromkeys(a.group for a in mol.atoms if a.group is not None))


def group_atoms(mol: "Molecule", name: str) -> List[int]:
    return [i for i, a in enumerate(mol.atoms) if a.group == name]


def unique_group_name(mol: "Molecule", base: str) -> str:
    """*base*, or "base 2", "base 3", ... if a group already has that name."""
    taken = set(molecule_groups(mol))
    base = base or "Group"
    if base not in taken:
        return base
    k = 2
    while f"{base} {k}" in taken:
        k += 1
    return f"{base} {k}"


def contiguous_group_order(mol: "Molecule") -> List[int]:
    """An atom order (old indices, new order) in which every group's atoms
    follow each other: each group sits where its first atom is, its atoms in
    their present order; atoms without a group keep their places."""
    blocks: List[List[int]] = []
    where: Dict[str, int] = {}
    for i, a in enumerate(mol.atoms):
        if a.group is None:
            blocks.append([i])
        elif a.group in where:
            blocks[where[a.group]].append(i)
        else:
            where[a.group] = len(blocks)
            blocks.append([i])
    return [i for b in blocks for i in b]


def permute_atoms(mol: "Molecule", order: List[int]) -> Dict[int, int]:
    """Reorder the atom list: new atom k is old atom order[k].  Bonds, ring
    bonds, vibrational displacements and Mulliken charges follow their
    atoms.  Returns {old index: new index}."""
    n = len(mol.atoms)
    assert sorted(order) == list(range(n)), "order must be a permutation"
    new_of = {old: new for new, old in enumerate(order)}
    mol.atoms = [mol.atoms[o] for o in order]
    for b in mol.bonds:
        b.i, b.j = new_of[b.i], new_of[b.j]
    mol.ring_bonds = [{**rb, "atom": new_of[rb["atom"]], "ring": [new_of[k] for k in rb["ring"]]}
                      for rb in mol.ring_bonds]
    for m in mol.vibrational_modes:
        if m.displacements is not None and len(m.displacements) == n:
            m.displacements = np.asarray(m.displacements)[order]
    if mol.mulliken_charges is not None and len(mol.mulliken_charges) == n:
        mol.mulliken_charges = [mol.mulliken_charges[o] for o in order]
    return new_of


def regroup(mol: "Molecule") -> Dict[int, int]:
    """Make every group contiguous in the atom list (permute_atoms)."""
    return permute_atoms(mol, contiguous_group_order(mol))


def delete_atoms(mol: "Molecule", indices) -> Dict[int, int]:
    """Remove atoms *indices* and their bonds.  Returns {old: new} for the
    atoms kept."""
    gone = set(indices)
    keep = [i for i in range(len(mol.atoms)) if i not in gone]
    new_of = {old: new for new, old in enumerate(keep)}
    n = len(mol.atoms)
    mol.atoms = [mol.atoms[i] for i in keep]
    mol.bonds = [b for b in mol.bonds if b.i in new_of and b.j in new_of]
    for b in mol.bonds:
        b.i, b.j = new_of[b.i], new_of[b.j]
    mol.ring_bonds = [{**rb, "atom": new_of[rb["atom"]], "ring": [new_of[k] for k in rb["ring"]]}
                      for rb in mol.ring_bonds
                      if rb["atom"] in new_of and all(k in new_of for k in rb["ring"])]
    for m in mol.vibrational_modes:
        if m.displacements is not None and len(m.displacements) == n:
            m.displacements = np.asarray(m.displacements)[keep]
    if mol.mulliken_charges is not None and len(mol.mulliken_charges) == n:
        mol.mulliken_charges = [mol.mulliken_charges[i] for i in keep]
    return new_of


def connected_atoms(mol: "Molecule", start: int) -> List[int]:
    """The atoms bonded, directly or through others, to atom *start*."""
    nbrs: Dict[int, List[int]] = {}
    for b in mol.bonds:
        nbrs.setdefault(b.i, []).append(b.j)
        nbrs.setdefault(b.j, []).append(b.i)
    seen = {start}
    stack = [start]
    while stack:
        for j in nbrs.get(stack.pop(), []):
            if j not in seen:
                seen.add(j)
                stack.append(j)
    return sorted(seen)


def set_atom_distance(mol: "Molecule", i: int, j: int, length: float) -> bool:
    """Set the distance between atoms *i* and *j* to *length* Å, keeping the
    direction from one to the other.

    Where the i-j bond is all that links them (or nothing does), the smaller
    side slides along it as one rigid body: every angle is kept.  Where they
    are also linked through other atoms (a ring, or not bonded directly),
    each moves half the way with whatever hangs on it alone, and the angles
    of the atoms linking them change.  Returns whether all angles were kept.
    Raises ValueError if the atoms are at the same point."""
    axis = mol.atoms[j].pos - mol.atoms[i].pos
    dist = float(np.linalg.norm(axis))
    if dist < 1e-6:
        raise ValueError("The two atoms are at the same position, so the bond has no direction.")
    shift = axis * (length / dist - 1.0)

    def bonded_without(start, dropped):
        return set(connected_atoms(Molecule("", atoms=mol.atoms, bonds=[b for b in mol.bonds if not dropped(b)]), start))

    pair = {i, j}
    side_i = bonded_without(i, lambda b: {b.i, b.j} == pair)
    side_j = bonded_without(j, lambda b: {b.i, b.j} == pair)
    if j not in side_i:
        if len(side_i) < len(side_j):
            rigid_transform(mol, side_i, shift=-shift)
        else:
            rigid_transform(mol, side_j, shift=shift)
        return True
    # What can't reach the other atom except through this one moves with it
    hang_i = side_i - bonded_without(j, lambda b: i in (b.i, b.j))
    hang_j = side_j - bonded_without(i, lambda b: j in (b.i, b.j))
    rigid_transform(mol, hang_i, shift=-shift / 2)
    rigid_transform(mol, hang_j, shift=shift / 2)
    return False


_FRAGMENT_ATOM_FIELDS = ("color", "label_color", "label_bold", "show_h", "stereo_mark", "charge", "group")


def fragment_to_dict(mol: "Molecule", indices) -> dict:
    """Atoms *indices* of *mol*, with the bonds between them, as plain data
    (the clipboard format of Edit > Copy)."""
    idx = sorted(indices)
    pos = {old: k for k, old in enumerate(idx)}
    atoms = []
    for i in idx:
        a = mol.atoms[i]
        d = {"element": a.element, "x": a.x, "y": a.y, "z": a.z}
        for f in _FRAGMENT_ATOM_FIELDS:
            v = getattr(a, f)
            if v not in (None, False, 0):
                d[f] = v
        atoms.append(d)
    bonds = [{"i": pos[b.i], "j": pos[b.j], "order": b.order,
              **({"stereo": b.stereo} if b.stereo else {})}
             for b in mol.bonds if b.i in pos and b.j in pos]
    return {"format": "molvector-fragment", "version": 1, "name": mol.name,
            "atoms": atoms, "bonds": bonds}


def fragment_from_dict(data: dict) -> "Molecule":
    """Inverse of fragment_to_dict; raises ValueError on malformed data."""
    if not isinstance(data, dict) or data.get("format") != "molvector-fragment":
        raise ValueError("not a Molvector fragment")
    atoms = []
    for d in data.get("atoms", []):
        a = Atom(str(d["element"]), float(d["x"]), float(d["y"]), float(d["z"]))
        for f in _FRAGMENT_ATOM_FIELDS:
            if f in d:
                setattr(a, f, d[f])
        atoms.append(a)
    bonds = []
    for d in data.get("bonds", []):
        b = Bond(int(d["i"]), int(d["j"]), int(d.get("order", 1)), d.get("stereo"))
        if not (0 <= b.i < len(atoms) and 0 <= b.j < len(atoms)):
            raise ValueError("fragment bond refers to a missing atom")
        bonds.append(b)
    return Molecule(str(data.get("name", "")), atoms=atoms, bonds=bonds)


def merge_fragment(mol: "Molecule", frag: "Molecule", group: Optional[str] = None) -> List[int]:
    """Append *frag*'s atoms and bonds to *mol* (positions as they are) and
    return the new atoms' indices.  With *group*, they all join that group;
    groups the fragment brings are renamed if *mol* already has them."""
    base = len(mol.atoms)
    n_old = base
    renames: Dict[str, str] = {}
    for a in frag.atoms:
        a = Atom(a.element, a.x, a.y, a.z, color=a.color, label_color=a.label_color,
                 label_bold=a.label_bold, show_h=a.show_h, stereo_mark=a.stereo_mark,
                 charge=a.charge, group=a.group)
        if group is not None:
            a.group = group
        elif a.group is not None:
            if a.group not in renames:
                renames[a.group] = unique_group_name(mol, a.group)
            a.group = renames[a.group]
        mol.atoms.append(a)
    for b in frag.bonds:
        mol.bonds.append(Bond(b.i + base, b.j + base, b.order, b.stereo))
    n_new = len(mol.atoms)
    # Keep per-atom calculation data the right length (the new atoms have none)
    for m in mol.vibrational_modes:
        if m.displacements is not None and len(m.displacements) == n_old:
            m.displacements = np.vstack([np.asarray(m.displacements), np.zeros((n_new - n_old, 3))])
    if mol.mulliken_charges is not None and len(mol.mulliken_charges) == n_old:
        mol.mulliken_charges = list(mol.mulliken_charges) + [0.0] * (n_new - n_old)
    return list(range(base, n_new))


def rigid_transform(mol: "Molecule", indices, rot: Optional[np.ndarray] = None,
                    pivot: Optional[np.ndarray] = None,
                    shift: Optional[np.ndarray] = None) -> None:
    """Move atoms *indices* as one rigid body: rotate them by *rot* about
    *pivot*, then translate them by *shift*.  Distances and angles inside
    the set never change."""
    for i in indices:
        a = mol.atoms[i]
        p = a.pos
        if rot is not None:
            p = pivot + rot @ (p - pivot)
        if shift is not None:
            p = p + shift
        a.x, a.y, a.z = float(p[0]), float(p[1]), float(p[2])


# Conjugate-gradient steps between two progress reports of optimize_geometry
_OPT_PROGRESS_CHUNK = 10

@_ob_locked
def optimize_geometry(mol: Molecule, max_steps: int = 500, tol: float = 0.01,
                      fixed_indices: List[int] = None, k_bond: float = None, k_rep: float = None,
                      progress=None):
    """
    Geometry optimization using OpenBabel's MMFF94s or UFF force field.
    
    Converts the Molvector molecule to OpenBabel's internal representation,
    runs conjugate-gradient minimization, and writes the optimized coordinates
    back.  Automatically picks the best available force field:
      MMFF94s  →  best for organic elements (H,C,N,O,F,S,P,Cl,Br,I)
      UFF      →  fallback, covers the full periodic table
    
    Parameters
    ----------
    mol : Molecule
    max_steps : int
        Maximum conjugate-gradient iterations (default 500; ~0.3-0.7 ms total).
    tol : float
        Convergence threshold (kept for backward compatibility; OpenBabel uses
        its own internal convergence criteria).
    fixed_indices : list of int, optional
        Atom indices (0-based) that should remain frozen.
    k_bond, k_rep : ignored
        Legacy parameters accepted for backward-compatible call sites.
    progress : callable, optional
        Called as progress(steps_done, max_steps) while minimizing (which
        then runs in chunks of _OPT_PROGRESS_CHUNK steps).

    Returns
    -------
    int
        Number of iterations taken (approximate).
    """
    if not mol.atoms or not ensure_openbabel():
        return 0
    if len(mol.atoms) < 2:
        return 0

    import os
    from openbabel import openbabel as ob

    n = len(mol.atoms)

    # ── 2. Build OBMol ────────────────────────────────────────────────────
    obmol = ob.OBMol()
    obmol.SetDimension(3)

    for a in mol.atoms:
        oba = obmol.NewAtom()
        oba.SetAtomicNum(_SYM_TO_Z.get(a.element, 6))
        oba.SetVector(a.x, a.y, a.z)

    # Bond-order translation map
    # Molvector uses 5 for aromatic/resonance bonds.
    # For MMFF94s we convert to alternating 1/2 (Kekulé pattern) which OB
    # will auto-detect as aromatic during setup.
    _kekule_prepass(mol, obmol)

    # Translate remaining bonds (order 1/2/3 directly)
    for b in mol.bonds:
        if b.order in (1, 2, 3):
            obmol.AddBond(int(b.i) + 1, int(b.j) + 1, int(b.order))

    obmol.SetTotalCharge(mol.charge)

    # ── 3. Select and set up force field ──────────────────────────────────
    ff = None
    ff_name = "MMFF94s"
    with _suppress_ob_stderr():
        ff = ob.OBForceField.FindForceField(ff_name)
        if ff is None or not ff.Setup(obmol):
            ff = ob.OBForceField.FindForceField("UFF")
            ff_name = "UFF"
            if ff is None or not ff.Setup(obmol):
                raise RuntimeError(
                    "Force field setup failed.  UFF.prm was found at\n"
                    f"  {os.environ.get('BABEL_DATADIR', '?')}\n"
                    "but the force field could not initialise for this molecule.\n"
                    "Try:  pip install --force-reinstall openbabel-wheel"
                )

        if fixed_indices:
            for idx in fixed_indices:
                ff.SetFixAtom(int(idx) + 1)  # OB is 1-indexed

        # ── 4. Optimize ───────────────────────────────────────────────────
        if progress is None:
            ff.ConjugateGradients(int(max_steps))
        else:
            # Same minimization, in chunks so the caller can show progress
            total = int(max_steps)
            done = 0
            ff.ConjugateGradientsInitialize(total)
            progress(0, total)
            while done < total:
                n_chunk = min(_OPT_PROGRESS_CHUNK, total - done)
                converged = not ff.ConjugateGradientsTakeNSteps(n_chunk)
                done = total if converged else done + n_chunk
                progress(done, total)

    # ── 5. Read back coordinates ──────────────────────────────────────────
    ff.GetCoordinates(obmol)
    for i in range(n):
        oba = obmol.GetAtom(i + 1)
        mol.atoms[i].x = oba.GetX()
        mol.atoms[i].y = oba.GetY()
        mol.atoms[i].z = oba.GetZ()

    return int(max_steps)


@_ob_locked
def calculate_dipole_moment(mol: Molecule):
    """
    Estimate the dipole moment using EEM partial charges via OpenBabel.

    The Electronegativity Equalization Method (EEM) distributes partial
    charges so that each atom reaches a common electronegativity, then the
    dipole moment is computed relative to the centre of mass.

    Returns
    -------
    tuple (dipole_vector, dipole_magnitude, atom_charges)
        dipole_vector   : np.ndarray of shape (3,) — (μx, μy, μz) in Debye
        dipole_magnitude: float — |μ| in Debye
        atom_charges    : list of (element, charge) tuples

    Returns (None, None, None) when OpenBabel is unavailable or the
    molecule is empty.
    """
    if not mol.atoms or not ensure_openbabel():
        return None, None, None
    if len(mol.atoms) < 2:
        return None, None, None

    import os
    from openbabel import openbabel as ob

    n = len(mol.atoms)

    # ── 1. Build OBMol ────────────────────────────────────────────────────
    obmol = ob.OBMol()
    obmol.SetDimension(3)

    for a in mol.atoms:
        oba = obmol.NewAtom()
        oba.SetAtomicNum(_SYM_TO_Z.get(a.element, 6))
        oba.SetVector(a.x, a.y, a.z)

    _kekule_prepass(mol, obmol)

    for b in mol.bonds:
        if b.order in (1, 2, 3):
            obmol.AddBond(int(b.i) + 1, int(b.j) + 1, int(b.order))

    if obmol.NumBonds() == 0:
        obmol.ConnectTheDots()

    obmol.SetTotalCharge(mol.charge)

    # ── 2. Compute EEM partial charges ────────────────────────────────────
    with _suppress_ob_stderr():
        charge_model = ob.OBChargeModel.FindType("eem")
        if charge_model is None:
            return None, None, None
        if not charge_model.ComputeCharges(obmol):
            return None, None, None

    # ── 3. Extract charges and centre of mass ────────────────────────────
    charges = []
    com = np.zeros(3)
    total_mass = 0.0
    for i in range(n):
        oba = obmol.GetAtom(i + 1)
        q = oba.GetPartialCharge()
        elem = mol.atoms[i].element
        charges.append((elem, q))
        mass = ATOMIC_MASSES.get(elem, 0.0)
        com += mass * np.array([mol.atoms[i].x, mol.atoms[i].y, mol.atoms[i].z])
        total_mass += mass
    if total_mass > 0:
        com /= total_mass

    # ── 4. Dipole moment vector (Debye) ──────────────────────────────────
    DEBYE_PER_EANGSTROM = 4.803204
    mu = np.zeros(3)
    for i in range(n):
        r = np.array([mol.atoms[i].x, mol.atoms[i].y, mol.atoms[i].z]) - com
        mu += charges[i][1] * r
    mu *= DEBYE_PER_EANGSTROM

    return mu, float(np.linalg.norm(mu)), charges


def generate_inchi(mol: Molecule) -> Optional[str]:
    """
    Generate an InChI identifier for *mol* using RDKit (preferred) or
    OpenBabel (fallback).

    Returns the InChI string on success, or ``None`` if conversion fails.
    """
    if not mol.atoms:
        return None

    try:
        return _generate_inchi_rdkit(mol)
    except Exception:
        pass

    if ensure_openbabel():
        try:
            return _generate_inchi_openbabel(mol)
        except Exception:
            pass

    return None


_EXPECTED_VALENCE: Dict[str, int] = {
    "H": 1, "D": 1, "T": 1, "He": 2, "Li": 1, "Be": 2, "B": 3, "C": 4, "13C": 4, "14C": 4, "N": 4, "15N": 4, "O": 2,
    "F": 1, "Ne": 8, "Na": 1, "Mg": 2, "Al": 3, "Si": 4, "P": 5, "S": 6,
    "Cl": 1, "Ar": 8, "K": 1, "Ca": 2, "Fe": 3, "Ni": 2, "Cu": 2,
    "Zn": 2, "Br": 1, "I": 1, "Au": 3, "Hg": 2,
}


def check_valence_issues(mol: Molecule) -> List[str]:
    """Return a list of valence warning strings for atoms in *mol*."""
    issues: List[str] = []

    atom_charges = _formal_charges(mol)

    kek = _kekule_orders(mol)

    for idx, a in enumerate(mol.atoms):
        bond_sum = 0.0
        for b in mol.bonds:
            if b.i == idx or b.j == idx:
                if b.order == 5:
                    k = (b.i, b.j) if b.i < b.j else (b.j, b.i)
                    bond_sum += kek.get(k, 1)
                else:
                    bond_sum += b.order
        expected = _EXPECTED_VALENCE.get(a.element, 4)
        expected -= atom_charges.get(idx, 0)
        if bond_sum > expected:
            issues.append(
                f"{a.element}#{idx + 1}: valence {int(bond_sum)} exceeds expected {expected}"
            )
        elif bond_sum < expected:
            issues.append(
                f"{a.element}#{idx + 1}: valence {int(bond_sum)} is below expected {expected}"
            )
    return issues


def _formal_charges(mol: Molecule) -> Dict[int, int]:
    """
    Per-atom formal charges: the ones typed on atom labels (Atom.charge)
    when there are any, with whatever net charge they leave unexplained on
    the first heavy atom; otherwise the whole Molecule.charge there.
    """
    charges = {i: a.charge for i, a in enumerate(mol.atoms) if getattr(a, "charge", 0)}
    rest = mol.charge - sum(charges.values())
    if rest:
        heavy = next((i for i, a in enumerate(mol.atoms) if a.element != "H"), 0)
        charges[heavy] = charges.get(heavy, 0) + rest
    return charges


def _generate_inchi_rdkit(mol: Molecule) -> Optional[str]:
    if native_guard.load("rdkit") is None:
        raise ImportError("RDKit is not available")
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    kek = _kekule_orders(mol)

    rw = Chem.RWMol()
    for i, a in enumerate(mol.atoms):
        rw.AddAtom(Chem.Atom(a.element))
        rw.GetAtomWithIdx(i).SetNumImplicitHs(0)
    for b in mol.bonds:
        if b.order == 5:
            k = (b.i, b.j) if b.i < b.j else (b.j, b.i)
            order = kek.get(k, 1)
        else:
            order = b.order
        btype = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
                 3: Chem.BondType.TRIPLE}.get(order, Chem.BondType.SINGLE)
        rw.AddBond(b.i, b.j, btype)

    for idx, q in _formal_charges(mol).items():
        rw.GetAtomWithIdx(idx).SetFormalCharge(q)

    conf = Chem.Conformer(len(mol.atoms))
    for i, a in enumerate(mol.atoms):
        conf.SetAtomPosition(i, Point3D(a.x, a.y, a.z))
    rw.AddConformer(conf, assignId=True)

    inchi = Chem.MolToInchi(rw)
    if inchi:
        return inchi
    return None


@_ob_locked
def _generate_inchi_openbabel(mol: Molecule) -> Optional[str]:
    import os

    from openbabel import openbabel as ob

    obmol = ob.OBMol()
    obmol.SetDimension(3)

    for a in mol.atoms:
        oba = obmol.NewAtom()
        oba.SetAtomicNum(_SYM_TO_Z.get(a.element, 6))
        oba.SetVector(a.x, a.y, a.z)

    _kekule_prepass(mol, obmol)

    for b in mol.bonds:
        if b.order == 5:
            continue
        obmol.AddBond(b.i + 1, b.j + 1, b.order)

    for idx, q in _formal_charges(mol).items():
        obmol.GetAtom(idx + 1).SetFormalCharge(q)

    obmol.ConnectTheDots()
    obmol.PerceiveBondOrders()

    conv = ob.OBConversion()
    conv.SetOutFormat("inchi")
    with _suppress_ob_stderr():
        inchi = conv.WriteString(obmol).strip()
    return inchi if inchi else None


def _kekule_orders(mol: "Molecule") -> Dict[Tuple[int, int], int]:
    """
    Return a Kekulé bond-order map for resonance (order-5) bonds.

    For each connected component of resonance bonds:
      * **Simple cycle** (every node degree 2): walk around assigning
        alternating bond orders (2, 1, 2, 1, …).
      * **Otherwise** (fused rings, branched): fall back to all-single bonds.

    Returns a dict ``{(i, j): bond_order}`` where ``i < j``.
    """
    res_bonds = [(b.i, b.j) for b in mol.bonds if b.order == 5]
    if not res_bonds:
        return {}

    adj: Dict[int, set] = {}
    for i, j in res_bonds:
        adj.setdefault(i, set()).add(j)
        adj.setdefault(j, set()).add(i)

    def key(a: int, b: int) -> Tuple[int, int]:
        return (a, b) if a < b else (b, a)

    orders: Dict[Tuple[int, int], int] = {}

    visited: set = set()
    for start in adj:
        if start in visited:
            continue

        comp_nodes: List[int] = []
        q = [start]
        visited.add(start)
        while q:
            node = q.pop(0)
            comp_nodes.append(node)
            for nb in adj[node]:
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)

        is_simple_cycle = all(len(adj[n]) == 2 for n in comp_nodes) and len(comp_nodes) >= 3

        if is_simple_cycle:
            cycle: List[int] = []
            prev = -1
            cur = comp_nodes[0]
            while True:
                cycle.append(cur)
                nbs = [nb for nb in adj[cur] if nb != prev]
                if not nbs:
                    break
                nxt = nbs[0]
                if len(cycle) > 1 and nxt == cycle[0]:
                    break
                prev, cur = cur, nxt

            if len(cycle) == len(comp_nodes):
                for idx in range(len(cycle)):
                    a, b = cycle[idx], cycle[(idx + 1) % len(cycle)]
                    k = key(a, b)
                    if k not in orders:
                        if idx < len(cycle) - 1:
                            orders[k] = 2 if idx % 2 == 0 else 1
                        else:
                            orders[k] = 1
        else:
            for a, b in res_bonds:
                if a in comp_nodes or b in comp_nodes:
                    k = key(a, b)
                    if k not in orders:
                        orders[k] = 1

    return orders


def _kekule_prepass(mol: "Molecule", obmol) -> None:
    """
    Convert Molvector order-5 (resonance) bonds into alternating
    single/double (Kekulé pattern) for OpenBabel.

    For each connected component:
      * **Simple cycle** (every node degree 2): walk around assigning
        alternating bond orders (2, 1, 2, 1, …).
      * **Otherwise** (fused rings, branched): fall back to all-single bonds
        (still planar, still works with MMFF94s; bonds ≈1.45 Å instead of
         the delocalised 1.395 Å — acceptable for a builder tool).

    OpenBabel's MMFF94s auto-detects aromaticity from the alternating
    pattern and uses proper delocalised parameters.
    """
    orders = _kekule_orders(mol)
    if not orders:
        return

    for (i, j), bo in orders.items():
        obmol.AddBond(i + 1, j + 1, bo)

def bond_half_line(
    ax:float, ay:float, bx:float, by:float,
    atom_r_px:float, offset:float = 0.0,
) -> Tuple[Optional[Tuple[Tuple[float,float], Tuple[float,float]]], Tuple[float,float]]:
    dx, dy = bx-ax, by-ay
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return None, (0.0, 0.0)
    ux,uy = dx/length, dy/length
    px,py = -uy, ux
    
    cx_a = ax + px*offset; cy_a = ay + py*offset
    cx_b = bx + px*offset; cy_b = by + py*offset
    
    x0 = cx_a + ux*atom_r_px;  y0 = cy_a + uy*atom_r_px
    x1 = (cx_a+cx_b)/2;        y1 = (cy_a+cy_b)/2
    return ((x0, y0), (x1, y1)), (px, py)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN RENDERER
# ─────────────────────────────────────────────────────────────────────────────


def project_molecule(
    mol: Molecule,
    rot: np.ndarray,
    pan_x: float,
    pan_y: float,
    canvas_w: int,
    canvas_h: int,
    scale: float,
    atom_scale: float,
    origin: Optional[np.ndarray] = None,
) -> Tuple[List[Tuple[float, float, float, float]], List[Tuple[float, float, float, float, float, int]]]:
    """
    Project 3D molecule to 2D canvas coordinates.
    Returns:
      atom_projs: list of (px, py, pz, r_px)
      bond_projs: list of (ax, ay, bx, by, z_avg, bond_idx)
    *origin*: the point at the view's centre (default: the atoms' centroid).
    """
    centered = center_positions(mol.atoms, origin)
    cx = canvas_w/2 + pan_x
    cy = canvas_h/2 + pan_y
    CAMERA_Z = 60.0
    
    atom_projs = []
    for i, atom in enumerate(mol.atoms):
        rp = rot @ centered[i]
        elem = atom.element
        vdw  = VDW_RADII.get(elem, DEFAULT_VDW)
        z_factor = CAMERA_Z / (CAMERA_Z - rp[2]) if (CAMERA_Z - rp[2]) != 0 else 1.0
        r_px = vdw * scale * atom_scale * z_factor
        px = cx + rp[0] * scale * z_factor
        py = cy - rp[1] * scale * z_factor
        atom_projs.append((px, py, rp[2], r_px))
        
    bond_projs = []
    for i, bond in enumerate(mol.bonds):
        pA, pB = atom_projs[bond.i], atom_projs[bond.j]
        bond_projs.append((pA[0], pA[1], pB[0], pB[1], (pA[2] + pB[2])/2, i))
        
    return atom_projs, bond_projs

def render_molecule(
    mol: Molecule,
    rot_x: float = 0.0,
    rot_y: float = 0.0,
    rot_z: float = 0.0,
    rot_matrix_override: Optional[np.ndarray] = None,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
    canvas_w: int = 700,
    canvas_h: int = 600,
    scale: float = 110.0,
    atom_scale: float = 0.8,
    bond_width_px: float = 10.0,
    background: str = "#0a0a12",
    color_overrides: Optional[Dict[str, str]] = None,
    output_path: Optional[str] = "molecule.svg",
    export_mode: bool = False,
    vectors: Optional[List[Tuple[int, float, float, float, str]]] = None,
    active_vectors: Optional[np.ndarray] = None,
    selected_indices: Optional[set] = None,
    animation_phase: float = 0.0,
    animation_amplitude: float = 0.0,
    bond_style: str = "gradient",
    bond_color: str = "#444444",
    atom_border_mode: str = "scaled",
    atom_border_scale: float = 1.04,
    atom_border_width: float = 2.0,
    lighting_intensity: float = 1.0,
    light_position: str = "top-left",
    roughness: float = 1.0,
    atom_lighting_intensity: Optional[float] = None,
    atom_roughness: Optional[float] = None,
    show_axes: bool = False,
    show_principal_axes: bool = False,
    axes_position: str = "bottom-left",
    principal_axes_position: str = "bottom-left",
    axes_rot_override: Optional[np.ndarray] = None,
    m_normal_override: Optional[np.ndarray] = None,
    fast_render: bool = False,
    svg_prefix: Optional[str] = None,
    cached_grad_stops: Optional[Dict[str, list]] = None,
    mulliken_legend: Optional[Tuple[float, float, float, str, str, str]] = None,
    mulliken_legend_in_export: bool = False,
    atom_numbers: Optional[Dict[int, str]] = None,
    view_origin: Optional[np.ndarray] = None,
) -> str:

    rot = rot_matrix_override if rot_matrix_override is not None \
          else rotation_matrix(rot_x, rot_y, rot_z)

    # lighting_intensity / roughness shade the bonds; the atom_* pair shades
    # the atoms (falling back to the bond values when not given).
    if atom_lighting_intensity is None:
        atom_lighting_intensity = lighting_intensity
    if atom_roughness is None:
        atom_roughness = roughness

    if light_position not in LIGHT_POSITIONS:
        light_position = "top-left"
    grad_cx, grad_cy, Lx, Ly, Lz = LIGHT_POSITIONS[light_position]

    base_colors = dict(CPK_BASE)
    dark_colors  = dict(CPK_DARK)
    if color_overrides:
        for elem, col in color_overrides.items():
            base_colors[elem] = col
            dark_colors[elem]  = auto_dark(col)

    # Per-atom custom colors (overrides element & color_overrides)
    _atom_custom_keys: Dict[int, str] = {}
    for idx, atom in enumerate(mol.atoms):
        if atom.color:
            key = f"_cust{idx}"
            _atom_custom_keys[idx] = key
            base_colors[key] = atom.color
            dark_colors[key] = auto_dark(atom.color)

    centered = center_positions(mol.atoms, view_origin)
    cx = canvas_w/2 + pan_x
    cy = canvas_h/2 + pan_y

    CAMERA_Z = 60.0
    
    proj = []
    for i, atom in enumerate(mol.atoms):
        pos = centered[i]
        if animation_amplitude > 0 and active_vectors is not None:
            # Oscillation: pos + vector * amp * sin(phase)
            pos = pos + active_vectors[i] * animation_amplitude * math.sin(animation_phase)
            
        rp   = rot @ pos
        elem = atom.element
        vdw  = VDW_RADII.get(elem, DEFAULT_VDW)
        
        z_factor = CAMERA_Z / (CAMERA_Z - rp[2]) if (CAMERA_Z - rp[2]) != 0 else 1.0
        
        r_px = vdw * scale * atom_scale * z_factor
        # Safety clipping
        r_px = max(0.1, min(1000.0, r_px))
        if not math.isfinite(r_px): r_px = 10.0
        
        px_coord = cx + rp[0] * scale * z_factor
        py_coord = cy - rp[1] * scale * z_factor
        
        proj.append((px_coord, py_coord, rp[2], r_px))

    dwg  = svgwrite.Drawing(output_path or "__mem__", size=(canvas_w, canvas_h))
    defs = dwg.defs
    
    # Use a random prefix for all IDs to prevent collisions in Inkscape
    prefix = svg_prefix or "".join(random.choices(string.ascii_lowercase + string.digits, k=4))
    if not export_mode:
        dwg.add(dwg.rect(insert=(0,0), size=(canvas_w,canvas_h), fill=background))

    _grad_added: set = set()

    def ensure_grad(elem: str) -> str:
        gid = f"sph_{elem}_{prefix}"
        if gid in _grad_added:
            return gid
        _grad_added.add(gid)
        base = base_colors.get(elem, DEFAULT_BASE)
        dark = dark_colors.get(elem, DEFAULT_DARK)
        li = atom_lighting_intensity
        # Keyed by everything the stops depend on, so a cache shared across
        # renders never serves stops from older lighting / colour settings.
        cache_key = (elem, base, dark, li, atom_roughness)
        cached = (cached_grad_stops or {}).get(cache_key)
        if cached is not None:
            g = dwg.radialGradient(id=gid, center=(grad_cx, grad_cy), r="0.68")
            g["fx"]=grad_cx; g["fy"]=grad_cy
            g["gradientUnits"] = "objectBoundingBox"
            for pct, color in cached:
                g.add_stop_color(f"{pct*100:.1f}%", color, 1.0)
            defs.add(g)
            return gid
        g = dwg.radialGradient(id=gid, center=(grad_cx, grad_cy), r="0.68")
        g["fx"]=grad_cx; g["fy"]=grad_cy
        g["gradientUnits"] = "objectBoundingBox"
        stops = compute_gradient_stops(base, dark, li, atom_roughness)
        for pct, color in stops:
            g.add_stop_color(f"{pct*100:.1f}%", color, 1.0)
        defs.add(g)
        if cached_grad_stops is not None:
            cached_grad_stops[cache_key] = stops
        return gid

    if not fast_render:
        for idx, atom in enumerate(mol.atoms):
            key = _atom_custom_keys.get(idx, atom.element)
            ensure_grad(key)

    # SVD to find best-fit molecule plane normal
    if m_normal_override is not None:
        M_normal = m_normal_override
    elif len(centered) >= 3:
        U, S, Vt = np.linalg.svd(centered - centered.mean(axis=0))
        M_normal = Vt[-1]
    else:
        M_normal = np.array([0.0, 0.0, 1.0])

    draw_list = []
    for bi, bond in enumerate(mol.bonds):
        ai,aj = bond.i,bond.j
        A_orig = centered[ai]
        B_orig = centered[aj]
        
        if animation_amplitude > 0 and active_vectors is not None:
            A_orig = A_orig + active_vectors[ai] * animation_amplitude * math.sin(animation_phase)
            B_orig = B_orig + active_vectors[aj] * animation_amplitude * math.sin(animation_phase)

        u_3D = B_orig - A_orig
        u_len = np.linalg.norm(u_3D)
        
        rp_A_orig = rot @ A_orig
        rp_B_orig = rot @ B_orig
        orig_az = rp_A_orig[2]
        orig_bz = rp_B_orig[2]
        
        dir_3D = np.cross(M_normal, u_3D)
        if np.linalg.norm(dir_3D) < 1e-6:
            fallback = np.array([1.0, 0.0, 0.0])
            if np.linalg.norm(np.cross(u_3D, fallback)) < 1e-6:
                fallback = np.array([0.0, 1.0, 0.0])
            dir_3D = np.cross(fallback, u_3D)
        dir_3D = dir_3D / np.linalg.norm(dir_3D)
        
        # Bond surface offset in Angstroms (push to sphere surface in 3D)
        if u_len > 1e-6:
            u_hat = u_3D / u_len
            vdw_A = VDW_RADII.get(mol.atoms[ai].element, DEFAULT_VDW)
            vdw_B = VDW_RADII.get(mol.atoms[aj].element, DEFAULT_VDW)
            surf_off_A = vdw_A * atom_scale
            surf_off_B = vdw_B * atom_scale
        else:
            u_hat = np.array([0.0, 0.0, 0.0])
            surf_off_A = 0.0
            surf_off_B = 0.0
        
        # Bond width offset in Angstroms
        hw_angstrom = bond_width_px / 110.0
        
        if bond.order == 1:
            offsets = [0.0]
            indiv_hw_angstrom = hw_angstrom
        elif bond.order == 2:
            offsets = [-hw_angstrom * 1.1, hw_angstrom * 1.1]
            indiv_hw_angstrom = hw_angstrom * 0.6
        elif bond.order == 5:
            offsets = [0.0]
            indiv_hw_angstrom = hw_angstrom
        else:
            offsets = [-hw_angstrom * 2.0, 0.0, hw_angstrom * 2.0]
            indiv_hw_angstrom = hw_angstrom * 0.5
            
        if export_mode:
            surf_off_A -= indiv_hw_angstrom * 0.5
            surf_off_B -= indiv_hw_angstrom * 0.5
            
        if u_len > 1e-6 and u_len <= surf_off_A + surf_off_B:
            continue
        
        for o_idx, offset_A in enumerate(offsets):
            A_offset = A_orig + offset_A * dir_3D + u_hat * surf_off_A
            B_offset = B_orig + offset_A * dir_3D - u_hat * surf_off_B
            
            rpA = rot @ A_offset
            rpB = rot @ B_offset
            
            zA_factor = CAMERA_Z / (CAMERA_Z - rpA[2]) if (CAMERA_Z - rpA[2]) != 0 else 1.0
            zB_factor = CAMERA_Z / (CAMERA_Z - rpB[2]) if (CAMERA_Z - rpB[2]) != 0 else 1.0
            
            ax, ay, az = cx + rpA[0]*scale*zA_factor, cy - rpA[1]*scale*zA_factor, rpA[2]
            bx, by, bz = cx + rpB[0]*scale*zB_factor, cy - rpB[1]*scale*zB_factor, rpB[2]
            
            avg_z_factor = (zA_factor + zB_factor) / 2.0
            # Safety: Ensure width is positive and finite
            indiv_hw_px = max(0.1, min(100.0, indiv_hw_angstrom * scale * avg_z_factor))
            if not math.isfinite(indiv_hw_px): indiv_hw_px = 1.0
            
            bdx = bx - ax
            bdy = by - ay
            bond_len_2d = math.hypot(bdx, bdy)
            if bond_len_2d < 0.01:
                continue
            ux_bond = bdx / bond_len_2d
            uy_bond = bdy / bond_len_2d
            px = -uy_bond
            py = ux_bond

            if fast_render:
                z_sort = (orig_az + orig_bz) / 2.0
                if bond_style in ("grey", "unicolor"):
                    flat_col = bond_color
                else:
                    flat_col = base_colors.get(_atom_custom_keys.get(ai, mol.atoms[ai].element), DEFAULT_BASE)
                draw_list.append((z_sort, 0, ("bond_flat", (ax, ay, bx, by), px, py, indiv_hw_px, flat_col)))
                continue

            if bond_style in ("grey", "unicolor"):
                base = bond_color
                dark = auto_dark(bond_color)
                z_sort = (orig_az + orig_bz) / 2.0
                pts = ((ax, ay), (bx, by))
                b_id = f"b_{bi}_{o_idx}_{prefix}"
                draw_list.append((z_sort, 0, ("bond_half", pts, px, py, indiv_hw_px, b_id, base, dark)))
            elif bond_style in ("match", "splitted"):
                keyA = _atom_custom_keys.get(ai, mol.atoms[ai].element)
                keyB = _atom_custom_keys.get(aj, mol.atoms[aj].element)
                base_A = base_colors.get(keyA, DEFAULT_BASE)
                base_B = base_colors.get(keyB, DEFAULT_BASE)
                dark_A = dark_colors.get(keyA, DEFAULT_DARK)
                dark_B = dark_colors.get(keyB, DEFAULT_DARK)
                z_sort = (orig_az + orig_bz) / 2.0
                overlap = 0.04
                # A-side half (extends slightly past midpoint)
                tA0, tA1 = 0.0, 0.5 + overlap * 0.5
                rpA_A = rpA * (1.0 - tA0) + rpB * tA0
                rpB_A = rpA * (1.0 - tA1) + rpB * tA1
                zA_A = CAMERA_Z / max(1e-6, CAMERA_Z - rpA_A[2]) if rpA_A[2] < CAMERA_Z else CAMERA_Z / 1e-6
                zB_A = CAMERA_Z / max(1e-6, CAMERA_Z - rpB_A[2]) if rpB_A[2] < CAMERA_Z else CAMERA_Z / 1e-6
                sAx = cx + rpA_A[0] * scale * zA_A; sAy = cy - rpA_A[1] * scale * zA_A
                eAx = cx + rpB_A[0] * scale * zB_A; eAy = cy - rpB_A[1] * scale * zB_A
                seg_bdx = eAx - sAx; seg_bdy = eAy - sAy
                seg_len = math.hypot(seg_bdx, seg_bdy)
                if seg_len >= 0.01:
                    ux = seg_bdx / seg_len; uy = seg_bdy / seg_len
                    ppx, ppy = -uy, ux
                    avg_z = (zA_A + zB_A) * 0.5
                    hw = max(0.1, min(100.0, indiv_hw_angstrom * scale * avg_z))
                    if not math.isfinite(hw): hw = 1.0
                    draw_list.append((z_sort, 0, ("bond_half", ((sAx,sAy),(eAx,eAy)), ppx, ppy, hw, f"b_{bi}_{o_idx}_A_{prefix}", base_A, dark_A)))
                # B-side half (starts slightly before midpoint)
                tB0, tB1 = 0.5 - overlap * 0.5, 1.0
                rpA_B = rpA * (1.0 - tB0) + rpB * tB0
                rpB_B = rpA * (1.0 - tB1) + rpB * tB1
                zA_B = CAMERA_Z / max(1e-6, CAMERA_Z - rpA_B[2]) if rpA_B[2] < CAMERA_Z else CAMERA_Z / 1e-6
                zB_B = CAMERA_Z / max(1e-6, CAMERA_Z - rpB_B[2]) if rpB_B[2] < CAMERA_Z else CAMERA_Z / 1e-6
                sBx = cx + rpA_B[0] * scale * zA_B; sBy = cy - rpA_B[1] * scale * zA_B
                eBx = cx + rpB_B[0] * scale * zB_B; eBy = cy - rpB_B[1] * scale * zB_B
                seg_bdx = eBx - sBx; seg_bdy = eBy - sBy
                seg_len = math.hypot(seg_bdx, seg_bdy)
                if seg_len >= 0.01:
                    ux = seg_bdx / seg_len; uy = seg_bdy / seg_len
                    ppx, ppy = -uy, ux
                    avg_z = (zA_B + zB_B) * 0.5
                    hw = max(0.1, min(100.0, indiv_hw_angstrom * scale * avg_z))
                    if not math.isfinite(hw): hw = 1.0
                    draw_list.append((z_sort, 0, ("bond_half", ((sBx,sBy),(eBx,eBy)), ppx, ppy, hw, f"b_{bi}_{o_idx}_B_{prefix}", base_B, dark_B)))
            else:
                keyA = _atom_custom_keys.get(ai, mol.atoms[ai].element)
                keyB = _atom_custom_keys.get(aj, mol.atoms[aj].element)
                base_A = base_colors.get(keyA, DEFAULT_BASE)
                base_B = base_colors.get(keyB, DEFAULT_BASE)
                dark_A = dark_colors.get(keyA, DEFAULT_DARK)
                dark_B = dark_colors.get(keyB, DEFAULT_DARK)
                z_sort = (orig_az + orig_bz) / 2.0
                pts = ((ax, ay), (bx, by))
                b_id = f"b_{bi}_{o_idx}_{prefix}"
                draw_list.append((z_sort, 0, ("bond_gradient", pts, px, py, indiv_hw_px, b_id, base_A, dark_A, base_B, dark_B)))

    for idx,atom in enumerate(mol.atoms):
        ax,ay,az,ar = proj[idx]
        key = _atom_custom_keys.get(idx, atom.element)
        base = base_colors.get(key, DEFAULT_BASE)
        dark = dark_colors.get(key, DEFAULT_DARK)
        is_sel = selected_indices and idx in selected_indices
        if fast_render:
            draw_list.append((az, 1, ("atom_flat",ax,ay,ar,base,dark,atom.element,is_sel)))
        else:
            gid  = ensure_grad(key)
            draw_list.append((az, 1, ("atom",ax,ay,ar,gid,base,dark,atom.element,is_sel)))
        if atom_numbers and idx in atom_numbers:
            # Right over its own atom (priority 2: not flipped for export), so
            # atoms in front hide it as they hide the atom.
            draw_list.append((az, 2, ("atom_number", ax, ay, ar, atom_numbers[idx])))

    # Add vectors (e.g. vibrational displacements)
    if vectors:
        # Vector format: (atom_idx, dx, dy, dz, color)
        for ai, vx, vy, vz, vcol in vectors:
            A_orig = centered[ai]
            if animation_amplitude > 0 and active_vectors is not None:
                A_orig = A_orig + active_vectors[ai] * animation_amplitude * math.sin(animation_phase)
            B_orig = A_orig + np.array([vx, vy, vz])
            
            rpA = rot @ A_orig
            rpB = rot @ B_orig
            
            zA_factor = CAMERA_Z / (CAMERA_Z - rpA[2]) if (CAMERA_Z - rpA[2]) != 0 else 1.0
            zB_factor = CAMERA_Z / (CAMERA_Z - rpB[2]) if (CAMERA_Z - rpB[2]) != 0 else 1.0
            
            ax, ay, az = cx + rpA[0]*scale*zA_factor, cy - rpA[1]*scale*zA_factor, rpA[2]
            bx, by, bz = cx + rpB[0]*scale*zB_factor, cy - rpB[1]*scale*zB_factor, rpB[2]
            
            # Simple arrow: line + triangle at the tip
            draw_list.append((max(az, bz), 2, ("vector", ax, ay, bx, by, vcol)))

    if export_mode:
        draw_list = [(z, 1 - p if p < 2 else p, item) for z, p, item in draw_list]
    draw_list.sort(key=lambda x:(x[0],x[1]))

    molecule_group = dwg.g(id="molecule")
    for _,__,item in draw_list:
        kind = item[0]
        if kind == "bond_flat":
            _, (x0, y0, x1, y1), px, py, hw, flat_col = item
            dx = x1 - x0
            dy = y1 - y0
            length = math.hypot(dx, dy)
            if length > 0:
                ux = dx / length
                uy = dy / length
                x0_r = x0 - ux * hw
                y0_r = y0 - uy * hw
                x1_r = x1 + ux * hw
                y1_r = y1 + uy * hw
            else:
                x0_r, y0_r = x0, y0
                x1_r, y1_r = x1, y1
            rw = math.hypot(x1_r - x0_r, y1_r - y0_r)
            if rw < 0.01:
                continue
            rx = (x0_r + x1_r) / 2
            ry = (y0_r + y1_r) / 2
            angle = math.degrees(math.atan2(-px, py))
            molecule_group.add(dwg.rect(
                insert=(-rw / 2, -hw),
                size=(rw, hw * 2),
                rx=hw, ry=hw,
                fill=flat_col, stroke="none",
                transform=f"translate({rx:.1f},{ry:.1f}) rotate({angle:.1f})"
            ))
        elif kind == "bond_half":
            _, pts, px, py, indiv_hw, b_id, base, dark = item
            
            A = px * Lx + py * Ly
            I_max = math.hypot(A, Lz)
            if I_max == 0: I_max = 1e-6
            
            def get_color_from_ratio(r: float) -> str:
                d = 1.0 - r
                li = lighting_intensity
                stops = compute_gradient_stops(
                    base, dark, li, roughness,
                    edge_fn=lambda b, d, l: interpolate_color(b, d, l))
                if d <= 0: return stops[0][1]
                if d >= 1: return stops[-1][1]
                for i in range(len(stops)-1):
                    if stops[i][0] <= d <= stops[i+1][0]:
                        t_ratio = (d - stops[i][0]) / (stops[i+1][0] - stops[i][0])
                        return interpolate_color(stops[i][1], stops[i+1][1], t_ratio)
                return dark

            x0, y0 = pts[0]
            x1, y1 = pts[1]
            hw = indiv_hw

            dx = x1 - x0
            dy = y1 - y0
            length = math.hypot(dx, dy)
            if length > 0:
                ux = dx / length
                uy = dy / length
                x0_r = x0 - ux * hw
                y0_r = y0 - uy * hw
                x1_r = x1 + ux * hw
                y1_r = y1 + uy * hw
            else:
                x0_r, y0_r = x0, y0
                x1_r, y1_r = x1, y1

            rw = math.hypot(x1_r - x0_r, y1_r - y0_r)
            if rw < 0.01:
                continue
            rx = (x0_r + x1_r) / 2
            ry = (y0_r + y1_r) / 2
            angle = math.degrees(math.atan2(-px, py))

            g = dwg.linearGradient(
                id=b_id,
                start=(0.5, 1), end=(0.5, 0),
                gradientUnits="objectBoundingBox"
            )

            for i in range(11):
                v = i / 10.0
                s = 1.0 - 2.0 * v
                intensity = max(0.0, s * A + math.sqrt(max(0.0, 1.0 - s**2)) * Lz)
                ratio = intensity / I_max
                g.add_stop_color(f"{v*100:.1f}%", get_color_from_ratio(ratio), 1.0)
            defs.add(g)

            molecule_group.add(dwg.rect(
                insert=(-rw / 2, -hw),
                size=(rw, hw * 2),
                rx=hw, ry=hw,
                fill=f"url(#{b_id})",
                stroke="none",
                transform=f"translate({rx:.1f},{ry:.1f}) rotate({angle:.1f})"
            ))
        elif kind == "bond_gradient":
            _, pts, px, py, indiv_hw, b_id, base_A, dark_A, base_B, dark_B = item

            def mat_color(base, dark, ratio):
                d = 1.0 - ratio
                li = lighting_intensity
                stops = compute_gradient_stops(
                    base, dark, li, roughness,
                    edge_fn=lambda b, d, l: interpolate_color(b, d, l))
                if d <= 0: return stops[0][1]
                if d >= 1: return stops[-1][1]
                for i in range(len(stops)-1):
                    if stops[i][0] <= d <= stops[i+1][0]:
                        return interpolate_color(stops[i][1], stops[i+1][1], (d - stops[i][0]) / (stops[i+1][0] - stops[i][0]))
                return dark

            x0, y0 = pts[0]; x1, y1 = pts[1]
            hw = indiv_hw
            dx = x1 - x0; dy = y1 - y0
            length = math.hypot(dx, dy)
            if length > 0:
                ux = dx / length; uy = dy / length
                x0_r = x0 - ux * hw; y0_r = y0 - uy * hw
                x1_r = x1 + ux * hw; y1_r = y1 + uy * hw
            else:
                x0_r, y0_r = x0, y0; x1_r, y1_r = x1, y1
            rw = math.hypot(x1_r - x0_r, y1_r - y0_r)
            if rw < 0.01: continue
            rx = (x0_r + x1_r) / 2; ry = (y0_r + y1_r) / 2
            angle = math.degrees(math.atan2(-px, py))

            A_sh = px * Lx + py * Ly
            I_max = math.hypot(A_sh, Lz)
            if I_max == 0: I_max = 1e-6

            # Base layer: gradient along bond axis (A→B at peak brightness)
            g = dwg.linearGradient(
                id=b_id, start=(0, 0.5), end=(1, 0.5),
                gradientUnits="objectBoundingBox"
            )
            num_stops = 21
            for i in range(num_stops):
                t = i / (num_stops - 1)
                ca = mat_color(base_A, dark_A, 1.0)
                cb = mat_color(base_B, dark_B, 1.0)
                g.add_stop_color(f"{t*100:.1f}%", interpolate_color(ca, cb, t), 1.0)
            defs.add(g)

            molecule_group.add(dwg.rect(
                insert=(-rw / 2, -hw), size=(rw, hw * 2),
                rx=hw, ry=hw, fill=f"url(#{b_id})", stroke="none",
                transform=f"translate({rx:.1f},{ry:.1f}) rotate({angle:.1f})"
            ))

            # Overlay: perpendicular 3D shading (darken edges)
            sh_id = f"{b_id}_sh"
            sh_g = dwg.linearGradient(
                id=sh_id, start=(0.5, 1), end=(0.5, 0),
                gradientUnits="objectBoundingBox"
            )
            for i in range(11):
                v = i / 10.0
                s = 1.0 - 2.0 * v
                intensity = max(0.0, s * A_sh + math.sqrt(max(0.0, 1.0 - s**2)) * Lz)
                ratio = intensity / I_max
                sh_g.add_stop_color(f"{v*100:.1f}%", "#000000", (1.0 - ratio) * 0.75 * lighting_intensity)
            defs.add(sh_g)

            molecule_group.add(dwg.rect(
                insert=(-rw / 2, -hw), size=(rw, hw * 2),
                rx=hw, ry=hw, fill=f"url(#{sh_id})", stroke="none",
                transform=f"translate({rx:.1f},{ry:.1f}) rotate({angle:.1f})"
            ))
        elif kind == "atom_flat":
            _, ax, ay, ar, base, dark, elem, is_sel = item
            if is_sel:
                molecule_group.add(dwg.circle(center=(ax,ay), r=ar*1.35, fill="none", stroke="#00aaff", stroke_width=2.0, opacity="0.45"))
                molecule_group.add(dwg.circle(center=(ax,ay), r=ar*1.15, fill="none", stroke="#44ddff", stroke_width=1.2, opacity="0.75"))
            if atom_border_mode == "none":
                pass
            elif atom_border_mode == "constant":
                molecule_group.add(dwg.circle(center=(ax,ay),r=ar+atom_border_width,fill=dark,stroke="none"))
            else:
                molecule_group.add(dwg.circle(center=(ax,ay),r=ar*atom_border_scale,fill=dark,stroke="none"))
            molecule_group.add(dwg.circle(center=(ax,ay),r=ar,fill=base,stroke="none"))
        elif kind == "atom":
            _, ax, ay, ar, gid, base, dark, elem, is_sel = item
            if is_sel:
                molecule_group.add(dwg.circle(center=(ax,ay), r=ar*1.35, fill="none", stroke="#00aaff", stroke_width=2.0, opacity="0.45"))
                molecule_group.add(dwg.circle(center=(ax,ay), r=ar*1.15, fill="none", stroke="#44ddff", stroke_width=1.2, opacity="0.75"))
            if atom_border_mode == "none":
                pass
            elif atom_border_mode == "constant":
                molecule_group.add(dwg.circle(center=(ax,ay),r=ar+atom_border_width,fill=dark,stroke="none"))
            else:  # "scaled"
                molecule_group.add(dwg.circle(center=(ax,ay),r=ar*atom_border_scale,fill=dark,stroke="none"))
            molecule_group.add(dwg.circle(center=(ax,ay),r=ar,fill=f"url(#{gid})",stroke="none"))
        elif kind == "atom_number":
            _, ax, ay, ar, text = item
            # Sized to the atom, white with a dark outline (an outlined copy
            # under the fill — Qt's SVG renderer has no paint-order).
            fs = max(8.0, min(ar * (1.0 if len(text) < 3 else 0.8), 28.0))
            for stroke in (True, False):
                molecule_group.add(dwg.text(
                    text, insert=(ax, ay + fs * 0.35), text_anchor="middle",
                    font_size=f"{fs:.1f}", font_family="Helvetica, Arial, sans-serif",
                    font_weight="bold", fill="#ffffff",
                    **({"stroke": "#000000", "stroke_width": f"{fs * 0.22:.1f}",
                        "stroke_linejoin": "round", "stroke_opacity": 0.75} if stroke else {})))
        elif kind == "vector":
            _, x0, y0, x1, y1, col = item
            # Main line
            molecule_group.add(dwg.line(start=(x0, y0), end=(x1, y1), stroke=col, stroke_width=2.5, stroke_linecap="round"))
            # Arrowhead
            dx, dy = x1-x0, y1-y0
            L = math.hypot(dx, dy)
            if L > 1e-3:
                ux, uy = dx/L, dy/L
                px, py = -uy, ux
                # Points for triangle
                p1 = (x1, y1)
                p2 = (x1 - ux*6 + px*3.5, y1 - uy*6 + py*3.5)
                p3 = (x1 - ux*6 - px*3.5, y1 - uy*6 - py*3.5)
                molecule_group.add(dwg.polygon(points=[p1, p2, p3], fill=col))
    
    molecule_group['id'] = f"mol_{prefix}"
    dwg.add(molecule_group)

    if not export_mode:
        # Bottom left (the top left holds the view's 3D/2D switch), right of
        # the XYZ axes when they are drawn there too.
        name_x = 16
        if show_axes and axes_position.lower().replace(" ", "-") == "bottom-left":
            name_x = 70
        dwg.add(dwg.text(
            mol.name, insert=(name_x, canvas_h - 14),
            font_size=15,font_family="monospace",
            fill="#88ccff",opacity=0.75,
        ))

    if show_axes and not export_mode:
        _ax_rot = axes_rot_override if axes_rot_override is not None else rot
        axis_len = 17.0
        margin = 30
        _ax_pos = axes_position.lower().replace(" ", "-")
        if _ax_pos == "bottom-right":
            origin_x, origin_y = canvas_w - margin, canvas_h - margin
        elif _ax_pos == "top-left":
            origin_x, origin_y = margin, margin
        elif _ax_pos == "top-right":
            origin_x, origin_y = canvas_w - margin, margin
        else:
            origin_x, origin_y = margin, canvas_h - margin
        for vec, col, lbl in [
            (np.array([1,0,0]), "#ff4444", "X"),
            (np.array([0,1,0]), "#44cc44", "Y"),
            (np.array([0,0,1]), "#4488ff", "Z"),
        ]:
            rv = _ax_rot @ vec
            ex = origin_x + rv[0] * axis_len
            ey = origin_y - rv[1] * axis_len
            dwg.add(dwg.line(start=(origin_x, origin_y), end=(ex, ey),
                             stroke="#222222", stroke_width=1.0, stroke_linecap="round"))
            tx = origin_x + rv[0] * (axis_len + 6) - 3
            ty = origin_y - rv[1] * (axis_len + 6) + 3
            dwg.add(dwg.text(lbl, insert=(tx, ty),
                             font_size=8, font_family="monospace",
                             fill=col, font_weight="bold"))

    if show_principal_axes and not export_mode and len(mol.atoms) >= 2:
        coords = np.array([[a.x, a.y, a.z] for a in mol.atoms])
        masses = np.array([ATOMIC_MASSES.get(a.element, 0.0) for a in mol.atoms])
        _, eigvecs = strudel.diagonalize_I_tensor(coords, masses)
        axis_len = 17.0
        margin = 30
        _pa_pos = principal_axes_position.lower().replace(" ", "-")
        if _pa_pos == "bottom-right":
            origin_x, origin_y = canvas_w - margin, canvas_h - margin
        elif _pa_pos == "top-left":
            origin_x, origin_y = margin, margin
        elif _pa_pos == "top-right":
            origin_x, origin_y = canvas_w - margin, margin
        else:
            origin_x, origin_y = margin, canvas_h - margin
        for i, col, lbl in [
            (0, "#ff8800", "a"),
            (1, "#cc44cc", "b"),
            (2, "#00bbbb", "c"),
        ]:
            vec = eigvecs[:, i]
            rv = rot @ vec
            ex = origin_x + rv[0] * axis_len
            ey = origin_y - rv[1] * axis_len
            dwg.add(dwg.line(start=(origin_x, origin_y), end=(ex, ey),
                             stroke="#222222", stroke_width=1.0, stroke_linecap="round",
                             stroke_dasharray="3,2"))
            tx = origin_x + rv[0] * (axis_len + 6) - 3
            ty = origin_y - rv[1] * (axis_len + 6) + 3
            dwg.add(dwg.text(lbl, insert=(tx, ty),
                             font_size=8, font_family="monospace",
                             fill=col, font_weight="bold"))

    if mulliken_legend and (not export_mode or mulliken_legend_in_export):
        range_min, range_max, center, neg_c, zero_c, pos_c = mulliken_legend
        bar_w, bar_h = 140.0, 12.0
        margin = 16.0
        bx = canvas_w - margin - bar_w
        by = canvas_h - margin - bar_h

        span = (range_max - range_min) or 1e-9
        zero_frac = max(0.0, min(1.0, (center - range_min) / span))

        gid = f"mulliken_grad_{prefix}"
        g = dwg.linearGradient(id=gid, start=(0, 0), end=(1, 0))
        g.add_stop_color("0%", neg_c, 1.0)
        g.add_stop_color(f"{zero_frac * 100:.2f}%", zero_c, 1.0)
        g.add_stop_color("100%", pos_c, 1.0)
        defs.add(g)

        dwg.add(dwg.rect(insert=(bx, by), size=(bar_w, bar_h),
                         fill=f"url(#{gid})", stroke="#888888", stroke_width=0.75,
                         rx=2, ry=2))
        dwg.add(dwg.text("Mulliken charge (e)", insert=(bx, by - 6),
                         font_size=9, font_family="monospace", fill="#cccccc"))
        dwg.add(dwg.text(f"{range_min:.3f}", insert=(bx, by + bar_h + 11),
                         font_size=8, font_family="monospace", fill="#cccccc",
                         text_anchor="start"))
        dwg.add(dwg.text(f"{range_max:.3f}", insert=(bx + bar_w, by + bar_h + 11),
                         font_size=8, font_family="monospace", fill="#cccccc",
                         text_anchor="end"))
        # Tick + label marking where the centre (mean) charge sits, since
        # it no longer necessarily lines up with the middle of the bar.
        tick_x = bx + zero_frac * bar_w
        dwg.add(dwg.line(start=(tick_x, by), end=(tick_x, by + bar_h),
                         stroke="#ffffff", stroke_width=1.0, stroke_opacity=0.6))
        dwg.add(dwg.text(f"μ={center:.3f}", insert=(tick_x, by + bar_h + 22),
                         font_size=8, font_family="monospace", fill="#999999",
                         text_anchor="middle"))

    if output_path:
        dwg.save()
        return output_path
    return dwg.tostring()