"""Element and material data.

All densities in g/cm^3, atomic weights in g/mol, edge energies in keV.
Sources: atomic weights (IUPAC), densities (CRC Handbook of Chemistry and Physics),
K-shell edge energies (Bearden & Burr, Rev. Mod. Phys. 39, 125 (1967)).
Students: verify any value you rely on against these primary tables.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

# symbol: (Z, A [g/mol], density [g/cm^3] of the pure element (solid), K-edge [keV] or None)
ELEMENTS = {
    "H":  (1, 1.008, None, None),
    "Li": (3, 6.94, 0.534, 0.055),
    "Be": (4, 9.0122, 1.85, 0.112),
    "B":  (5, 10.811, 2.34, 0.188),
    "C":  (6, 12.011, 2.26, 0.284),
    "N":  (7, 14.007, None, 0.410),
    "O":  (8, 15.999, None, 0.543),
    "F":  (9, 18.998, None, 0.697),
    "Na": (11, 22.990, 0.971, 1.072),
    "Mg": (12, 24.305, 1.74, 1.303),
    "Al": (13, 26.982, 2.70, 1.560),
    "Si": (14, 28.086, 2.33, 1.839),
    "P":  (15, 30.974, 1.82, 2.145),
    "S":  (16, 32.06, 2.07, 2.472),
    "Cl": (17, 35.45, None, 2.822),
    "K":  (19, 39.098, 0.862, 3.607),
    "Ca": (20, 40.078, 1.55, 4.038),
    "Sc": (21, 44.956, 2.99, 4.492),
    "Ti": (22, 47.867, 4.506, 4.966),
    "V":  (23, 50.942, 6.11, 5.465),
    "Cr": (24, 51.996, 7.19, 5.989),
    "Mn": (25, 54.938, 7.21, 6.539),
    "Fe": (26, 55.845, 7.874, 7.112),
    "Co": (27, 58.933, 8.90, 7.709),
    "Ni": (28, 58.693, 8.908, 8.333),
    "Cu": (29, 63.546, 8.96, 8.979),
    "Zn": (30, 65.38, 7.14, 9.659),
    "Ga": (31, 69.723, 5.91, 10.367),
    "Ge": (32, 72.630, 5.323, 11.103),
    "As": (33, 74.922, 5.73, 11.867),
    "Se": (34, 78.971, 4.81, 12.658),
    "Sr": (38, 87.62, 2.64, None),
    "Y":  (39, 88.906, 4.47, None),
    "Zr": (40, 91.224, 6.52, None),
    "Nb": (41, 92.906, 8.57, None),
    "Mo": (42, 95.95, 10.22, None),
    "Ru": (44, 101.07, 12.45, None),
    "Rh": (45, 102.91, 12.41, None),
    "Pd": (46, 106.42, 12.02, None),
    "Ag": (47, 107.868, 10.49, None),
    "Cd": (48, 112.41, 8.65, None),
    "In": (49, 114.82, 7.31, None),
    "Sn": (50, 118.71, 7.287, None),
    "Sb": (51, 121.76, 6.69, None),
    "Te": (52, 127.60, 6.24, None),
    "Ba": (56, 137.33, 3.51, None),
    "La": (57, 138.91, 6.15, None),
    "Ce": (58, 140.12, 6.77, None),
    "Nd": (60, 144.24, 7.01, None),
    "Gd": (64, 157.25, 7.90, None),
    "Hf": (72, 178.49, 13.31, None),
    "Ta": (73, 180.95, 16.65, None),
    "W":  (74, 183.84, 19.25, None),
    "Re": (75, 186.21, 21.02, None),
    "Os": (76, 190.23, 22.59, None),
    "Ir": (77, 192.217, 22.56, None),
    "Pt": (78, 195.08, 21.45, None),
    "Au": (79, 196.967, 19.30, None),
    "Pb": (82, 207.2, 11.34, None),
    "Bi": (83, 208.98, 9.78, None),
}


def mean_ionization_energy_keV(Z, model: str = "berger_seltzer"):
    """Mean ionization potential J in keV.

    berger_seltzer: J = 9.76 Z + 58.5 Z^-0.19 eV  (Berger & Seltzer 1964, as used by Joy 1995)
    bloch:          J = 11.5 Z eV                 (Bloch approximation; used for model-form uncertainty)
    """
    Z = np.asarray(Z, dtype=float)
    if model == "berger_seltzer":
        return (9.76 * Z + 58.5 * Z ** -0.19) * 1e-3
    if model == "bloch":
        return 11.5 * Z * 1e-3
    raise ValueError(model)


@dataclass
class Material:
    """A homogeneous material defined by elemental mass fractions and density."""
    name: str
    composition: dict  # symbol -> mass fraction (normalized automatically)
    density: float     # g/cm^3

    def __post_init__(self):
        tot = sum(self.composition.values())
        self.composition = {k: v / tot for k, v in self.composition.items() if v > 0}

    @property
    def symbols(self):
        return list(self.composition)

    @property
    def Z(self):
        return np.array([ELEMENTS[s][0] for s in self.symbols], float)

    @property
    def A(self):
        return np.array([ELEMENTS[s][1] for s in self.symbols], float)

    @property
    def w(self):
        return np.array([self.composition[s] for s in self.symbols], float)

    @property
    def mean_Z(self):
        """Mass-fraction-weighted mean atomic number (used for BSE estimates)."""
        return float(np.sum(self.w * self.Z))

    def atom_densities(self):
        """Number density of each element, atoms/cm^3."""
        return 6.02214076e23 * self.density * self.w / self.A

    def __str__(self):
        return self.name


def element(sym: str, density: float | None = None) -> Material:
    rho = density if density is not None else ELEMENTS[sym][2]
    if rho is None:
        raise ValueError(f"No solid density for {sym}; supply one.")
    return Material(sym, {sym: 1.0}, rho)


def from_atomic_formula(name: str, atoms: dict, density: float) -> Material:
    """Build a material from atomic fractions, e.g. {'Ni':1,'Al':1} for NiAl."""
    mass = {s: n * ELEMENTS[s][1] for s, n in atoms.items()}
    return Material(name, mass, density)


# Compounds with handbook densities (CRC). NiAl and Ni3Al: B2 / L1_2 intermetallics.
COMPOUNDS = {
    # oxides
    "SiO2 (amorphous)": ({"Si": 1, "O": 2}, 2.20),
    "SiO2 (quartz)": ({"Si": 1, "O": 2}, 2.65),
    "Al2O3": ({"Al": 2, "O": 3}, 3.95),
    "TiO2 (rutile)": ({"Ti": 1, "O": 2}, 4.23),
    "ZnO": ({"Zn": 1, "O": 1}, 5.61),
    "MgO": ({"Mg": 1, "O": 1}, 3.58),
    "ZrO2": ({"Zr": 1, "O": 2}, 5.68),
    "HfO2": ({"Hf": 1, "O": 2}, 9.68),
    "Fe2O3": ({"Fe": 2, "O": 3}, 5.24),
    "Fe3O4": ({"Fe": 3, "O": 4}, 5.17),
    "CuO": ({"Cu": 1, "O": 1}, 6.31),
    "Cu2O": ({"Cu": 2, "O": 1}, 6.00),
    "NiO": ({"Ni": 1, "O": 1}, 6.67),
    "Cr2O3": ({"Cr": 2, "O": 3}, 5.22),
    "Y2O3": ({"Y": 2, "O": 3}, 5.01),
    "CeO2": ({"Ce": 1, "O": 2}, 7.22),
    "Ta2O5": ({"Ta": 2, "O": 5}, 8.20),
    "BaTiO3": ({"Ba": 1, "Ti": 1, "O": 3}, 6.02),
    "SrTiO3": ({"Sr": 1, "Ti": 1, "O": 3}, 5.12),
    # carbides
    "LaPO4": ({"La": 1, "P": 1, "O": 4}, 4.93),      # monazite-(La), SSHADE solid database
    "GdPO4": ({"Gd": 1, "P": 1, "O": 4}, 5.55),      # monazite-(Gd), SSHADE / mindat
    "SiC": ({"Si": 1, "C": 1}, 3.21),
    "WC": ({"W": 1, "C": 1}, 15.63),
    "TiC": ({"Ti": 1, "C": 1}, 4.93),
    "B4C": ({"B": 4, "C": 1}, 2.52),
    "Cr3C2": ({"Cr": 3, "C": 2}, 6.68),
    "Fe3C (cementite)": ({"Fe": 3, "C": 1}, 7.69),
    "TaC": ({"Ta": 1, "C": 1}, 14.3),
    "ZrC": ({"Zr": 1, "C": 1}, 6.73),
    "VC": ({"V": 1, "C": 1}, 5.77),
    "Mo2C": ({"Mo": 2, "C": 1}, 9.18),
    "NbC": ({"Nb": 1, "C": 1}, 7.82),
    "HfC": ({"Hf": 1, "C": 1}, 12.2),
    # nitrides / borides
    "Si3N4": ({"Si": 3, "N": 4}, 3.17),
    "TiN": ({"Ti": 1, "N": 1}, 5.22),
    "AlN": ({"Al": 1, "N": 1}, 3.26),
    "GaN": ({"Ga": 1, "N": 1}, 6.15),
    "BN (hexagonal)": ({"B": 1, "N": 1}, 2.10),
    "CrN": ({"Cr": 1, "N": 1}, 5.90),
    "ZrN": ({"Zr": 1, "N": 1}, 7.09),
    "TiB2": ({"Ti": 1, "B": 2}, 4.52),
    # semiconductors / chalcogenides / salts / minerals
    "GaAs": ({"Ga": 1, "As": 1}, 5.32),
    "InP": ({"In": 1, "P": 1}, 4.81),
    "CdTe": ({"Cd": 1, "Te": 1}, 5.85),
    "ZnS": ({"Zn": 1, "S": 1}, 4.09),
    "MoS2": ({"Mo": 1, "S": 2}, 5.06),
    "NaCl": ({"Na": 1, "Cl": 1}, 2.17),
    "CaCO3 (calcite)": ({"Ca": 1, "C": 1, "O": 3}, 2.71),
    "Hydroxyapatite": ({"Ca": 10, "P": 6, "O": 26, "H": 2}, 3.16),
    # intermetallics
    "NiAl": ({"Ni": 1, "Al": 1}, 5.91),
    "Ni3Al": ({"Ni": 3, "Al": 1}, 7.50),
    "TiAl": ({"Ti": 1, "Al": 1}, 3.90),
    "Ti3Al": ({"Ti": 3, "Al": 1}, 4.20),
    "NiTi (nitinol)": ({"Ni": 1, "Ti": 1}, 6.45),
    "Al2Cu (θ phase)": ({"Al": 2, "Cu": 1}, 4.35),
    "Mg2Si": ({"Mg": 2, "Si": 1}, 1.99),
    # polymers
    "PMMA": ({"C": 5, "H": 8, "O": 2}, 1.18),
    "Polyethylene": ({"C": 2, "H": 4}, 0.94),
    "Polystyrene": ({"C": 8, "H": 8}, 1.05),
    "Kapton (polyimide)": ({"C": 22, "H": 10, "N": 2, "O": 5}, 1.42),
}

# Mass-fraction alloys used as conductive coatings
ALLOYS = {  # nominal compositions (wt fraction) and typical densities
    "Au/Pd (80:20)": ({"Au": 0.8, "Pd": 0.2}, 17.2),
    "Stainless steel 304": ({"Fe": 0.70, "Cr": 0.19, "Ni": 0.09, "Mn": 0.02}, 8.00),
    "Inconel 718": ({"Ni": 0.525, "Cr": 0.19, "Fe": 0.185, "Nb": 0.051, "Mo": 0.03, "Ti": 0.009, "Al": 0.005}, 8.19),
    "Ti-6Al-4V": ({"Ti": 0.90, "Al": 0.06, "V": 0.04}, 4.43),
    "Brass (Cu-37Zn)": ({"Cu": 0.63, "Zn": 0.37}, 8.47),
    "Bronze (Cu-12Sn)": ({"Cu": 0.88, "Sn": 0.12}, 8.78),
    "Al 6061": ({"Al": 0.979, "Mg": 0.01, "Si": 0.006, "Cu": 0.003, "Cr": 0.002}, 2.70),
    "SAC305 solder": ({"Sn": 0.965, "Ag": 0.03, "Cu": 0.005}, 7.40),
}

# user-defined materials registered at run time (custom builder in the app)
CUSTOM: dict = {}


def get_material(name: str) -> Material:
    if name in CUSTOM:
        return CUSTOM[name]
    if name in COMPOUNDS:
        atoms, rho = COMPOUNDS[name]
        return from_atomic_formula(name, atoms, rho)
    if name in ALLOYS:
        comp, rho = ALLOYS[name]
        return Material(name, dict(comp), rho)
    if name in ELEMENTS:
        return element(name)
    if name in ALIASES:
        return get_material(ALIASES[name])
    raise KeyError(name)


ALIASES = {"SiO2": "SiO2 (amorphous)", "silica": "SiO2 (amorphous)", "quartz": "SiO2 (quartz)"}


def material_names(include_alloys=True):
    """Elements (solids, sorted by Z), compounds, alloys, then user-defined materials."""
    solids = [s for s, v in sorted(ELEMENTS.items(), key=lambda kv: kv[1][0]) if v[2] is not None]
    out = solids + list(COMPOUNDS)
    if include_alloys:
        out += [a for a in ALLOYS if a != "Au/Pd (80:20)"]
    return out + list(CUSTOM)


# ---- chemical formulas and custom materials ---------------------------------------
def parse_formula(formula: str) -> dict:
    """Parse a chemical formula with optional parentheses and decimal subscripts into atom counts.
    'Ca10(PO4)6(OH)2' -> {'Ca': 10, 'P': 6, 'O': 26, 'H': 2};  'Ni0.5Al0.5' -> {'Ni': 0.5, 'Al': 0.5}."""
    import re
    tokens = re.findall(r"([A-Z][a-z]?|\(|\)|\d+(?:\.\d+)?|\.\d+)", formula.replace(" ", ""))
    if "".join(tokens) != formula.replace(" ", ""):
        raise ValueError(f"Cannot parse formula '{formula}'")
    stack = [{}]
    i = 0

    def num(j):
        if j < len(tokens) and re.fullmatch(r"\d+(?:\.\d+)?|\.\d+", tokens[j]):
            return float(tokens[j]), j + 1
        return 1.0, j

    while i < len(tokens):
        t = tokens[i]
        if t == "(":
            stack.append({})
            i += 1
        elif t == ")":
            if len(stack) == 1:
                raise ValueError("Unbalanced ')'")
            grp = stack.pop()
            n, i = num(i + 1)
            for el, c in grp.items():
                stack[-1][el] = stack[-1].get(el, 0) + c * n
        elif re.fullmatch(r"[A-Z][a-z]?", t):
            if t not in ELEMENTS:
                raise ValueError(f"Unknown element '{t}'")
            n, i = num(i + 1)
            stack[-1][t] = stack[-1].get(t, 0) + n
        else:
            raise ValueError(f"Unexpected '{t}' in formula")
    if len(stack) != 1 or not stack[0]:
        raise ValueError("Unbalanced '(' or empty formula")
    return stack[0]


def atomic_to_mass(atoms: dict) -> dict:
    m = {e: n * ELEMENTS[e][1] for e, n in atoms.items()}
    tot = sum(m.values())
    return {e: v / tot for e, v in m.items()}


def mass_to_atomic(mass: dict) -> dict:
    a = {e: w / ELEMENTS[e][1] for e, w in mass.items()}
    tot = sum(a.values())
    return {e: v / tot for e, v in a.items()}


def estimate_density(mass_fractions: dict):
    """Rule-of-mixtures (additive specific volume) estimate 1/rho = sum w_i / rho_i.
    Returns None if any element has no solid density (e.g. O, N, H, F, Cl): enter it manually.
    Typically within ~10-20 % for alloys; compounds can deviate more (bonding changes volume)."""
    inv = 0.0
    for e, w in mass_fractions.items():
        rho = ELEMENTS[e][2]
        if rho is None:
            return None
        inv += w / rho
    return 1.0 / inv


def register_material(name: str, mass_fractions: dict, density: float) -> Material:
    """Add a user-defined material (mass fractions, g/cm^3) to every material list."""
    if not name or name in ELEMENTS or name in COMPOUNDS or name in ALLOYS:
        raise ValueError(f"'{name}' is empty or clashes with a built-in material; choose another name.")
    if density <= 0:
        raise ValueError("Density must be positive.")
    for e in mass_fractions:
        if e not in ELEMENTS:
            raise ValueError(f"Unknown element '{e}'")
    CUSTOM[name] = Material(name, dict(mass_fractions), float(density))
    return CUSTOM[name]


# ---- Ni-Al binary used for the thin-film "unknown sample" challenge -------------
_NIAL_X = np.array([0.0, 0.5, 0.75, 1.0])          # atomic fraction Ni
_NIAL_RHO = np.array([2.70, 5.91, 7.50, 8.908])     # Al, NiAl, Ni3Al, Ni


def nial_density(x_ni: float) -> float:
    """Density of Ni_x Al_(1-x), piecewise-linear between handbook phases (assumption)."""
    return float(np.interp(x_ni, _NIAL_X, _NIAL_RHO))


def nial(x_ni: float) -> Material:
    x = float(np.clip(x_ni, 0, 1))
    atoms = {"Ni": x, "Al": 1 - x}
    return from_atomic_formula(f"Ni{x:.2f}Al{1 - x:.2f}", atoms, nial_density(x))
