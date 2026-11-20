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
    "B":  (5, 10.811, 2.34, 0.188),
    "C":  (6, 12.011, 2.26, 0.284),
    "N":  (7, 14.007, None, 0.410),
    "O":  (8, 15.999, None, 0.543),
    "Mg": (12, 24.305, 1.74, 1.303),
    "Al": (13, 26.982, 2.70, 1.560),
    "Si": (14, 28.086, 2.33, 1.839),
    "Ti": (22, 47.867, 4.506, 4.966),
    "Cr": (24, 51.996, 7.19, 5.989),
    "Fe": (26, 55.845, 7.874, 7.112),
    "Ni": (28, 58.693, 8.908, 8.333),
    "Cu": (29, 63.546, 8.96, 8.979),
    "Zn": (30, 65.38, 7.14, 9.659),
    "Ga": (31, 69.723, 5.91, 10.367),
    "Ge": (32, 72.630, 5.323, 11.103),
    "As": (33, 74.922, 5.73, 11.867),
    "Mo": (42, 95.95, 10.22, None),
    "Ag": (47, 107.868, 10.49, None),
    "W":  (74, 183.84, 19.25, None),
    "Pt": (78, 195.08, 21.45, None),
    "Au": (79, 196.967, 19.30, None),
    "Pb": (82, 207.2, 11.34, None),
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
    "SiO2 (amorphous)": ({"Si": 1, "O": 2}, 2.20),
    "Al2O3": ({"Al": 2, "O": 3}, 3.95),
    "TiO2 (rutile)": ({"Ti": 1, "O": 2}, 4.23),
    "Si3N4": ({"Si": 3, "N": 4}, 3.17),
    "GaAs": ({"Ga": 1, "As": 1}, 5.32),
    "NiAl": ({"Ni": 1, "Al": 1}, 5.91),
    "Ni3Al": ({"Ni": 3, "Al": 1}, 7.50),
    "Fe3O4": ({"Fe": 3, "O": 4}, 5.17),
}


def get_material(name: str) -> Material:
    if name in COMPOUNDS:
        atoms, rho = COMPOUNDS[name]
        return from_atomic_formula(name, atoms, rho)
    if name in ELEMENTS:
        return element(name)
    raise KeyError(name)


def material_names():
    solids = [s for s, v in ELEMENTS.items() if v[2] is not None]
    return solids + list(COMPOUNDS)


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
