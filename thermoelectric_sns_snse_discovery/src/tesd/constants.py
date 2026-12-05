"""Physical constants, element tables and composition windows.

Every non-trivial value carries a provenance tag (see BUILD_SPEC.md):
LIT, DERIVED, HEURISTIC, UNVERIFIED, ASSUMED.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# --- SI constants -----------------------------------------------------------
E_CHARGE = 1.602176634e-19          # C
K_B = 1.380649e-23                  # J/K
L_DEGENERATE = 2.44e-8              # W Ohm K^-2, Sommerfeld value
L_NONDEGENERATE_MIN = 1.5e-8        # W Ohm K^-2, lower limit used by the original prompt

# Unit conversions (the only sanctioned ones; tests check them)
S_PER_CM_TO_S_PER_M = 100.0
UV_PER_K_TO_V_PER_K = 1e-6
UW_PER_CM_K2_TO_W_PER_M_K2 = 1e-4   # 1 uW/(cm K^2) = 1e-6 W / (1e-2 m K^2)
ANGSTROM3_TO_CM3 = 1e-24

# --- Site chemistry ---------------------------------------------------------
HOST_CATION = "Sn"
CHALCOGENS = ("S", "Se", "Te")
HALOGENS = ("Cl", "Br", "I")
ANION_SITE_ELEMENTS = set(CHALCOGENS) | set(HALOGENS)

# nominal oxidation state on substitution (spec section 5)
OXIDATION_STATE = {
    "Sn": 2, "Na": 1, "Ag": 1, "Bi": 3, "Sb": 3, "Pb": 2, "Mg": 2,
    "S": -2, "Se": -2, "Te": -2, "Cl": -1, "Br": -1, "I": -1,
}
P_TYPE_CATION = ("Na", "Ag")
N_TYPE_CATION = ("Bi", "Sb")
ISOVALENT_CATION = ("Pb", "Mg")
N_TYPE_ANION = HALOGENS  # optional, off by default


@dataclass(frozen=True)
class Window:
    lo: float
    hi: float
    tag: str = "UNVERIFIED"

    def contains(self, v: float, tol: float = 1e-9) -> bool:
        return self.lo - tol <= v <= self.hi + tol

    def clip(self, v: float) -> float:
        return min(max(v, self.lo), self.hi)


@dataclass
class CompositionWindows:
    """Composition windows from spec section 5. Edit here, nowhere else."""
    x_carrier: Window = field(default_factory=lambda: Window(0.005, 0.03))
    z_tuner: Window = field(default_factory=lambda: Window(0.02, 0.12))
    y_anion: dict = field(default_factory=lambda: {
        ("SnS", "Se"): Window(0.05, 0.25, "LIT/UNVERIFIED"),
        ("SnSe", "Te"): Window(0.03, 0.15, "UNVERIFIED"),
        ("SnSe", "S"): Window(0.05, 0.25, "HEURISTIC extension"),
    })
    v_sn: Window = field(default_factory=lambda: Window(0.0, 0.03, "LIT: Sn-deficient SnSe/SnS up to ~3 %"))
    min_sn_site: float = 0.80
    min_host_anion: float = 0.75


DEFAULT_WINDOWS = CompositionWindows()

# --- Lattice parameters (Pnma, room temperature) ---------------------------
# a = out-of-plane (stacking) axis. LIT: commonly reported RT values; replace
# with your own refinement for quantitative work.
LATTICE_RT = {
    "SnS": (11.19, 3.98, 4.33),
    "SnSe": (11.50, 4.15, 4.44),
    "SnTe_pnma_hypothetical": None,  # SnTe is rock-salt; no Pnma endpoint
}
SN_PER_CELL = 4

# --- Shannon (1976) CN6 ionic radii, Angstrom ---------------------------
# Sn2+ has no Shannon CN6 entry; 1.18 A is a commonly used value (ASSUMED).
IONIC_RADIUS = {
    "Sn": (1.18, "ASSUMED"), "Na": (1.02, "LIT"), "Ag": (1.15, "LIT"),
    "Pb": (1.19, "LIT"), "Mg": (0.72, "LIT"), "Bi": (1.03, "LIT"),
    "Sb": (0.76, "LIT"), "S": (1.84, "LIT"), "Se": (1.98, "LIT"),
    "Te": (2.21, "LIT"), "Cl": (1.81, "LIT"), "Br": (1.96, "LIT"),
    "I": (2.20, "LIT"),
    # other cation-site elements seen in the SnSe data (Shannon CN6)
    "Cd": (0.95, "LIT"), "Zn": (0.74, "LIT"), "In": (0.80, "LIT"), "Cu": (0.77, "LIT"),
    "Ge": (0.73, "LIT"),
}

# --- Temperature grid of interest -------------------------------------------
T_MIN, T_MAX, T_STEP = 300.0, 600.0, 50.0
