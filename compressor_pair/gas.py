"""Real-gas properties from NeqSim and their interpolation tables.

The feed gas is a lean natural gas (14 components) taken from the reference process model.
NeqSim's Peng-Robinson equation of state is used with the classic mixing rule and no volume
correction. Polytropic head and outlet temperature come from NeqSim's compressor with the
Schultz (1962) polytropic method, the method of ASME PTC 10, so the required head is on the
same basis as vendor and test maps.

One NeqSim compressor call takes about 0.7 s, so the properties are tabulated once over
temperature, pressure and efficiency, cached to disk, and interpolated with cubic splines.
"""
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq

from . import DATA_DIR
from .case import P_S

log = logging.getLogger(__name__)

POLY_METHOD = "schultz"
NEQSIM_NAMES = ["nitrogen", "CO2", "methane", "ethane", "propane", "i-butane", "n-butane", "i-pentane", "n-pentane",
                "n-hexane", "n-heptane", "n-octane", "n-nonane", "nC10"]
FEED_NAMES = ["Nitrogen", "CO2", "Methane", "Ethane", "Propane", "i-Butane", "n-Butane", "i-Pentane", "n-Pentane",
              "n-Hexane", "n-Heptane", "n-Octane", "n-Nonane", "n-Decane"]

T_FLASH = np.arange(10.0, 230.1, 10.0)                        # C, flash tables
P_FLASH = np.array([P_S, *np.arange(100.0, 300.1, 20.0)])     # bara, flash tables; first column at suction pressure
T_COMP = np.arange(15.0, 75.1, 10.0)                          # C, suction temperature of the compression table
P_COMP = np.arange(120.0, 300.1, 20.0)                        # bara, discharge pressure of the compression table
ETA_COMP = np.arange(0.50, 0.901, 0.10)                       # polytropic efficiency of the compression table


@dataclass(frozen=True)
class FeedGas:
    """Feed gas composition (mole fractions by NeqSim name), inlet state and mass flow per unit."""

    x: dict
    t_in: float      # C
    p_in: float      # bara
    m: float         # kg/s


def load_feed_gas(path: Path = DATA_DIR / "feed_gas.json") -> FeedGas:
    """Read the feed gas composition and inlet conditions."""
    d = json.loads(path.read_text())
    if d["components"][:14] != FEED_NAMES or abs(d["x"][14]) > 1e-12:
        raise ValueError("unexpected component list or water in the feed gas")
    return FeedGas(x=dict(zip(NEQSIM_NAMES, d["x"][:14])), t_in=d["t_in_C"], p_in=d["p_in_kPa"] / 100.0,
                   m=d["mass_flow_kg_s"])


class NeqSimGas:
    """NeqSim Peng-Robinson fluid of a given composition, with flash and compression calls."""

    def __init__(self, x: dict):
        from neqsim import jneqsim
        from neqsim.thermo import fluid

        self._j, self._fluid, self.x = jneqsim, fluid, x

    def fluid(self):
        """New NeqSim fluid object with the composition, mixing rule and volume-correction setting."""
        f = self._fluid("pr")
        for n, v in self.x.items():
            f.addComponent(n, v)
        f.setMixingRule("classic")
        f.useVolumeCorrection(False)
        return f

    def _make(self, t_c: float, p_bara: float):
        f = self.fluid()
        f.setTemperature(t_c, "C")
        f.setPressure(p_bara, "bara")
        return f

    def flash(self, t_c: float, p_bara: float) -> tuple[float, float, int]:
        """Density (kg/m3), enthalpy (J/kg) and number of phases at T, p."""
        f = self._make(t_c, p_bara)
        self._j.thermodynamicoperations.ThermodynamicOperations(f).TPflash()
        f.initProperties()
        return float(f.getDensity("kg/m3")), float(f.getEnthalpy("J/kg")), int(f.getNumberOfPhases())

    def molar_mass(self, t_c: float, p_bara: float) -> float:
        """Molar mass (g/mol) of the fluid after a TP flash."""
        f = self._make(t_c, p_bara)
        self._j.thermodynamicoperations.ThermodynamicOperations(f).TPflash()
        return float(f.getMolarMass("kg/mol")) * 1000

    def compress(self, t_c: float, p_in: float, p_out: float, eta: float, m: float = 100.0,
                 polytropic: bool = True) -> dict:
        """Polytropic (Schultz) or isentropic compression.

        Returns
        -------
        dict with polytropic head ``hp`` (kJ/kg), outlet temperature ``t_out`` (C) and shaft power ``power_kW``.
        """
        f = self._make(t_c, p_in)
        s = self._j.process.equipment.stream.Stream("in", f)
        s.setFlowRate(m, "kg/sec")
        s.run()
        k = self._j.process.equipment.compressor.Compressor("k", s)
        k.setOutletPressure(p_out, "bara")
        if polytropic:
            k.setUsePolytropicCalc(True)
            k.setPolytropicMethod(POLY_METHOD)
            k.setPolytropicEfficiency(eta)
        else:
            k.setIsentropicEfficiency(eta)
        k.run()
        return dict(hp=float(k.getPolytropicHead("kJ/kg")),
                    t_out=float(k.getOutletStream().getFluid().getTemperature("C")),
                    power_kW=float(k.getPower("kW")))


def build_tables(gas: NeqSimGas, cache: Path) -> dict:
    """Flash tables rho(T, p), h(T, p) and compression tables head(Ts, pd, eta), T_out(Ts, pd, eta).

    The tables are read from ``cache`` if it holds the same grids and polytropic method, otherwise built and saved.
    """
    if cache.exists():
        d = dict(np.load(cache))
        grids = (("TF", T_FLASH), ("PF", P_FLASH), ("TC", T_COMP), ("PC", P_COMP), ("EC", ETA_COMP))
        same_grid = all(np.array_equal(d[k], v) for k, v in grids)
        if same_grid and str(d.get("method", "detailed")) == POLY_METHOD:
            log.info("NeqSim tables read from %s", cache)
            return d
    log.info("Building NeqSim tables (%d flashes, %d compressions; a few minutes) ...",
             T_FLASH.size * P_FLASH.size, T_COMP.size * P_COMP.size * ETA_COMP.size)
    rho = np.zeros((T_FLASH.size, P_FLASH.size))
    hh = np.zeros_like(rho)
    nph = np.zeros_like(rho)
    for i, t in enumerate(T_FLASH):
        for j, p in enumerate(P_FLASH):
            rho[i, j], hh[i, j], nph[i, j] = gas.flash(t, p)
    hp = np.zeros((T_COMP.size, P_COMP.size, ETA_COMP.size))
    tout = np.zeros_like(hp)
    for i, t in enumerate(T_COMP):
        for j, p in enumerate(P_COMP):
            for k, e in enumerate(ETA_COMP):
                o = gas.compress(t, P_S, p, e)
                hp[i, j, k], tout[i, j, k] = o["hp"], o["t_out"]
        log.info("  compression table: suction T %.0f C done", t)
    d = dict(TF=T_FLASH, PF=P_FLASH, TC=T_COMP, PC=P_COMP, EC=ETA_COMP, rho=rho, h=hh, nph=nph, hp=hp, tout=tout,
             method=np.array(POLY_METHOD))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **d)
    return d


class GasTables:
    """Gas properties interpolated (cubic) on the NeqSim tables."""

    def __init__(self, d: dict):
        self._rho = RegularGridInterpolator((d["TF"], d["PF"]), d["rho"], method="cubic")
        self._h = RegularGridInterpolator((d["TF"], d["PF"]), d["h"], method="cubic")
        self._hp = RegularGridInterpolator((d["TC"], d["PC"], d["EC"]), d["hp"], method="cubic")
        self._to = RegularGridInterpolator((d["TC"], d["PC"], d["EC"]), d["tout"], method="cubic")
        self.single_phase = bool(np.all(d["nph"] == 1))
        self._hs_T = d["TF"]

    def rho(self, t, p):
        """Density (kg/m3)."""
        return float(self._rho((t, p)))

    def h(self, t, p):
        """Specific enthalpy (J/kg)."""
        return float(self._h((t, p)))

    def head(self, ts, pd, eta):
        """Polytropic head (kJ/kg) from P_S and suction temperature ts to pd at polytropic efficiency eta."""
        return float(self._hp((ts, pd, eta)))

    def t_out(self, ts, pd, eta):
        """Outlet temperature (C) of the same compression."""
        return float(self._to((ts, pd, eta)))

    def t_at_suction(self, h: float) -> float:
        """Temperature at suction pressure with enthalpy h (throttling at constant enthalpy, then mixing)."""
        return float(brentq(lambda t: self.h(t, P_S) - h, self._hs_T[0], self._hs_T[-1], xtol=1e-6))
