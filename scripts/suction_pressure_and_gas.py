"""Does a higher suction pressure or a heavier gas bring the driver limit closer?

One healthy unit (no leak), the map anchored on the design duty and kept fixed (the machine does not change),
discharge 200 bara, properties from direct NeqSim calls. For each case the largest mass flow within each limit
separately (speed 105 %, stonewall margin 5 %, driver 110 % of rated power); the lowest one binds.
Cases: suction pressure 66-80 bara, and the feed gas with 2 and 4 mol% propane added.

Usage:  python -m scripts.suction_pressure_and_gas
Writes: results/suction_pressure_and_gas.csv
"""
import logging

import numpy as np
from scipy.optimize import brentq

from compressor_pair import RESULTS_DIR
from compressor_pair.case import ETA_ADIABATIC, N_MAX_RPM, P_D, P_S, T_S
from compressor_pair.compressor_map import CompressorMap
from compressor_pair.gas import NeqSimGas, load_feed_gas
from compressor_pair.output import setup_logging, write_csv

log = logging.getLogger("suction_pressure_and_gas")
ETA_FIT = np.array([0.68, 0.72, 0.76, 0.80])     # efficiencies of the head fit (cubic in eta)


def run_case(tag: str, x: dict, ps: float, mp: CompressorMap, m0: float, p0: float) -> dict:
    """Largest flow within each limit for composition x at suction pressure ps (bara)."""
    gas = NeqSimGas(x)
    rho, _, nph = gas.flash(T_S, ps)
    mw = gas.molar_mass(T_S, ps)
    hs = [gas.compress(T_S, ps, P_D, e)["hp"] for e in ETA_FIT]
    poly = np.polyfit(ETA_FIT, hs, 3)

    def op(m):
        q = m / rho * 3600
        n = brentq(lambda n: mp.head(q, n) - np.polyval(poly, np.clip(mp.eff(q, n), ETA_FIT[0], ETA_FIT[-1])), 3e3, 2e4)
        e = mp.eff(q, n)
        return n, mp.phi(q, n), m * mp.head(q, n) / e

    lims = dict(speed=lambda m: op(m)[0] / mp.n_max - 1,
                stonewall=lambda m: mp.stone / max(mp.phi_c / op(m)[1] - 1, 1e-9) - 1,
                driver=lambda m: op(m)[2] / (1.10 * p0) - 1)
    ms = np.linspace(0.75 * m0, 1.55 * m0, 81)
    out = {}
    for k, f in lims.items():
        v = np.array([f(m) for m in ms])
        j = np.where(v <= 0)[0]
        out[k] = np.nan if j.size == 0 else (np.inf if j[-1] == len(ms) - 1 else brentq(f, ms[j[-1]], ms[j[-1] + 1]))
    b = min(out, key=out.get)
    n_t, _, p_t = op(m0)
    row = dict(case=tag, p_in=ps, molar_mass=mw, rho_in=rho, phases=nph, m_speed=out["speed"],
               m_stonewall=out["stonewall"], m_driver=out["driver"], binding=b, m_max=out[b],
               power_at_design_flow=p_t / p0, speed_at_design_flow=n_t / 1e4)
    log.info("%s", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    return row


def main() -> None:
    setup_logging()
    feed = load_feed_gas()
    gas = NeqSimGas(feed.x)
    m0 = feed.m
    iso = gas.compress(T_S, P_S, P_D, ETA_ADIABATIC, m=m0, polytropic=False)
    eta = brentq(lambda e: gas.compress(T_S, P_S, P_D, e, m=m0)["power_kW"] - iso["power_kW"], 0.6, 0.9, xtol=1e-6)
    pol = gas.compress(T_S, P_S, P_D, eta, m=m0)
    p0 = pol["power_kW"]
    rho0 = gas.flash(T_S, P_S)[0]
    mp = CompressorMap(q_d=m0 / rho0 * 3600, n_d=1e4, h_d=pol["hp"], eta_d=eta, n_max=N_MAX_RPM)

    rows = [run_case("base", feed.x, 70.5, mp, m0, p0)]
    rows += [run_case(f"inlet {p}", feed.x, p, mp, m0, p0) for p in (66.0, 75.0, 80.0)]
    for d in (0.02, 0.04):
        x = {k: v * (1 - d) for k, v in feed.x.items()}
        x["propane"] += d
        rows.append(run_case(f"+{100 * d:.0f} mol% propane", x, 70.5, mp, m0, p0))
    write_csv(RESULTS_DIR / "suction_pressure_and_gas.csv", rows)


if __name__ == "__main__":
    main()
