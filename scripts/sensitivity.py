"""Sensitivity of the main result to the model assumptions.

1. Driver: no limit, 100-125 % of rated power, and a constant-torque motor (available power proportional to
   speed, the shape of the motor envelope in Nørstebø 2008, Fig. 5-5).
2. Placement of the design feed on the map at phi = 0.90 / 1.00 / 1.10 of the map's design flow, with the same
   flow, head and efficiency: q_d = Q / phi, h_d = H / (1.25 - 0.25 phi^2), eta_d = eta / (1 - 0.5 (phi - 1)^2).
3. Head-curve slope b in h = 1 + b - b phi^2 (the base map has b = 0.25), and maximum speed 103-110 %.
4. Energy: minimum total shaft power over the split at the design feed, against the equal split.

The leak coefficient is recalibrated for each map so the leak shares are the same.

Usage:  python -m scripts.sensitivity
Writes: results/leak_sens_driver.csv, leak_sens_placement.csv, leak_sens_shape.csv, leak_sens_energy.csv,
        results/leak_sens_run.log
"""
import logging
from dataclasses import dataclass, replace

import numpy as np

from compressor_pair import RESULTS_DIR
from compressor_pair.case import F_HEALTHY, N_DESIGN_RPM
from compressor_pair.compressor_map import CompressorMap
from compressor_pair.model import CompressorUnit, calibrate_leak_coefficient, load_case
from compressor_pair.output import setup_logging, write_csv

log = logging.getLogger("sensitivity")
LEAKS = (0.0, 0.01, 0.02, 0.04, 0.07, 0.10)


@dataclass
class SlopeMap(CompressorMap):
    """The synthetic map with the head-curve slope b as a parameter (b = 0.25 is the base map)."""

    b: float = 0.25

    def head(self, q, n):
        return self.h_d * (n / self.n_d) ** 2 * (1.0 + self.b - self.b * self.phi(q, n) ** 2)


def ceilings(mp, pr, m0: float, p_max: float | None, ct: bool = False, leaks=LEAKS) -> list[dict]:
    """Equal-split and best-split ceilings over the leak levels of B, unit A at 1 %."""
    ua = CompressorUnit(mp, pr, calibrate_leak_coefficient(mp, pr, F_HEALTHY, m0), p_max, ct)
    ma, la = ua.m_max(m0)
    out = []
    for f in leaks:
        ub = CompressorUnit(mp, pr, calibrate_leak_coefficient(mp, pr, f, m0), p_max, ct)
        mb, lb = ub.m_max(m0)
        out.append(dict(leak_B=f, m_max_A=ma, limit_A=la, m_max_B=mb, limit_B=lb, M_equal=2 * min(ma, mb),
                        M_best=ma + mb, gain_pct=100 * ((ma + mb) / (2 * min(ma, mb)) - 1),
                        headroom_best_pct=100 * ((ma + mb) / (2 * m0) - 1)))
    return out


def show(tag: str, rows: list[dict]) -> None:
    for r in rows:
        if r["leak_B"] in (0.04, 0.10):
            log.info("%-36s leak B %4.1f %%: A %.1f (%s), B %.1f (%s) | 50/50 %.1f, best %.1f (%+.1f %%) | "
                     "gain %.2f %%",
                     tag, 100 * r["leak_B"], r["m_max_A"], r["limit_A"], r["m_max_B"], r["limit_B"], r["M_equal"],
                     r["M_best"], r["headroom_best_pct"], r["gain_pct"])


def main() -> None:
    setup_logging(RESULTS_DIR / "leak_sens_run.log")
    case = load_case()
    pr, m0, base, p_main = case.pr, case.m0, case.mp, case.p_max_kW
    q_t, h_t, eta_t, p0 = base.q_d, base.h_d, base.eta_d, case.design["power_kW"]

    # 1. Driver
    drv = []
    cases = [("none", None, False)] + [(f"{d:.2f}", d * p0, False) for d in (1.0, 1.05, 1.10, 1.15, 1.20, 1.25)]
    for tag, pm, ct in cases + [("1.10 constant torque", p_main, True)]:
        rows = ceilings(base, pr, m0, pm, ct)
        for r in rows:
            r["driver"] = tag
        drv += rows
        show("driver " + tag, rows)

    # 2. Placement of the design feed on the map
    plc = []
    for x in (0.90, 1.00, 1.10):
        mp = replace(base, q_d=q_t / x, h_d=h_t / (1.25 - 0.25 * x ** 2), eta_d=eta_t / (1.0 - 0.5 * (x - 1.0) ** 2))
        for tag, pm in (("1.10", p_main), ("none", None)):
            rows = ceilings(mp, pr, m0, pm)
            for r in rows:
                r["placement"], r["driver"] = x, tag
            plc += rows
            show(f"placement {x:.2f}, driver {tag}", rows)

    # 3. Head-curve slope and maximum speed
    shp = []
    for b, nm in [(b, 1.05) for b in (0.15, 0.20, 0.25, 0.35, 0.45, 0.60)] + [(0.25, n) for n in (1.03, 1.07, 1.10)]:
        mp = SlopeMap(q_d=q_t, n_d=N_DESIGN_RPM, h_d=h_t, eta_d=eta_t, n_max=N_DESIGN_RPM * nm, b=b)
        for tag, pm in (("1.10", p_main), ("none", None)):
            rows = ceilings(mp, pr, m0, pm, leaks=(0.01, 0.04, 0.10))
            for r in rows:
                r["slope_b"], r["n_max"], r["driver"] = b, nm, tag
            shp += rows
            show(f"slope {b:.2f}, n_max {nm:.2f}, driver {tag}", rows)

    # 4. Minimum total power at the design feed
    en = []
    ua = CompressorUnit(base, pr, calibrate_leak_coefficient(base, pr, F_HEALTHY, m0), p_main)
    grid = np.linspace(0.40, 0.60, 2001)
    for f in LEAKS:
        ub = CompressorUnit(base, pr, calibrate_leak_coefficient(base, pr, f, m0), p_main)

        def total(s: float) -> float:
            oa, ob = ua.operate((1 - s) * 2 * m0), ub.operate(s * 2 * m0)
            if not (oa["ok"] and ob["ok"]) or max(oa["u"], ob["u"]) > 1.0:
                return np.inf
            return oa["power_kW"] + ob["power_kW"]

        p_eq = total(0.5)
        coarse = np.array([total(s) for s in grid[::10]])
        j = int(np.argmin(coarse)) * 10
        fine = grid[max(j - 10, 0): j + 11]
        vals = np.array([total(s) for s in fine])
        s_opt, p_min = float(fine[int(np.argmin(vals))]), float(vals.min())
        en.append(dict(leak_B=f, P_equal_kW=p_eq, s_minpower=s_opt, P_min_kW=p_min,
                       saving_pct=100 * (1 - p_min / p_eq) if np.isfinite(p_eq) else np.nan))
        log.info("Energy, design feed %.1f kg/s, leak B %4.1f %%: 50/50 %s kW, best split %.4f -> %.0f kW",
                 2 * m0, 100 * f, f"{p_eq:.0f}" if np.isfinite(p_eq) else "infeasible", s_opt, p_min)

    for name, data in (("leak_sens_driver.csv", drv), ("leak_sens_placement.csv", plc), ("leak_sens_shape.csv", shp),
                       ("leak_sens_energy.csv", en)):
        write_csv(RESULTS_DIR / name, data)
    log.info("Done: %s", RESULTS_DIR)


if __name__ == "__main__":
    main()
