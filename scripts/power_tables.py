"""Shaft power, leak power, energy balance and CO2 for each operating case.

Unit A at 1 % leak, unit B at 1 / 4 / 7 / 10 %. Cases:
    design feed, 50/50                 equal load
    design feed, equal margin (net)    equal-surge-margin split on measured flow
    design feed, min power             split that minimises total shaft power
    ceiling, best split                maximum feed
Per case: shaft power per unit and in total, power spent recompressing the leak (m_leak * head / eta), outlet
temperature, specific energy (kWh per tonne delivered), energy-balance residual (shaft power against net enthalpy
rise), feasibility and CO2.

CO2 for gas-turbine drive: fuel power = shaft power / ETA_GT, CO2 = fuel energy * EF_NG, continuous operation.
Motor and drive losses are neglected.

Usage:  python -m scripts.power_tables
Writes: results/tables_power.csv
"""
import logging

import numpy as np
from scipy.optimize import minimize_scalar

from compressor_pair import RESULTS_DIR
from compressor_pair.case import F_HEALTHY, P_D, P_S, T_S
from compressor_pair.model import CompressorUnit, calibrate_leak_coefficient, load_case, split_equal_margin
from compressor_pair.output import setup_logging, write_csv

log = logging.getLogger("power_tables")
EF_NG = 56.1          # t CO2 / TJ fuel, natural gas default, IPCC (2006) Guidelines Vol. 2 Ch. 2 Table 2.2
ETA_GT = 0.35         # assumed simple-cycle gas turbine efficiency
HOURS = 8760.0        # h/yr


def case_row(name: str, f: float, ua: CompressorUnit, ub: CompressorUnit, ma: float, mb: float, pr) -> dict:
    """Power, temperatures, limits and CO2 with net flows ma and mb on units A and B."""
    oa, ob = ua.operate(ma), ub.operate(mb)
    r = dict(leak_B=f, case=name, M_total=ma + mb, share_B=mb / (ma + mb))
    tot_p = tot_leak = 0.0
    feasible = True
    for tag, o, m in (("A", oa, ma), ("B", ob, mb)):
        if not o["ok"]:
            r[f"feasible_{tag}"] = False
            feasible = False
            continue
        p_leak = o["m_leak"] * o["hp"] / o["eta"]
        e_res = o["power_kW"] / (m * (pr.h(o["t_out"], P_D) - pr.h(T_S, P_S)) / 1000.0) - 1.0
        r.update({f"P_{tag}_kW": o["power_kW"], f"P_leak_{tag}_kW": p_leak, f"t_out_{tag}": o["t_out"],
                  f"speed_{tag}": o["n"], f"limit_{tag}": o["limit"], f"u_{tag}": o["u"],
                  f"energy_residual_{tag}": e_res})
        tot_p += o["power_kW"]
        tot_leak += p_leak
        feasible &= o["u"] <= 1.0 + 1e-9
    r.update(P_total_MW=tot_p / 1000.0, P_leak_total_MW=tot_leak / 1000.0, feasible=feasible,
             spec_energy_kWh_per_t=tot_p / ((ma + mb) * 3.6),
             co2_kt_per_yr=tot_p / 1000.0 / ETA_GT * HOURS * 3600.0 / 1e6 * EF_NG / 1000.0)
    return r


def min_power_split(ua: CompressorUnit, ub: CompressorUnit, m_tot: float) -> float:
    """Share of B minimising total shaft power at total feed m_tot, both units within all limits (bounded Brent)."""
    def cost(s: float) -> float:
        oa, ob = ua.operate((1 - s) * m_tot), ub.operate(s * m_tot)
        if not (oa["ok"] and ob["ok"]):
            return 1e12
        pen = 1e7 * (max(0.0, oa["u"] - 1.0) + max(0.0, ob["u"] - 1.0))
        return oa["power_kW"] + ob["power_kW"] + pen
    grid = np.linspace(0.42, 0.58, 65)
    s0 = float(grid[int(np.argmin([cost(s) for s in grid]))])
    res = minimize_scalar(cost, bounds=(s0 - 0.0025, s0 + 0.0025), method="bounded", options={"xatol": 1e-6})
    return float(res.x)


def main() -> None:
    setup_logging()
    case = load_case()
    pr, m0, mp, p_max = case.pr, case.m0, case.mp, case.p_max_kW
    ua = CompressorUnit(mp, pr, calibrate_leak_coefficient(mp, pr, F_HEALTHY, m0), p_max)
    ma_max, _ = ua.m_max(m0)
    rows = []
    for f in (0.01, 0.04, 0.07, 0.10):
        ub = CompressorUnit(mp, pr, calibrate_leak_coefficient(mp, pr, f, m0), p_max)
        mb_max, _ = ub.m_max(m0)
        m_tot = 2.0 * m0
        s_em = split_equal_margin(ua, ub, m_tot)
        s_mp = min_power_split(ua, ub, m_tot)
        for name, s in (("design feed, 50/50", 0.5), ("design feed, equal margin (net)", s_em),
                        ("design feed, min power", s_mp)):
            rows.append(case_row(name, f, ua, ub, (1 - s) * m_tot, s * m_tot, pr))
        rows.append(case_row("ceiling, best split", f, ua, ub, ma_max, mb_max, pr))
        for r in rows[-4:]:
            log.info("leak B %4.1f %% | %-31s | share B %.4f | %.1f kg/s | %.2f MW (leak %.2f MW) | %.1f kWh/t | "
                     "%.0f kt CO2/yr | %s", 100 * f, r["case"], r["share_B"], r["M_total"], r["P_total_MW"],
                     r["P_leak_total_MW"], r["spec_energy_kWh_per_t"], r["co2_kt_per_yr"],
                     "feasible" if r["feasible"] else "INFEASIBLE")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    write_csv(RESULTS_DIR / "tables_power.csv", rows, keys)
    worst = max(abs(r[k]) for r in rows for k in r if k.startswith("energy_residual"))
    log.info("CHECK energy balance: worst |shaft power / net enthalpy rise - 1| = %.1e", worst)


if __name__ == "__main__":
    main()
