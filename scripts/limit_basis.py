"""Does it matter on which flow the surge and stonewall limits are read?

Main model: limits on the impeller flow (net + leak, at the mixed suction temperature).
Variant: limits on the net flow at the unit's inlet (25 C), as a suction flow meter outside the casing sees it.
Speed and driver limits are the same in both. Ceilings for A at 1 % and B swept 0-10 %, equal and best split,
and the equal-surge-margin ceiling with the margin read on either basis.

Usage:  python -m scripts.limit_basis
Writes: results/limit_basis.csv, results/limit_basis_equal_margin.csv
"""
import logging

from compressor_pair import RESULTS_DIR
from compressor_pair.case import F_HEALTHY, F_SWEEP, P_D, P_S, T_S
from compressor_pair.model import (CompressorUnit, calibrate_leak_coefficient, ceiling_equal_margin, load_case,
                                   split_equal_margin)
from compressor_pair.output import setup_logging, write_csv

log = logging.getLogger("limit_basis")


class NetBasisUnit(CompressorUnit):
    """Same unit, with the surge and stonewall utilisations computed on the net inlet flow."""

    def operate(self, m: float, pd: float = P_D) -> dict:
        o = super().operate(m, pd)
        if not o["ok"]:
            return o
        mp = self.mp
        phi_net = mp.phi(m / self.pr.rho(T_S, P_S) * 3600.0, o["n"])
        o["u_surge"] = mp.asv / max(1.0 - mp.phi_s / phi_net, 1e-9)
        o["u_stonewall"] = mp.stone / max(mp.phi_c / phi_net - 1.0, 1e-9)
        keys = [k for k in ("u_speed", "u_surge", "u_stonewall", "u_driver") if k in o]
        lim = max(keys, key=lambda k: o[k])
        o.update(u=o[lim], limit=lim[2:], phi_imp=o["phi"], phi=phi_net)   # phi = what the surge controller reads
        return o


def main() -> None:
    setup_logging()
    case = load_case()
    pr, m0, mp, p_max = case.pr, case.m0, case.mp, case.p_max_kW
    rows = []
    for basis, cls in (("impeller", CompressorUnit), ("net", NetBasisUnit)):
        ua = cls(mp, pr, calibrate_leak_coefficient(mp, pr, F_HEALTHY, m0), p_max)
        ma, la = ua.m_max(m0)
        for f in F_SWEEP:
            ub = cls(mp, pr, calibrate_leak_coefficient(mp, pr, float(f), m0), p_max)
            mb, lb = ub.m_max(m0)
            m_eq, m_best = 2.0 * min(ma, mb), ma + mb
            rows.append(dict(basis=basis, leak_B=float(f), m_max_A=ma, limit_A=la, m_max_B=mb, limit_B=lb, M_equal=m_eq,
                             M_best=m_best, gain_pct=100 * (m_best / m_eq - 1)))
            log.info("%-8s leak B %4.1f %%: A %.2f (%s), B %.2f (%s) | 50/50 %.2f, best %.2f, gain %.2f %%",
                     basis, 100 * f, ma, la, mb, lb, m_eq, m_best, rows[-1]["gain_pct"])
    imp = {r["leak_B"]: r for r in rows if r["basis"] == "impeller"}
    worst = max(abs(r["M_best"] / imp[r["leak_B"]]["M_best"] - 1) for r in rows if r["basis"] == "net")
    log.info("Largest difference in the best-split ceiling, net vs impeller basis: %.4f %%", 100 * worst)

    # Equal-surge-margin ceiling, both units at 10 %: margin read on impeller flow and on net flow
    em = []
    for basis, cls in (("impeller", CompressorUnit), ("net", NetBasisUnit)):
        ua = cls(mp, pr, calibrate_leak_coefficient(mp, pr, F_HEALTHY, m0), p_max)
        for f in (0.01, 0.04, 0.07, 0.10):
            ub = cls(mp, pr, calibrate_leak_coefficient(mp, pr, f, m0), p_max)
            m_em, s_em, bind = ceiling_equal_margin(ua, ub, m0, basis)
            s_today = split_equal_margin(ua, ub, 2 * m0, basis)
            em.append(dict(basis=basis, leak_B=f, M_equal_margin=m_em, s_equal_margin=s_em, bind=bind,
                           s_at_design_feed=s_today))
            log.info("equal surge margin, %-8s leak B %4.1f %%: ceiling %.2f kg/s (share B %.4f, %s); "
                     "share B at design feed %.4f", basis, 100 * f, m_em, s_em, bind, s_today)
    write_csv(RESULTS_DIR / "limit_basis_equal_margin.csv", em)
    write_csv(RESULTS_DIR / "limit_basis.csv", rows)


if __name__ == "__main__":
    main()
