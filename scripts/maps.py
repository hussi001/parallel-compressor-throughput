"""Compressor maps in real units, with the operating points of the pair.

Vendor-form map of one unit: polytropic head against actual inlet volume flow at the impeller, speed lines,
surge line, surge control line (10 %), stonewall limit (5 %), maximum speed (105 %), driver limit (110 % of rated
power, at the suction state without leak heating) and polytropic efficiency contours.

The same operating points on two bases:
    impeller basis: head against impeller volume flow (net + leak, at the mixed suction temperature); one map
                    for both units, the points move.
    net basis:      discharge pressure against net mass flow delivered by the unit; the worn unit's speed line
                    shifts to lower flow as the leak grows.
Points: design feed at equal split, and the best-split ceiling (read from results/leak_ceiling_vs_leak.csv,
so run ``scripts.leak_study`` first).

Usage:  python -m scripts.maps
Writes: figures/fig_map_vendor.png, figures/fig_map_two_bases.png, results/maps_operating_points.csv
"""
import logging

import numpy as np
from scipy.optimize import brentq

from compressor_pair import FIGURES_DIR, RESULTS_DIR
from compressor_pair.case import P_D, P_S, T_S
from compressor_pair.compressor_map import CompressorMap
from compressor_pair.model import CompressorUnit, calibrate_leak_coefficient, load_case
from compressor_pair.output import read_csv, setup_logging, write_csv
from compressor_pair.plotting import AQUA, BLUE, INK, MUTED, ORANGE, VIOLET, plt, style

log = logging.getLogger("maps")
NU_MAP = (0.80, 0.85, 0.90, 0.95, 1.00, 1.05)
F_B = (0.04, 0.07, 0.10)
COL_B = {0.0: MUTED, 0.01: BLUE, 0.04: AQUA, 0.07: ORANGE, 0.10: VIOLET}


def driver_line(mp: CompressorMap, rho: float, p_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Points (q, head) where shaft power = p_max, one per speed, at suction density rho (no leak heating)."""
    qs, hs = [], []
    for nu in np.linspace(0.80, 1.05, 26):
        n = nu * mp.n_d

        def pw(ph):
            q = ph * mp.q_d * nu
            return rho * ph * mp.q_d * nu / 3600.0 * mp.head(q, n) / mp.eff(q, n) - p_max

        if pw(mp.phi_s) < 0 < pw(mp.phi_c):
            ph = brentq(pw, mp.phi_s, mp.phi_c)
            qs.append(ph * mp.q_d * nu)
            hs.append(mp.head(ph * mp.q_d * nu, n))
    return np.array(qs), np.array(hs)


def draw_impeller_map(ax, mp: CompressorMap, rho: float, p_max: float, nus=NU_MAP, labels: bool = True) -> None:
    """Speed lines and limits on the impeller basis (head against inlet volume flow)."""
    phis = np.linspace(mp.phi_s, mp.phi_c, 60)
    for nu in nus:
        q = phis * mp.q_d * nu
        hh = mp.head(q, nu * mp.n_d)
        ax.plot(q, hh, color=INK, lw=1.6 if nu == 1.05 else 0.9)
        if labels:
            ax.text(q[-1], hh[-1], f" {100 * nu:.0f} %", fontsize=7, color=INK, va="center")
    nu = np.linspace(min(nus) * 0.97, 1.08, 40)
    for ph, ls, col, lab in ((mp.phi_s, "-", "#c0392b", "surge line"),
                             (mp.phi_s / (1.0 - mp.asv), "--", "#c0392b", "surge control line (10 %)"),
                             (mp.phi_c / (1.0 + mp.stone), "--", MUTED, "stonewall limit (5 %)")):
        q = ph * mp.q_d * nu
        ax.plot(q, mp.head(q, nu * mp.n_d), color=col, lw=1.2, ls=ls, label=lab)
    qd, hd = driver_line(mp, rho, p_max)
    ax.plot(qd, hd, color="#8e6c00", lw=1.4, ls="-.", label="driver limit (110 % of rated power)")
    # efficiency depends on phi only, so each efficiency contour is two parabolas through the origin
    for e in (0.74, 0.76, 0.78):
        x = 1.0 - e / mp.eta_d
        if x < 0:
            continue
        for ph in (1.0 - np.sqrt(2 * x), 1.0 + np.sqrt(2 * x)):
            if mp.phi_s <= ph <= mp.phi_c:
                q = ph * mp.q_d * nu
                ax.plot(q, mp.head(q, nu * mp.n_d), color=MUTED, lw=0.6, ls=":")
                if labels:
                    ax.text(q[0], mp.head(q[0], nu[0] * mp.n_d), f"{e:.2f}", fontsize=6, color=MUTED, ha="center",
                            va="top")


def main() -> None:
    setup_logging()
    FIGURES_DIR.mkdir(exist_ok=True)
    case = load_case()
    pr, m0, mp, p_max = case.pr, case.m0, case.mp, case.p_max_kW
    rho = pr.rho(T_S, P_S)
    k = {f: calibrate_leak_coefficient(mp, pr, f, m0) for f in (0.0, 0.01, *F_B)}
    ceil = {round(float(r["leak_B"]), 3): r for r in read_csv(RESULTS_DIR / "leak_ceiling_vs_leak.csv")}
    ua = CompressorUnit(mp, pr, k[0.01], p_max)

    pts = []
    for f in F_B:
        ub = CompressorUnit(mp, pr, k[f], p_max)
        c = ceil[f]
        for case_name, unit, name, m in (("design feed 50/50", ua, "A", m0), ("design feed 50/50", ub, "B", m0),
                                         ("best-split ceiling", ua, "A", float(c["m_max_A"])),
                                         ("best-split ceiling", ub, "B", float(c["m_max_B"]))):
            o = unit.operate(m)
            pts.append(dict(leak_B=f, case=case_name, unit=name, m_net=o["m"], m_leak=o["m_leak"],
                            q_impeller_m3h=o["q"], head_kJkg=o["hp"], speed_rpm=o["n"], eta_p=o["eta"],
                            power_kW=o["power_kW"], t_mix=o["t_mix"], t_out=o["t_out"], p_out=P_D, limit=o["limit"],
                            u=o["u"]))
            r = pts[-1]
            log.info("leak B %4.1f %% | %-18s | %s: net %.1f kg/s, leak %.2f kg/s, impeller %.0f m3/h, "
                     "head %.1f kJ/kg, %.0f rpm, %.0f kW, binding %s (u %.3f)", 100 * f, case_name, name, r["m_net"],
                     r["m_leak"], r["q_impeller_m3h"], r["head_kJkg"], r["speed_rpm"], r["power_kW"], r["limit"],
                     r["u"])
    write_csv(RESULTS_DIR / "maps_operating_points.csv", pts)

    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=160)
    draw_impeller_map(ax, mp, rho, p_max)
    a = next(p for p in pts if p["unit"] == "A" and p["case"].startswith("design"))
    ax.plot(a["q_impeller_m3h"], a["head_kJkg"], "o", color=BLUE, ms=6, label="unit A, 1 % leak")
    for f in F_B:
        b = next(p for p in pts if p["unit"] == "B" and p["leak_B"] == f and p["case"].startswith("design"))
        ax.plot(b["q_impeller_m3h"], b["head_kJkg"], "o", color=COL_B[f], ms=6, label=f"unit B, {100 * f:.0f} % leak")
    ax.set_xlabel("actual inlet volume flow at the impeller (m3/h)", fontsize=9, color=INK)
    ax.set_ylabel("polytropic head (kJ/kg)", fontsize=9, color=INK)
    ax.set_title(f"Map of one unit, 70.5 -> 200 bara; points at the design feed ({2 * m0:.0f} kg/s), 50/50",
                 fontsize=10, color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_map_vendor.png")
    plt.close(fig)

    fig, (axl, axr) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)
    draw_impeller_map(axl, mp, rho, p_max, nus=(0.95, 1.00, 1.05))
    phis = np.linspace(mp.phi_s, mp.phi_c, 40)
    for f in (0.0, 0.01, *F_B):
        sl = CompressorUnit(mp, pr, k[f]).speed_line(1.0, phis)
        axr.plot([r["m_net"] for r in sl], [r["pd"] for r in sl], color=COL_B[f], lw=1.6,
                 label=f"leak {100 * f:.0f} %" + (" (unit A)" if f == 0.01 else ""))
    axr.axhline(P_D, color=MUTED, lw=0.8, ls="--")
    for p in pts:
        col = BLUE if p["unit"] == "A" else COL_B[p["leak_B"]]
        mk = "o" if p["case"].startswith("design") else "s"
        if p["unit"] == "A" and p["leak_B"] != F_B[0]:
            continue                                       # unit A is the same point in every case
        axl.plot(p["q_impeller_m3h"], p["head_kJkg"], mk, color=col, ms=6, mfc=col if mk == "o" else "white", mew=1.5)
        axr.plot(p["m_net"], p["p_out"], mk, color=col, ms=6, mfc=col if mk == "o" else "white", mew=1.5)
    axl.set_xlabel("impeller inlet volume flow, net + leak (m3/h)", fontsize=9, color=INK)
    axl.set_ylabel("polytropic head (kJ/kg)", fontsize=9, color=INK)
    axl.set_title("Impeller basis: one map, the points move", fontsize=10, color=INK, loc="left")
    axl.legend(fontsize=7, frameon=False, loc="lower left")
    axr.set_xlabel("net mass flow delivered by the unit (kg/s)", fontsize=9, color=INK)
    axr.set_ylabel("discharge pressure (bara), suction 70.5 bara", fontsize=9, color=INK)
    axr.set_title("Net basis: B's map shifts with the leak (design speed line)", fontsize=10, color=INK, loc="left")
    axr.plot([], [], "o", color=MUTED, ms=6, label="design feed, 50/50")
    axr.plot([], [], "s", color=MUTED, mfc="white", mew=1.5, ms=6, label="best-split ceiling")
    axr.plot([], [], "--", color=MUTED, lw=0.8, label="duty: 200 bara")
    axr.legend(fontsize=7, frameon=False, loc="lower left")
    for ax in (axl, axr):
        style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_map_two_bases.png")
    plt.close(fig)
    log.info("Done: figures/fig_map_vendor.png, figures/fig_map_two_bases.png, results/maps_operating_points.csv")


if __name__ == "__main__":
    main()
