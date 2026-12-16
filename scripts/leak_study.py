"""Main study: maximum feed of the pair against wear of one unit.

1. Effective map: net flow and pressure ratio along the speed lines for leak shares 0-10 %.
2. Maximum feed of the pair, unit A at 1 % leak and unit B swept 0-10 %: equal split against best split,
   binding limit, state of B at the design feed.
3. Equal-surge-margin baseline: B's surge margin set to give the same pressure-ratio buffer to surge as A;
   healthy-unit margin 7 / 10 / 13 %.
4. Second optimiser: SLSQP on the full problem against the sum of the unit maxima.

Usage:  python -m scripts.leak_study
Writes: results/leak_*.csv, results/leak_summary.json, results/leak_run.log, results/leak_tables.npz (property
        cache), figures/fig_leak_effective_map.png, figures/fig_leak_ceiling_vs_leak.png
"""
import json
import logging
from dataclasses import replace

import numpy as np

from compressor_pair import FIGURES_DIR, RESULTS_DIR
from compressor_pair.case import ASV_SWEEP, BASELINE_BASIS, ETA_ADIABATIC, F_HEALTHY, F_SWEEP, NU_LINES, P_D, P_S, T_S
from compressor_pair.model import (CompressorUnit, buffer_curve, calibrate_leak_coefficient, ceiling_equal_margin,
                                   ceiling_slsqp, load_case, worn_margin)
from compressor_pair.output import setup_logging, write_csv
from compressor_pair.plotting import AQUA, BLUE, INK, MUTED, ORANGE, VIOLET, plt, style

log = logging.getLogger("leak_study")


def main() -> None:
    setup_logging(RESULTS_DIR / "leak_run.log")
    FIGURES_DIR.mkdir(exist_ok=True)
    case = load_case()
    nq, pr, m0, mp, p_max, eta_d, pol = case.gas, case.pr, case.m0, case.mp, case.p_max_kW, case.eta_d, case.design
    log.info("== Anchor: %.1f kg/s per unit, %.1f -> %.1f bara (ratio %.3f), adiabatic %.2f -> polytropic %.4f",
             m0, P_S, P_D, P_D / P_S, ETA_ADIABATIC, eta_d)
    log.info("   driver limit: %s kW per unit", "none" if p_max is None else f"{p_max:.0f}")
    log.info("   design: q_d %.0f m3/h, h_d %.2f kJ/kg, power %.0f kW, outlet %.1f C (single phase in tables: %s)",
             mp.q_d, mp.h_d, pol["power_kW"], pol["t_out"], pr.single_phase)

    # Checks on the tables and the anchor
    errs = []
    for ts, pd, e in ((32.0, 190.0, 0.73), (48.0, 230.0, 0.66), (25.0, 200.0, eta_d)):
        d = nq.compress(ts, P_S, pd, e)
        errs.append(max(abs(pr.head(ts, pd, e) / d["hp"] - 1), abs(pr.t_out(ts, pd, e) - d["t_out"]) / 100))
    log.info("CHECK 1 table interpolation vs direct NeqSim: worst rel. error %.1e (head; outlet T per 100 K)",
             max(errs))
    o = CompressorUnit(mp, pr, 0.0).operate(m0)
    log.info("CHECK 2 no leak at design flow: speed %.2f rpm (10000), phi %.5f (1), power %.0f kW (anchor %.0f), "
             "outlet %.2f C (%.2f)", o["n"], o["phi"], o["power_kW"], pol["power_kW"], o["t_out"], pol["t_out"])

    # 1. Effective map
    f_map = (0.0, 0.01, 0.04, 0.10)
    k_of = {f: calibrate_leak_coefficient(mp, pr, f, m0) for f in sorted(set(f_map) | set(F_SWEEP.tolist()))}
    phis = np.linspace(mp.phi_s, mp.phi_c, 40)
    lines, rise = [], []
    for f in f_map:
        u = CompressorUnit(mp, pr, k_of[f])
        for nu in NU_LINES:
            sl = u.speed_line(nu, phis)
            for r in sl:
                r["f"] = f
            lines += sl
            if nu == 1.0:
                pr_s, pr_1 = sl[0]["pr"], np.interp(1.0, phis, [r["pr"] for r in sl])
                m_s, m_1 = sl[0]["m_net"], np.interp(1.0, phis, [r["m_net"] for r in sl])
                m_c = sl[-1]["m_net"]
                # stiffness at the surge control line: relative pressure-ratio change per relative net-flow change
                i10 = int(np.argmin(abs(phis - mp.phi_s / (1 - mp.asv))))
                dpr = (sl[i10 + 1]["pr"] - sl[i10 - 1]["pr"]) / sl[i10]["pr"]
                dm = (sl[i10 + 1]["m_net"] - sl[i10 - 1]["m_net"]) / sl[i10]["m_net"]
                rise.append(dict(f=f, pr_design=pr_1, pr_surge=pr_s, rise_to_surge_pct=100 * (pr_s / pr_1 - 1),
                                 m_net_surge=m_s, m_net_design=m_1, m_net_stonewall=m_c, window_kg_s=m_c - m_s,
                                 stiffness_at_scl=dpr / dm, leak_share_surge=sl[0]["m_leak"] / sl[0]["m_wheel"],
                                 leak_share_design=float(np.interp(1.0, phis,
                                                                   [r["m_leak"] / r["m_wheel"] for r in sl]))))
                r_ = rise[-1]
                log.info("== Effective map, leak %4.1f %%: design speed: surge at %.1f kg/s net, stonewall %.1f "
                         "(window %.1f); rise to surge %.2f %%; stiffness at SCL %.3f; leak share %.2f %% at design "
                         "-> %.2f %% at surge", 100 * f, m_s, m_c, m_c - m_s, r_["rise_to_surge_pct"],
                         r_["stiffness_at_scl"], 100 * r_["leak_share_design"], 100 * r_["leak_share_surge"])

    # 2. Two units, A at 1 %, B swept
    ua = CompressorUnit(mp, pr, k_of[F_HEALTHY], p_max)
    ma, la = ua.m_max(m0)
    oa_today = ua.operate(m0)
    rows = []
    for f in F_SWEEP:
        ub = CompressorUnit(mp, pr, k_of[float(f)], p_max)
        mb, lb = ub.m_max(m0)
        m_opt, m_eq = ma + mb, 2.0 * min(ma, mb)
        ob = ub.operate(m0)
        rows.append(dict(leak_B=float(f), m_max_A=ma, limit_A=la, m_max_B=mb, limit_B=lb, M_equal=m_eq,
                         bind_equal=("B " + lb) if mb <= ma else ("A " + la), M_best=m_opt, s_best=mb / m_opt,
                         gain_pct=100 * (m_opt / m_eq - 1), headroom_equal_pct=100 * (m_eq / (2 * m0) - 1),
                         headroom_best_pct=100 * (m_opt / (2 * m0) - 1), today_speed_B=ob["n"],
                         today_tout_B=ob["t_out"],
                         today_tmix_B=ob["t_mix"], today_power_B=ob["power_kW"], today_spec_power_B=ob["power_kW"] / m0,
                         today_phi_B=ob["phi"], today_u_B=ob["u"], today_limit_B=ob["limit"],
                         today_driver_B=ob.get("u_driver", np.nan)))
        r = rows[-1]
        log.info("== Ceiling, leak B %4.1f %%: m_max A %.1f (%s), B %.1f (%s) | 50/50 %.1f kg/s (%+.1f %% vs design), "
                 "best %.1f (%+.1f %%), share B %.3f, gain %.2f %% | B at design feed: %.0f rpm, outlet %.1f C, "
                 "suction after mixing %.1f C, %.1f kJ/kg", 100 * f, ma, la, mb, lb, m_eq, r["headroom_equal_pct"],
                 m_opt, r["headroom_best_pct"], r["s_best"], r["gain_pct"], ob["n"], ob["t_out"], ob["t_mix"],
                 ob["power_kW"] / m0)

    r1 = next(r for r in rows if abs(r["leak_B"] - F_HEALTHY) < 1e-9)
    log.info("CHECK 3 equal leaks (A = B = 1 %%): best share %.5f (0.5), gain %.2e %% (0)",
             r1["s_best"], r1["gain_pct"])
    oo = ua.operate(m0)
    e_bal = oo["power_kW"] / (m0 * (pr.h(oo["t_out"], P_D) - pr.h(T_S, P_S)) / 1000.0) - 1.0
    log.info("CHECK 4 energy balance, unit A at design feed: shaft power vs net enthalpy rise %.1e (0); "
             "leak share %.4f (%.2f)", e_bal, oo["leak_share"], F_HEALTHY)
    r4 = next(r for r in rows if abs(r["leak_B"] - 0.04) < 1e-9)
    ub4 = CompressorUnit(mp, pr, k_of[0.04], p_max)
    mg = np.linspace(0.97 * r4["M_best"], 1.01 * r4["M_best"], 41)
    sg = np.linspace(r4["s_best"] - 0.01, r4["s_best"] + 0.01, 41)
    m_grid = max((m for m in mg if any(max(ua.util((1 - s) * m), ub4.util(s * m)) <= 1.0 for s in sg)), default=np.nan)
    log.info("CHECK 5 brute-force grid at B = 4 %%: best %.2f kg/s, grid %.2f kg/s (step %.2f)",
             r4["M_best"], m_grid, mg[1] - mg[0])
    log.info("Unit A at design feed (1 %% leak): %.0f rpm, phi %.4f, outlet %.1f C, worst u %.3f (%s)",
             oa_today["n"], oa_today["phi"], oa_today["t_out"], oa_today["u"], oa_today["limit"])

    # 3. Worn-unit margin, equal-surge-margin baseline, healthy-unit margin 7 / 10 / 13 %
    phis_b = np.linspace(mp.phi_s, mp.phi_c, 161)
    curves = {float(f): buffer_curve(CompressorUnit(mp, pr, k_of[float(f)]), phis_b) for f in F_SWEEP}
    base_rows = []
    for asv_h in ASV_SWEEP:
        ua_m = CompressorUnit(replace(mp, asv=asv_h), pr, k_of[F_HEALTHY], p_max)
        ma_m, la_m = ua_m.m_max(m0)
        for f in F_SWEEP:
            asv_b, sm_net_b, buf = worn_margin(curves[F_HEALTHY], curves[float(f)], phis_b, mp.phi_s, asv_h)
            ub_m = CompressorUnit(replace(mp, asv=asv_b), pr, k_of[float(f)], p_max)
            mb_m, lb_m = ub_m.m_max(m0)
            m_em, s_em, bind_em = ceiling_equal_margin(ua_m, ub_m, m0)
            m_eq, m_best = 2.0 * min(ma_m, mb_m), ma_m + mb_m
            base_rows.append(dict(basis=BASELINE_BASIS, margin_healthy=asv_h, leak_B=float(f), margin_B_impeller=asv_b,
                                  margin_B_net=sm_net_b, pr_buffer=buf, M_equal=m_eq, M_equal_margin=m_em,
                                  s_equal_margin=s_em, bind_equal_margin=bind_em, M_best=m_best, s_best=mb_m / m_best,
                                  limit_A=la_m, limit_B=lb_m, gain_vs_5050_pct=100 * (m_best / m_eq - 1),
                                  gain_vs_equal_margin_pct=100 * (m_best / m_em - 1)))
            r = base_rows[-1]
            log.info("== Baselines, margin %2.0f %%, leak B %4.1f %%: B margin %.2f %% (impeller) / %.2f %% (net), "
                     "PR buffer %.2f %% | 50/50 %.1f, equal margin %.1f (share B %.3f, %s), best %.1f | "
                     "gain vs 50/50 %.2f %%, vs equal margin %.2f %%", 100 * asv_h, 100 * f, 100 * asv_b,
                     100 * sm_net_b, 100 * buf, m_eq, m_em, s_em, bind_em, m_best, r["gain_vs_5050_pct"],
                     r["gain_vs_equal_margin_pct"])
    r6 = next(r for r in base_rows if abs(r["leak_B"] - F_HEALTHY) < 1e-9 and abs(r["margin_healthy"] - 0.10) < 1e-9)
    log.info("CHECK 6 rule on equal units: B margin %.5f (0.10), equal-margin share %.5f (0.5), "
             "equal-margin feed %.2f = 50/50 %.2f", r6["margin_B_impeller"], r6["s_equal_margin"], r6["M_equal_margin"],
             r6["M_equal"])

    # 4. SLSQP on the full problem against the decomposition (sum of unit maxima)
    opt_rows = []
    for f in (0.01, 0.04, 0.07, 0.10):
        rb = next(r for r in rows if abs(r["leak_B"] - f) < 1e-9)
        so = ceiling_slsqp(ua, CompressorUnit(mp, pr, k_of[f], p_max), m0)
        opt_rows.append(dict(leak_B=f, M_decomposition=rb["M_best"], s_decomposition=rb["s_best"], M_slsqp=so["M"],
                             s_slsqp=so["s"], slsqp_ok=so["ok"], slsqp_evals=so["nfev"],
                             diff_pct=100 * (so["M"] / rb["M_best"] - 1)))
        log.info("== Optimisers, leak B %4.1f %%: decomposition %.3f kg/s (share %.4f) | SLSQP %.3f kg/s (share %.4f), "
                 "%s, %d unit evaluations | difference %+.4f %%", 100 * f, rb["M_best"], rb["s_best"], so["M"], so["s"],
                 "converged" if so["ok"] else so["msg"], so["nfev"], opt_rows[-1]["diff_pct"])

    for name, data in (("leak_effective_map.csv", lines), ("leak_rise_to_surge.csv", rise),
                       ("leak_ceiling_vs_leak.csv", rows), ("leak_baselines_margins.csv", base_rows),
                       ("leak_optimisers.csv", opt_rows)):
        write_csv(RESULTS_DIR / name, data)
    (RESULTS_DIR / "leak_summary.json").write_text(json.dumps(dict(
        m0=m0, p_max_kW=p_max, eta_d=eta_d, q_d=mp.q_d, h_d=mp.h_d, power_design_kW=pol["power_kW"],
        t_out_design=pol["t_out"], k_of={str(k): v for k, v in k_of.items()}, table_err=max(errs),
        grid_check=[r4["M_best"], m_grid]), indent=1))

    cols = {0.0: INK, 0.01: BLUE, 0.04: ORANGE, 0.10: VIOLET}
    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=160)
    for f in f_map:
        for nu in NU_LINES:
            sl = [r for r in lines if r["f"] == f and r["nu"] == nu]
            ax.plot([r["m_net"] for r in sl], [r["pr"] for r in sl], color=cols[f], lw=2 if nu == 1.0 else 1,
                    alpha=1 if nu == 1.0 else 0.55, label=f"leak {100 * f:.0f} %" if nu == 1.0 else None)
            ax.plot(sl[0]["m_net"], sl[0]["pr"], "o", color=cols[f], ms=4)
    ax.axhline(P_D / P_S, color=MUTED, lw=1, ls="--")
    ax.text(ax.get_xlim()[0], P_D / P_S, " duty: 70.5 -> 200 bara", fontsize=7, color=MUTED, va="bottom")
    ax.set_xlabel("net flow delivered by the unit (kg/s)", fontsize=9, color=INK)
    ax.set_ylabel("pressure ratio (-)", fontsize=9, color=INK)
    ax.set_title("Effective map: same impeller, growing leak (speed 90 / 100 / 105 %; dot = surge)", fontsize=10,
                 color=INK, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_leak_effective_map.png")
    plt.close(fig)

    x = 100 * F_SWEEP
    fig, ax = plt.subplots(figsize=(6.6, 4.3), dpi=160)
    ax.plot(x, [r["M_best"] for r in rows], color=BLUE, lw=2, marker="o", ms=4, label="best split")
    ax.plot(x, [r["M_equal"] for r in rows], color=ORANGE, lw=2, marker="s", ms=4, label="equal split (50/50)")
    em = {a: [r["M_equal_margin"] for r in base_rows if abs(r["margin_healthy"] - a) < 1e-9] for a in ASV_SWEEP}
    ax.fill_between(x, np.minimum(em[ASV_SWEEP[0]], em[ASV_SWEEP[-1]]), np.maximum(em[ASV_SWEEP[0]], em[ASV_SWEEP[-1]]),
                    color=AQUA, alpha=0.15, lw=0)
    ax.plot(x, em[0.10], color=AQUA, lw=2, marker="D", ms=4,
            label=f"equal surge margin, {BASELINE_BASIS} flow (10 %; band 7-13 %)")
    ax.axhline(2 * m0, color=MUTED, lw=1, ls="--")
    ax.text(x[0], 2 * m0, f" design feed: {2 * m0:.0f} kg/s", fontsize=8, color=INK, va="bottom")
    ax.set_xlabel("leak of unit B, share of impeller flow at the design feed (%); unit A at 1 %", fontsize=9, color=INK)
    ax.set_ylabel("maximum feed, both units (kg/s)", fontsize=9, color=INK)
    ax.set_title("Maximum feed vs wear of one unit (70.5 -> 200 bara, driver limit 110 % of rated)", fontsize=10,
                 color=INK, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_leak_ceiling_vs_leak.png")
    plt.close(fig)
    log.info("Done: results in %s, figures in %s", RESULTS_DIR, FIGURES_DIR)


if __name__ == "__main__":
    main()
