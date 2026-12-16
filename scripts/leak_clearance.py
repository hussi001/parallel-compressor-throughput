"""Leak law against NeqSim's labyrinth seal calculator, and leak share -> balance-piston clearance.

A  Form: the pressure dependence of the model's law, sqrt((1 - r^2) / (N + ln(1/r))), against each method of
   NeqSim's LabyrinthSealFlowCalculator (Stodola, Egli, Vermes, Kearton, Neumann) at fixed geometry. A method
   whose m / (A sqrt(p rho)) is proportional to the model's factor over the outlet-pressure sweep has the same form.
A2 The case of the model: pressures fixed at 200 -> 70.5 bara, discharge temperature varied.
B  Clearance: the radial clearance that gives the design-feed leak of each wear level (f = 1, 4, 7, 10 %) on an
   assumed balance piston, against the nominal clearance s = 0.002 D (Lüdtke 2004, p. 217).

Assumed geometry:
    D = 240 mm  balance-piston diameter, the larger example piston of Lüdtke (2004), p. 215; 170 mm as sensitivity
    N = 25      teeth, middle of 20-30 for balance-piston seals of in-line compressors (Lüdtke 2004, p. 217)
    pitch 4 mm, tooth height 4 mm, tip width 0.3 mm (used only by the Vermes and Kearton carry-over terms)

Needs NeqSim >= 3.31.0, results/leak_summary.json and results/leak_ceiling_vs_leak.csv (run ``scripts.leak_study``
first).

Usage:  python -m scripts.leak_clearance
Writes: results/leak_clearance_form.csv, results/leak_clearance.csv, results/leak_clearance.log
"""
import json
import logging
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from compressor_pair import RESULTS_DIR
from compressor_pair.case import N_TEETH, P_D, P_S
from compressor_pair.gas import NeqSimGas, load_feed_gas
from compressor_pair.model import egli_factor
from compressor_pair.output import read_csv, setup_logging, write_csv

log = logging.getLogger("leak_clearance")
GEOM = dict(D_mm=240.0, n=25, pitch_mm=4.0, height_mm=4.0, tip_mm=0.3)
D_SENS_MM = (170.0, 240.0)
F_LEVELS = (0.01, 0.04, 0.07, 0.10)
METHODS = ("STODOLA", "EGLI", "VERMES", "KEARTON", "NEUMANN")


def calc(gas: NeqSimGas, method: str, c_mm: float, t_in_c: float, p_out: float, d_mm: float, n: int):
    """One NeqSim labyrinth calculation.

    Returns
    -------
    (mass flow kg/s, clearance area m2, inlet density kg/m3, choked)
    """
    from neqsim import jneqsim

    seal = jneqsim.process.equipment.compressor.seal
    g = seal.LabyrinthSealGeometry()
    g.setShaftDiameter(d_mm, "mm")
    g.setNumberOfTeeth(int(n))
    g.setRadialClearance(c_mm, "mm")
    g.setToothPitch(GEOM["pitch_mm"], "mm")
    g.setToothHeight(GEOM["height_mm"], "mm")
    g.setTipWidth(GEOM["tip_mm"], "mm")
    cl = seal.LabyrinthSealFlowCalculator(gas.fluid(), g)
    cl.setInletPressure(P_D, "bara")
    cl.setInletTemperature(t_in_c, "C")
    cl.setOutletPressure(p_out, "bara")
    cl.setMethod(getattr(seal.LabyrinthFlowMethod, method))
    cl.calculate()
    return (float(cl.getMassFlowRate("kg/s")), float(g.getClearanceArea()), float(cl.getInletDensity()),
            bool(cl.isChoked()))


def main() -> None:
    import neqsim

    setup_logging(RESULTS_DIR / "leak_clearance.log")
    log.info("NeqSim jar: %s", [j.name for j in (Path(neqsim.__file__).parent / "lib").glob("neqsim-*.jar")])
    gas = NeqSimGas(load_feed_gas().x)
    summ = json.loads((RESULTS_DIR / "leak_summary.json").read_text())
    m0, k_of = summ["m0"], summ["k_of"]
    t_out = {round(float(r["leak_B"]), 3): float(r["today_tout_B"])
             for r in read_csv(RESULTS_DIR / "leak_ceiling_vs_leak.csv")}

    # A: form at fixed geometry with the model's tooth count, outlet pressure swept
    td = t_out[0.04]
    rows, ratios = [], {m: [] for m in METHODS}
    for p_out in np.linspace(P_S, 180.0, 8):
        for m in METHODS:
            mdot, area, rho, ch = calc(gas, m, 0.5, td, float(p_out), GEOM["D_mm"], N_TEETH)
            ratio = mdot / (area * np.sqrt(P_D * 1e5 * rho)) / egli_factor(float(p_out), P_D, N_TEETH)
            ratios[m].append(ratio)
            rows.append(dict(p_out=round(float(p_out), 2), method=m, m_kg_s=mdot, ratio_to_ours=ratio, choked=ch))
    write_csv(RESULTS_DIR / "leak_clearance_form.csv", rows)
    log.info("A  form check, n = %d teeth, c = 0.5 mm: m / (A sqrt(p rho)) / model factor over p_out %.1f-180 bara",
             N_TEETH, P_S)
    for m in METHODS:
        r = np.array(ratios[m])
        log.info("   %-8s ratio %.4f .. %.4f  (spread %.2f %%)", m, r.min(), r.max(), 100 * (r.max() / r.min() - 1))

    # A2: pressures fixed at 200 -> 70.5 bara, discharge temperature varied
    log.info("A2 fixed pressures %.1f -> %.1f bara, discharge T swept 110-160 C, n = %d: m / sqrt(rho_d), normalised",
             P_D, P_S, N_TEETH)
    for m in METHODS:
        v = []
        for tdc in (110.0, 125.0, 140.0, 160.0):
            mdot, area, rho, ch = calc(gas, m, 0.5, tdc, P_S, GEOM["D_mm"], N_TEETH)
            v.append(mdot / np.sqrt(rho))
        v = np.array(v) / v[0]
        log.info("   %-8s %s  (max deviation from model %.2f %%)", m, " ".join(f"{a:.4f}" for a in v),
                 100 * np.abs(v - 1).max())

    # B: clearance for each wear level on the assumed piston
    out = []
    log.info("B  clearance giving the design-feed leak, n = %d teeth, outlet %.1f bara", GEOM["n"], P_S)
    for d_mm in D_SENS_MM:
        s_nom = 0.002 * d_mm
        for f in F_LEVELS:
            m_leak = f / (1.0 - f) * m0                     # f = m_L / (m0 + m_L)
            td = t_out[round(f, 3)]
            for m in ("VERMES", "NEUMANN", "KEARTON"):
                def g(c):
                    return calc(gas, m, c, td, P_S, d_mm, GEOM["n"])[0] - m_leak

                c = brentq(g, 0.01, 2.5, xtol=1e-4)    # NeqSim returns NaN above about 3 mm with this geometry
                out.append(dict(D_mm=d_mm, f=f, m_leak_kg_s=m_leak, t_d_C=td, method=m, c_mm=c,
                                c_over_nominal=c / s_nom, k_model_m2=k_of[str(f)]))
                log.info("   D %3.0f mm  f %4.1f %%  leak %5.2f kg/s  %-8s c = %.2f mm = %.1f x nominal (%.2f mm)",
                         d_mm, 100 * f, m_leak, m, c, c / s_nom, s_nom)
    write_csv(RESULTS_DIR / "leak_clearance.csv", out)


if __name__ == "__main__":
    main()
