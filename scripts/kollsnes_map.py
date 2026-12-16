"""Second map shape: a real gas export compressor (Kollsnes, 6970 rpm line).

The head and efficiency curves of the 6970 rpm speed line, digitised from Nørstebø (2008), Figs 5-3 and 5-4
(data/kollsnes_6970rpm.csv), are normalised to the best-efficiency point and compared with the synthetic map.
The leak study is then repeated with this shape (best point = design point) in place of the synthetic map.
Surge and stonewall of the figure at 6970 rpm are at about 8700 and 15050 m3/h.

Needs results/leak_summary.json and results/leak_tables.npz, so run ``scripts.leak_study`` first.

Usage:  python -m scripts.kollsnes_map
Writes: results/leak_sens_kollsnes.csv, figures/fig_kollsnes_map.png
"""
import json
import logging
from dataclasses import dataclass

import numpy as np

from compressor_pair import DATA_DIR, FIGURES_DIR, RESULTS_DIR
from compressor_pair.case import N_MAX_RPM
from compressor_pair.compressor_map import CompressorMap
from compressor_pair.gas import GasTables, NeqSimGas, build_tables, load_feed_gas
from compressor_pair.model import CompressorUnit, calibrate_leak_coefficient
from compressor_pair.output import setup_logging, write_csv
from compressor_pair.plotting import plt

log = logging.getLogger("kollsnes_map")
Q_SURGE_M3H, Q_CHOKE_M3H = 8700, 15050


class ShapeCurve:
    """Polynomial fit inside the digitised range, straight-line extension outside it."""

    def __init__(self, p: np.polynomial.Polynomial, lo: float, hi: float):
        self.p, self.lo, self.hi = p, lo, hi

    def __call__(self, x: float) -> float:
        p, lo, hi = self.p, self.lo, self.hi
        if x < lo:
            return float(p(lo) + p.deriv()(lo) * (x - lo))
        if x > hi:
            return float(p(hi) + p.deriv()(hi) * (x - hi))
        return float(p(x))


@dataclass
class KollsnesMap(CompressorMap):
    """Map with the digitised head and efficiency shape in place of the synthetic curves."""

    head_curve: ShapeCurve | None = None
    eff_curve: ShapeCurve | None = None

    def head(self, q, n):
        return self.h_d * (n / self.n_d) ** 2 * self.head_curve(float(self.phi(q, n)))

    def eff(self, q, n):
        return self.eta_d * max(self.eff_curve(float(self.phi(q, n))), 0.5 / self.eta_d)


def main() -> None:
    setup_logging()
    d = np.loadtxt(DATA_DIR / "kollsnes_6970rpm.csv", delimiter=",", skiprows=1)
    j = int(np.argmax(d[:, 2]))
    qb, hb, eb = d[j]
    ph, hh, ee = d[:, 0] / qb, d[:, 1] / hb, d[:, 2] / eb
    log.info("best point %.0f m3/h, %.0f m (%.1f kJ/kg), %.1f %%", qb, hb, hb * 9.81 / 1000, eb)
    log.info("phi   Kollsnes h  synthetic h | Kollsnes eta  synthetic eta")
    for x in (0.80, 0.90, 1.0, 1.05, 1.10, 1.15, 1.20, 1.30):
        log.info("%.2f  %.3f  %.3f | %.3f  %.3f", x, np.interp(x, ph, hh), 1.25 - 0.25 * x * x, np.interp(x, ph, ee),
                 1 - 0.5 * (x - 1) ** 2)

    head_curve = ShapeCurve(np.polynomial.Polynomial.fit(ph, hh, 5), ph[0], ph[-1])
    eff_curve = ShapeCurve(np.polynomial.Polynomial.fit(ph, ee, 6), ph[0], ph[-1])

    summ = json.loads((RESULTS_DIR / "leak_summary.json").read_text())
    m0, pmax = summ["m0"], summ["p_max_kW"]
    pr = GasTables(build_tables(NeqSimGas(load_feed_gas().x), RESULTS_DIR / "leak_tables.npz"))
    mp = KollsnesMap(q_d=summ["q_d"], n_d=1e4, h_d=summ["h_d"], eta_d=summ["eta_d"], n_max=N_MAX_RPM,
                     phi_s=Q_SURGE_M3H / qb, phi_c=Q_CHOKE_M3H / qb, head_curve=head_curve, eff_curve=eff_curve)
    log.info("surge %.2f, choke %.2f of best-point flow; head rise to surge %.3f", mp.phi_s, mp.phi_c,
             head_curve(mp.phi_s) - 1)
    rows = []
    for tag, pm in (("driver 110 %", pmax), ("no driver", None)):
        ua = CompressorUnit(mp, pr, calibrate_leak_coefficient(mp, pr, 0.01, m0), pm)
        ma, la = ua.m_max(m0)
        for f in (0.04, 0.07, 0.10):
            mb, lb = CompressorUnit(mp, pr, calibrate_leak_coefficient(mp, pr, f, m0), pm).m_max(m0)
            g = 100 * ((ma + mb) / (2 * min(ma, mb)) - 1)
            rows.append(dict(map="Kollsnes shape", driver=tag, leak_B=f, m_max_A=ma, limit_A=la, m_max_B=mb, limit_B=lb,
                             M_equal=2 * min(ma, mb), M_best=ma + mb, gain_pct=g))
            log.info("%s, leak B %.0f %%: A %.1f (%s), B %.1f (%s), 50/50 %.1f, best %.1f, gain %.2f %%",
                     tag, 100 * f, ma, la, mb, lb, 2 * min(ma, mb), ma + mb, g)
    write_csv(RESULTS_DIR / "leak_sens_kollsnes.csv", rows)

    x = np.linspace(0.65, 1.30, 100)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), dpi=200)
    for ax, ey, ky, lab in ((axs[0], 1.25 - 0.25 * x ** 2, hh, "head / head at best point"),
                            (axs[1], 1 - 0.5 * (x - 1) ** 2, ee, "efficiency / best efficiency")):
        ax.axvspan(1.0, 1.08, color="#f0e9d8", lw=0)
        ax.plot(x, ey, color="#2a78d6", lw=2, label="synthetic map")
        ax.plot(ph, ky, color="#eb6834", lw=2, label="Kollsnes (real)")
        ax.set_xlabel("flow / flow at best point", fontsize=8.5)
        ax.set_ylabel(lab, fontsize=8.5)
        ax.set_ylim(0.6, 1.25) if ax is axs[0] else ax.set_ylim(0.8, 1.05)
        ax.grid(color="#e8e7e3", lw=0.7)
        ax.tick_params(labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].legend(frameon=False, fontsize=8, loc="lower left")
    axs[1].text(1.04, 1.035, "operating\nrange", fontsize=7.5, ha="center", va="center", color="#52514e")
    fig.tight_layout()
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / "fig_kollsnes_map.png")


if __name__ == "__main__":
    main()
