"""Gain of the best split over the equal split for every sensitivity case.

Reads results/leak_sens_*.csv, so run ``scripts.sensitivity`` first.

Usage:  python -m scripts.robustness_figure
Writes: figures/fig_leak_robustness.png
"""
from compressor_pair import FIGURES_DIR, RESULTS_DIR
from compressor_pair.output import read_csv
from compressor_pair.plotting import BLUE, INK, MUTED, ORANGE, plt


def gain(rows: list[dict], f: float, **kw) -> float:
    """Gain (%) of the single row with leak f and the given column values."""
    r = [r for r in rows if abs(float(r["leak_B"]) - f) < 1e-9 and all(str(r[k]) == str(v) for k, v in kw.items())]
    assert len(r) == 1, (kw, len(r))
    return float(r[0]["gain_pct"])


def main() -> None:
    drv, plc, shp = (read_csv(RESULTS_DIR / n) for n in
                     ("leak_sens_driver.csv", "leak_sens_placement.csv", "leak_sens_shape.csv"))
    cases = [("Main case (driver 110 %)", drv, dict(driver="1.10")),
             ("Driver 100 %", drv, dict(driver="1.00")), ("Driver 120 %", drv, dict(driver="1.20")),
             ("Driver 110 %, constant torque", drv, dict(driver="1.10 constant torque")),
             ("No driver limit (speed binds)", drv, dict(driver="none")),
             ("Design feed at 90 % of map design flow", plc, dict(placement="0.9", driver="1.10")),
             ("Design feed at 110 % of map design flow", plc, dict(placement="1.1", driver="1.10")),
             ("Flatter head curve (b = 0.15)", shp, dict(slope_b="0.15", n_max="1.05", driver="1.10")),
             ("Steeper head curve (b = 0.45)", shp, dict(slope_b="0.45", n_max="1.05", driver="1.10")),
             ("Maximum speed 103 %", shp, dict(slope_b="0.25", n_max="1.03", driver="1.10")),
             ("Maximum speed 107 %", shp, dict(slope_b="0.25", n_max="1.07", driver="1.10"))]
    g4 = [gain(r, 0.04, **k) for _, r, k in cases]
    g10 = [gain(r, 0.10, **k) for _, r, k in cases]
    y = list(range(len(cases)))[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=160)
    ax.axvline(g4[0], color=BLUE, lw=1, ls="--", alpha=0.6)
    ax.axvline(g10[0], color=ORANGE, lw=1, ls="--", alpha=0.6)
    ax.scatter(g4, y, s=62, color=BLUE, edgecolor="white", lw=1.5, zorder=3, marker="o", label="unit B leak 4 %")
    ax.scatter(g10, y, s=62, color=ORANGE, edgecolor="white", lw=1.5, zorder=3, marker="s", label="unit B leak 10 %")
    for a, b, yy in zip(g4, g10, y):
        ax.text(a + 0.22, yy, f"{a:.1f}", fontsize=7.5, color=INK, va="center")
        ax.text(b + 0.22, yy, f"{b:.1f}", fontsize=7.5, color=INK, va="center")
    ax.set_yticks(y, [c[0] for c in cases], fontsize=8, color=INK)
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.7, len(cases) - 0.3)
    ax.set_xlabel("gain in maximum feed, best split vs 50/50 (%)", fontsize=9, color=INK)
    ax.set_title("The gain from a better split, for each assumption varied", fontsize=10, color=INK, loc="left", pad=24)
    ax.legend(fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(-0.01, 0.99), ncol=2)
    ax.grid(axis="x", color="#e4e3df", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    fig.tight_layout()
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / "fig_leak_robustness.png")


if __name__ == "__main__":
    main()
