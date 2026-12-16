"""Compressor unit with internal leakage, its operating limits, and the feed ceilings of the pair.

Model
-----
* Each unit is one casing with the synthetic map (``compressor_map``), scaled with the fan laws so its
  design point is the design duty (half the design feed, 70.5 -> 200 bara) at the polytropic efficiency
  equivalent to 75 % adiabatic.
* Wear is internal leakage over the balance piston: a lumped leak from the discharge back to the suction,
  around the healthy map. The leak follows Egli's labyrinth law in the form of Marechale et al. (2015), Eq. 2,

      m_leak = K sqrt(p_d rho_d) sqrt((1 - (p_s/p_d)^2) / (N + ln(p_d/p_s))),

  with N teeth. K is calibrated so the leak is a given share f of the impeller flow at the design feed;
  more wear is a larger K (a larger clearance).
* The leak is throttled at constant enthalpy and mixed into the suction. The map and its limits act on the
  impeller flow (net + leak) at the mixed suction temperature. The leak jet adds no aerodynamic loss.
* Limits, as utilisations (<= 1 is feasible): maximum continuous speed, surge control margin, stonewall
  margin and driver power. Surge margin as Casari et al. (2021), Eq. 1: SM = (Q - Q_surge) / Q.
* The maximum feed of the pair with the best split is the sum of the units' maxima; with an equal split it
  is twice the smaller maximum. The equal-surge-margin split and an SLSQP optimiser over the full problem
  are the comparisons.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize

from . import RESULTS_DIR
from .case import BASELINE_BASIS, DRIVER_MARGIN, ETA_ADIABATIC, N_DESIGN_RPM, N_MAX_RPM, N_TEETH, P_D, P_S, T_S
from .compressor_map import CompressorMap
from .gas import ETA_COMP, P_COMP, FeedGas, GasTables, NeqSimGas, build_tables, load_feed_gas


def egli_factor(ps: float, pd: float, n_teeth: int = N_TEETH) -> float:
    """Pressure-ratio factor of the labyrinth law, sqrt((1 - r^2) / (N + ln(1/r))) with r = ps / pd."""
    r = ps / pd
    return float(np.sqrt((1.0 - r ** 2) / (n_teeth + np.log(1.0 / r))))


@dataclass
class CompressorUnit:
    """One casing: the map on the impeller side plus a lumped leak with coefficient k.

    Parameters
    ----------
    mp : compressor map
    pr : gas property tables
    k : leak coefficient (m2); 0 = no leak
    p_max_kW : driver limit on shaft power; None = no driver limit
    const_torque : available driver power proportional to speed (p_max_kW at design speed)
    """

    mp: CompressorMap
    pr: GasTables
    k: float = 0.0
    p_max_kW: float | None = None
    const_torque: bool = False

    def leak(self, pd: float, td: float) -> float:
        """Leak mass flow (kg/s) for the discharge state (pd, td) at the fixed suction pressure."""
        return self.k * np.sqrt(pd * 1e5 * self.pr.rho(td, pd)) * egli_factor(P_S, pd)

    def operate(self, m: float, pd: float = P_D) -> dict:
        """State of the unit delivering net mass flow m (kg/s) from (P_S, T_S) to pd.

        Solved by fixed-point iteration on the leak loop (leak flow and mixed suction temperature), with the
        speed found by Brent's method on the map head against the required head at each step.
        """
        pr, mp = self.pr, self.mp
        hs = pr.h(T_S, P_S)
        t_mix, td, ml = T_S, None, 0.0
        for _ in range(60):
            mw = m + ml
            q = mw / pr.rho(t_mix, P_S) * 3600.0

            def f(n):
                return mp.head(q, n) - pr.head(t_mix, pd, float(np.clip(mp.eff(q, n), ETA_COMP[0], ETA_COMP[-1])))

            try:
                n = brentq(f, 0.3 * mp.n_d, 2.0 * mp.n_d, xtol=1e-6)
            except ValueError:
                return dict(ok=False)
            eta = mp.eff(q, n)
            if not ETA_COMP[0] <= eta <= ETA_COMP[-1]:
                return dict(ok=False)
            td_new = pr.t_out(t_mix, pd, eta)
            ml_new = self.leak(pd, td_new)
            t_mix_new = pr.t_at_suction((m * hs + ml_new * pr.h(td_new, pd)) / (m + ml_new)) if ml_new > 0 else T_S
            done = (td is not None and abs(td_new - td) < 1e-6 and abs(ml_new - ml) < 1e-8
                    and abs(t_mix_new - t_mix) < 1e-6)
            td, ml, t_mix = td_new, ml_new, t_mix_new
            if done:
                break
        else:
            raise RuntimeError("leak loop did not converge")
        mw = m + ml
        q = mw / pr.rho(t_mix, P_S) * 3600.0
        n = brentq(lambda n: mp.head(q, n)
                   - pr.head(t_mix, pd, float(np.clip(mp.eff(q, n), ETA_COMP[0], ETA_COMP[-1]))),
                   0.3 * mp.n_d, 2.0 * mp.n_d, xtol=1e-9)
        phi, eta = mp.phi(q, n), mp.eff(q, n)
        hp = pr.head(t_mix, pd, eta)
        u = dict(speed=n / mp.n_max, surge=mp.asv / max(1.0 - mp.phi_s / phi, 1e-9),
                 stonewall=mp.stone / max(mp.phi_c / phi - 1.0, 1e-9))
        power = mw * hp / eta
        if self.p_max_kW is not None:
            u["driver"] = power / (self.p_max_kW * (n / mp.n_d if self.const_torque else 1.0))
        lim = max(u, key=u.get)
        phi_net = mp.phi(m / pr.rho(T_S, P_S) * 3600.0, n)   # what a suction flow meter outside the casing reads
        return dict(ok=True, m=m, m_leak=ml, leak_share=ml / mw, t_mix=t_mix, t_out=pr.t_out(t_mix, pd, eta), q=q, n=n,
                    phi=phi, phi_net=phi_net, eta=eta, hp=hp, power_kW=power, u=u[lim], limit=lim,
                    **{f"u_{k}": v for k, v in u.items()})

    def util(self, m: float) -> float:
        """Largest utilisation at net flow m; inf if no operating point exists."""
        o = self.operate(m)
        return o["u"] if o["ok"] else np.inf

    def m_max(self, m_ref: float) -> tuple[float, str]:
        """Largest net flow with every utilisation <= 1, and the limit that sets it."""
        ms = np.linspace(0.5 * m_ref, 1.6 * m_ref, 45)
        g = np.array([self.util(m) - 1.0 for m in ms])
        feas = np.where(g <= 0.0)[0]
        if feas.size == 0:
            return np.nan, "none"
        j = int(feas[-1])
        if j == len(ms) - 1:
            raise ValueError("upper limit beyond the scan")
        m = float(brentq(lambda x: self.util(x) - 1.0, ms[j], ms[j + 1], xtol=1e-6))
        return m, self.operate(m)["limit"]

    def speed_line(self, nu: float, phis: np.ndarray) -> list[dict]:
        """Effective characteristic at speed nu * n_d: net flow and pressure ratio for each impeller phi."""
        pr, mp = self.pr, self.mp
        hs = pr.h(T_S, P_S)
        out = []
        for ph in phis:
            n = nu * mp.n_d
            q = ph * mp.q_d * nu
            hw, eta = mp.head(q, n), mp.eff(q, n)
            t_mix, ml, pd = T_S, 0.0, None
            for _ in range(80):
                pd_new = brentq(lambda p: pr.head(t_mix, p, eta) - hw, P_COMP[0], P_COMP[-1], xtol=1e-7)
                td = pr.t_out(t_mix, pd_new, eta)
                mw = q * pr.rho(t_mix, P_S) / 3600.0
                ml_new = self.leak(pd_new, td)
                mn = mw - ml_new
                t_new = pr.t_at_suction((mn * hs + ml_new * pr.h(td, pd_new)) / mw) if ml_new > 0 else T_S
                done = pd is not None and abs(pd_new - pd) < 1e-7 and abs(t_new - t_mix) < 1e-7
                pd, ml, t_mix = pd_new, ml_new, t_new
                if done:
                    break
            else:
                raise RuntimeError("speed-line loop did not converge")
            mw = q * pr.rho(t_mix, P_S) / 3600.0
            out.append(dict(nu=nu, phi=ph, m_wheel=mw, m_net=mw - ml, m_leak=ml, pd=pd, pr=pd / P_S, t_mix=t_mix,
                            power_kW=mw * hw / eta, eta=eta))
        return out


def calibrate_leak_coefficient(mp: CompressorMap, pr: GasTables, f: float, m0: float) -> float:
    """Leak coefficient giving leak share f of the impeller flow at net flow m0 and the design duty."""
    if f <= 0.0:
        return 0.0

    def g(k: float) -> float:
        return CompressorUnit(mp, pr, k).operate(m0)["leak_share"] - f

    k1 = 1e-6
    while g(k1) < 0.0:
        k1 *= 2.0
    return float(brentq(g, 0.0, k1, xtol=1e-14))


# ------------------------------------------------------------------------------------------------ design case
@dataclass
class Case:
    """The anchored design case shared by the studies."""

    feed: FeedGas
    gas: NeqSimGas
    pr: GasTables
    m0: float              # kg/s, design net flow per unit
    eta_d: float           # polytropic efficiency equivalent to ETA_ADIABATIC at the design duty
    design: dict           # NeqSim polytropic compression at the design point (hp, t_out, power_kW)
    mp: CompressorMap
    p_max_kW: float | None


def load_case(tables_cache=RESULTS_DIR / "leak_tables.npz") -> Case:
    """Load the feed gas, build or read the property tables, and anchor the map on the design duty.

    The polytropic design efficiency is the one that gives the same shaft power as ETA_ADIABATIC; the map's
    design flow, head and efficiency are then the design point, so a unit without leak runs at design speed.
    """
    feed = load_feed_gas()
    gas = NeqSimGas(feed.x)
    pr = GasTables(build_tables(gas, tables_cache))
    m0 = feed.m
    iso = gas.compress(T_S, P_S, P_D, ETA_ADIABATIC, m=m0, polytropic=False)
    eta_d = float(brentq(lambda e: gas.compress(T_S, P_S, P_D, e, m=m0)["power_kW"] - iso["power_kW"], 0.6, 0.9,
                         xtol=1e-6))
    pol = gas.compress(T_S, P_S, P_D, eta_d, m=m0)
    mp = CompressorMap(q_d=m0 / pr.rho(T_S, P_S) * 3600.0, n_d=N_DESIGN_RPM, h_d=pol["hp"], eta_d=eta_d,
                       n_max=N_MAX_RPM)
    p_max = None if DRIVER_MARGIN is None else (1.0 + DRIVER_MARGIN) * pol["power_kW"]
    return Case(feed, gas, pr, m0, eta_d, pol, mp, p_max)


# ------------------------------------------------------------------------------------ baselines and optimisers
def surge_margin(o: dict, mp: CompressorMap) -> float:
    """Surge margin of an operating point on the impeller flow, SM = 1 - Q_surge / Q (Casari et al. 2021, Eq. 1)."""
    return 1.0 - mp.phi_s / o["phi"]


def buffer_curve(u: CompressorUnit, phis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Design-speed line: pressure-ratio buffer to surge, PR_surge / PR(phi) - 1, and net flow, for each phi."""
    sl = u.speed_line(1.0, phis)
    prs = np.array([r["pr"] for r in sl])
    return prs[0] / prs - 1.0, np.array([r["m_net"] for r in sl])


def worn_margin(curve_a, curve_b, phis: np.ndarray, phi_s: float, asv_h: float) -> tuple[float, float, float]:
    """Surge margin of the worn unit B that gives it the same pressure-ratio buffer to surge as healthy A at asv_h.

    Pressure-ratio form of the surge margin: Casari et al. (2021), Eq. 30.

    Returns
    -------
    (B's margin on impeller flow, the same point as a margin on net flow, the pressure-ratio buffer)
    """
    b = float(np.interp(phi_s / (1.0 - asv_h), phis, curve_a[0]))
    phi_b = float(np.interp(b, curve_b[0], phis))           # the buffer rises monotonically with phi on a speed line
    sm_net = 1.0 - curve_b[1][0] / float(np.interp(phi_b, phis, curve_b[1]))
    return 1.0 - phi_s / phi_b, sm_net, b


def split_equal_margin(ua: CompressorUnit, ub: CompressorUnit, m_tot: float, basis: str = BASELINE_BASIS) -> float:
    """Share of B that puts both units at equal distance to their surge control lines.

    basis "net": the controller reads measured net flow, with the surge line of the new machine and the same
    margin setting on both units, so equal margin is equal measured flow coefficient. "impeller": margins on
    impeller flow, each unit with its own margin setting.
    """
    def g(s: float) -> float:
        oa, ob = ua.operate((1.0 - s) * m_tot), ub.operate(s * m_tot)
        if basis == "net":
            return ob["phi_net"] - oa["phi_net"]
        return (surge_margin(oa, ua.mp) - ua.mp.asv) - (surge_margin(ob, ub.mp) - ub.mp.asv)
    return float(brentq(g, 0.35, 0.65, xtol=1e-10))


def ceiling_equal_margin(ua: CompressorUnit, ub: CompressorUnit, m0: float,
                         basis: str = BASELINE_BASIS) -> tuple[float, float, str]:
    """Largest total feed under the equal-surge-margin split; returns (feed, B's share, binding unit and limit)."""
    def g(m_tot: float) -> float:
        s = split_equal_margin(ua, ub, m_tot, basis)
        return max(ua.util((1.0 - s) * m_tot), ub.util(s * m_tot)) - 1.0
    ms = np.linspace(1.6 * m0, 2.6 * m0, 41)
    vals = np.array([g(m) for m in ms])
    feas = np.where(vals <= 0.0)[0]
    if feas.size == 0 or feas[-1] == len(ms) - 1:
        raise ValueError("equal-margin ceiling outside the scan")
    j = int(feas[-1])
    m = float(brentq(g, ms[j], ms[j + 1], xtol=1e-6))
    s = split_equal_margin(ua, ub, m, basis)
    oa, ob = ua.operate((1.0 - s) * m), ub.operate(s * m)
    return m, s, ("A " + oa["limit"]) if oa["u"] >= ob["u"] else ("B " + ob["limit"])


def ceiling_slsqp(ua: CompressorUnit, ub: CompressorUnit, m0: float) -> dict:
    """Maximise the total feed over (feed, split) with every limit of both units as a constraint (SLSQP)."""
    cache: dict = {}
    keys = ("u_speed", "u_surge", "u_stonewall") + (("u_driver",) if ua.p_max_kW is not None else ())

    def state(u: CompressorUnit, m: float) -> dict:
        key = (id(u), float(m))
        if key not in cache:
            cache[key] = u.operate(m)
        return cache[key]

    def cons(x: np.ndarray) -> np.ndarray:
        m_tot, s = 2.0 * m0 * x[0], x[1]
        oa, ob = state(ua, (1.0 - s) * m_tot), state(ub, s * m_tot)
        if not (oa["ok"] and ob["ok"]):
            return -np.ones(2 * len(keys))
        return np.array([1.0 - oa[k] for k in keys] + [1.0 - ob[k] for k in keys])

    res = minimize(lambda x: -x[0], x0=np.array([1.0, 0.5]), jac=lambda x: np.array([-1.0, 0.0]), method="SLSQP",
                   bounds=[(0.8, 1.4), (0.35, 0.65)], constraints=[{"type": "ineq", "fun": cons}],
                   options={"ftol": 1e-12, "maxiter": 300, "eps": 1e-6})
    return dict(M=2.0 * m0 * float(res.x[0]), s=float(res.x[1]), ok=bool(res.success), nfev=len(cache),
                msg=str(res.message))
