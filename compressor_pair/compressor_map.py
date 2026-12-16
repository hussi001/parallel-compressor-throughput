"""Synthetic dimensionless compressor map.

The map follows the fan (similarity) laws. With the relative flow coefficient
phi = (Q / Q_d) / (N / N_d) and the relative head h = H / (H_d (N / N_d)^2):

    h(phi)   = 1.25 - 0.25 phi^2
    eta(phi) = eta_d (1 - 0.5 (phi - 1)^2)

so the design point (phi = 1) gives the design head H_d and the design polytropic
efficiency eta_d at the design speed N_d. The speed line ends at the surge point
phi_s and the stonewall point phi_c.
"""
from dataclasses import dataclass


@dataclass
class CompressorMap:
    """Dimensionless map scaled to a design point.

    Parameters
    ----------
    q_d : design actual suction volume flow (m3/h)
    n_d : design speed (rpm)
    h_d : design polytropic head (kJ/kg)
    eta_d : design polytropic efficiency (-)
    n_max : maximum continuous speed (rpm)
    phi_s, phi_c : surge and stonewall flow coefficients (-)
    asv : surge control margin, SM = 1 - Q_surge / Q on a speed line (-)
    stone : stonewall margin (-)
    """

    q_d: float
    n_d: float
    h_d: float
    eta_d: float
    n_max: float
    phi_s: float = 0.65
    phi_c: float = 1.30
    asv: float = 0.10
    stone: float = 0.05

    def phi(self, q, n):
        """Relative flow coefficient at volume flow q (m3/h) and speed n (rpm)."""
        return (q / self.q_d) / (n / self.n_d)

    def head(self, q, n):
        """Polytropic head (kJ/kg)."""
        phi = self.phi(q, n)
        return self.h_d * (n / self.n_d) ** 2 * (1.25 - 0.25 * phi ** 2)

    def eff(self, q, n):
        """Polytropic efficiency (-)."""
        phi = self.phi(q, n)
        return self.eta_d * (1.0 - 0.5 * (phi - 1.0) ** 2)
