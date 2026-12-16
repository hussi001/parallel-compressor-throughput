"""Case definition: duty, wear levels and operating limits of the 2 x 50 % compressor pair.

Each unit compresses half of the design feed in one casing from 70.5 to 200 bara. The driver
limit follows the API 617 minimum power reserve of 10 % (Lüdtke 2004, pp. 194, 305); driver
power as an operating limit of a gas export compressor: Nørstebø (2008), p. 44. The surge
margin is defined as in Casari et al. (2021), Eq. 1.
"""
import numpy as np

P_S = 70.5                  # bara, suction pressure
T_S = 25.0                  # C, suction temperature
P_D = 200.0                 # bara, discharge pressure
ETA_ADIABATIC = 0.75        # adiabatic efficiency at the design point; sets the polytropic design efficiency
N_DESIGN_RPM = 10000.0
N_MAX_RPM = 10500.0         # maximum continuous speed 105 % of rated, Lüdtke (2004) p. 249
N_TEETH = 25                # balance-piston labyrinth, middle of 20-30 teeth, Lüdtke (2004) p. 217
F_HEALTHY = 0.01            # leak share of the healthy unit A
DRIVER_MARGIN = 0.10        # driver rated at 110 % of the design shaft power (None = no driver limit)
F_SWEEP = np.round(np.arange(0.0, 0.1001, 0.01), 3)    # leak shares of the worn unit B
ASV_SWEEP = (0.07, 0.10, 0.13)                          # surge control margin of the healthy unit
NU_LINES = (0.90, 1.00, 1.05)                           # speed lines of the effective map (share of design speed)
BASELINE_BASIS = "net"      # flow read by the equal-surge-margin rule: "net" (measured) or "impeller"
