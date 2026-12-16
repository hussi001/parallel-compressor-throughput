# Maximum Throughput of a Parallel Compressor Configuration

Steady-state model of two parallel centrifugal compressors (2 x 50 %) where one unit is worn. Wear is modelled as
internal leakage over the balance piston. The model finds the largest total feed the pair can take, the operating
limit that sets it, and how much a better load split gains over an equal split and over an equal-surge-margin
split. Real-gas properties come from NeqSim (Peng-Robinson). This repository holds the code that produces the
results of the project thesis.

## What the model does

- Real-gas properties from NeqSim's Peng-Robinson equation of state; polytropic head by the Schultz (1962) method.
  The properties are tabulated once and interpolated with cubic splines.
- A synthetic dimensionless compressor map, scaled with the fan laws so its design point is the design duty.
- Wear as a lumped internal leak from discharge to suction, following Egli's labyrinth law. The leak is throttled
  and mixed into the suction, so the impeller sees the net flow plus the leak at a higher temperature.
- Operating limits as utilisations: maximum continuous speed, surge control margin, stonewall margin and driver
  power.
- Maximum feed of the pair for the equal split, the best split and the equal-surge-margin split, checked with an
  SLSQP optimiser over the full problem.
- Sensitivity studies (driver limit, placement on the map, head-curve slope, maximum speed, a second map shape
  from a real export compressor, suction pressure and gas composition), shaft power and CO2 per operating case,
  and a check of the leak law against NeqSim's labyrinth seal calculator.

## Repository structure

```
compressor_pair/            model package
    case.py                 duty, wear levels and limits of the case
    gas.py                  feed gas, NeqSim fluid and compressor, property tables
    compressor_map.py       synthetic dimensionless map
    model.py                compressor unit with leak, limits, calibration, ceilings, splits, optimiser
    output.py               logging and CSV output
    plotting.py             figure style
scripts/                    one entry point per study
data/                       feed gas and the digitised second map (see data/README.md)
requirements.txt
```

The scripts write to `results/` and `figures/`, which are created on the first run.

## Installation

Requires Python 3.12 (tested with 3.12.10) and a 64-bit Java runtime, version 17 or newer, which NeqSim needs
through JPype. Java must be on the `PATH` or set in `JAVA_HOME`.

```
python -m venv .venv
.venv/Scripts/activate        # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the results

Run from the repository root. Run `leak_study` first: it builds the property tables (`results/leak_tables.npz`)
and writes the results that `maps`, `kollsnes_map` and `leak_clearance` read. Run `sensitivity` before
`robustness_figure`. Each script takes from under a minute to a few minutes.

| Command | Study | Writes |
|---|---|---|
| `python -m scripts.leak_study` | Effective map, maximum feed against wear of unit B, equal-surge-margin baseline, SLSQP check | `results/leak_effective_map.csv`, `leak_rise_to_surge.csv`, `leak_ceiling_vs_leak.csv`, `leak_baselines_margins.csv`, `leak_optimisers.csv`, `leak_summary.json`, `leak_run.log`; `figures/fig_leak_effective_map.png`, `fig_leak_ceiling_vs_leak.png` |
| `python -m scripts.sensitivity` | Driver limit, placement on the map, head-curve slope, maximum speed, minimum-power split | `results/leak_sens_driver.csv`, `leak_sens_placement.csv`, `leak_sens_shape.csv`, `leak_sens_energy.csv`, `leak_sens_run.log` |
| `python -m scripts.robustness_figure` | Gain of the best split for every sensitivity case | `figures/fig_leak_robustness.png` |
| `python -m scripts.maps` | Maps in real units; operating points on the impeller and net bases | `results/maps_operating_points.csv`; `figures/fig_map_vendor.png`, `fig_map_two_bases.png` |
| `python -m scripts.limit_basis` | Surge and stonewall limits read on impeller flow against net flow | `results/limit_basis.csv`, `limit_basis_equal_margin.csv` |
| `python -m scripts.power_tables` | Shaft power, leak power, energy balance and CO2 per operating case | `results/tables_power.csv` |
| `python -m scripts.suction_pressure_and_gas` | Effect of suction pressure and molar mass on the binding limit | `results/suction_pressure_and_gas.csv` |
| `python -m scripts.kollsnes_map` | Leak study repeated with the map shape of a real export compressor | `results/leak_sens_kollsnes.csv`; `figures/fig_kollsnes_map.png` |
| `python -m scripts.leak_clearance` | Leak law against NeqSim's labyrinth seal calculator; leak share as balance-piston clearance | `results/leak_clearance_form.csv`, `leak_clearance.csv`, `leak_clearance.log` |

## Case

- Two identical units in parallel, 2 x 50 %, each one casing from 70.5 bara and 25 C to 200 bara.
- Design feed 513.2 kg/s in total (256.6 kg/s per unit), lean natural gas (see `data/README.md`).
- Map anchored on the design duty at 75 % adiabatic efficiency (polytropic 78.2 %), design speed 10 000 rpm.
- Healthy unit A with 1 % leak; worn unit B swept from 0 to 10 % leak (share of impeller flow at the design feed).
- Limits: maximum continuous speed 105 %, surge control margin 10 % (7 and 13 % as sensitivity), stonewall margin
  5 %, driver power 110 % of the design shaft power.

## Main assumptions

- Steady state; suction state and discharge pressure fixed.
- One lumped leak per casing over the balance piston (25 labyrinth teeth); the leak jet adds no aerodynamic loss.
- The healthy map is unchanged by wear; all wear effects come through the leak flow and the suction heating.
- Limits act on the impeller flow at the mixed suction temperature; the equal-surge-margin controller reads the
  measured net flow with the same setting on both units.
- Single-phase gas throughout (checked over the property tables).
- The best split is the sum of the units' individual maxima; an SLSQP optimiser on the full problem confirms it.

## References

- Casari, N. et al. (2021). Dynamic model of multistage centrifugal compressor with a stage-by-stage anti-surge
  recirculating system. ASME Turbo Expo 2021. doi:10.1115/GT2021-04273
- IPCC (2006). Guidelines for National Greenhouse Gas Inventories, Vol. 2, Ch. 2, Table 2.2.
- Lüdtke, K.H. (2004). Process Centrifugal Compressors. Springer. doi:10.1007/978-3-662-09449-5
- Marechale, R., Ji, M. and Cave, M. (2015). Experimental and numerical investigation of labyrinth seal clearance
  impact on centrifugal impeller performance. ASME Turbo Expo 2015. doi:10.1115/GT2015-43778
- Nørstebø, V.S. (2008). Optimum Operation of Gas Export Systems. PhD thesis, NTNU.
- Schultz, J.M. (1962). The polytropic analysis of centrifugal compressors. J. Eng. Power 84(1), 69-82.
  doi:10.1115/1.3673381

## Citation

If you use this code, please cite the thesis:

> Maximum Throughput of a Parallel Compressor Configuration. Project thesis, TEP4521, NTNU, 2026.

## License

To be added.
