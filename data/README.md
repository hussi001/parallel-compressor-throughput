# Data

## `feed_gas.json`

Feed gas taken from the reference process model: Peng-Robinson fluid, 15 components with mole fractions in `x`
(water is zero and is dropped), inlet 25 C and 7050 kPa (70.5 bara), and mass flow 256.59 kg/s per unit (half of the
design feed of 513.2 kg/s). The code reads `components`, `x`, `t_in_C`, `p_in_kPa` and `mass_flow_kg_s`. The other
fields hold the reference model's own compression results and are not used.

## `kollsnes_6970rpm.csv`

The 6970 rpm speed line of a Kollsnes gas export compressor, digitised from Nørstebø (2008), Figs 5-3 (head) and
5-4 (efficiency). The traced curves were fitted with polynomials (degree 5 for head, 6 for efficiency) and sampled at
62 flows from 8800 to 14900 m3/h. Reading accuracy is about 1 % in head and flow.

| Column | Unit | Meaning |
|---|---|---|
| `q_m3h` | m3/h | actual inlet volume flow |
| `head_m` | m | head |
| `eff_pct` | % | efficiency |

Nørstebø, V.S. (2008). *Optimum Operation of Gas Export Systems*. PhD thesis, Norwegian University of Science and
Technology (NTNU).
