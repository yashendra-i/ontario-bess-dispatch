# Ontario Commercial BESS Dispatch Optimization (`ontario-bess-dispatch`)

An 8,760-hour (full-year) power systems simulation and linear optimization model evaluating behind-the-meter Battery Energy Storage System (BESS) dispatch for a commercial facility in Ontario, Canada.

![BESS Results Dashboard](bess_results_dashboard.png)

## System & Tariff Specifications
- **Commercial Facility Load:** 250 kW peak demand (~1,063 MWh/year) with weekday/weekend occupancy and seasonal HVAC variations.
- **Rooftop Solar PV:** 150 kW DC array with 96% inverter efficiency (~170.7 MWh/year).
- **LFP Battery Storage:** 100 kW bidirectional inverter / 250 kWh capacity, 94% one-way charge/discharge efficiency, 10%–90% State-of-Charge (SoC) operating bounds.
- **Utility Tariff:** Ontario Energy Board (OEB) seasonal Time-of-Use rates effective Nov 1, 2026 ($0.091/kWh Off-Peak, $0.146/kWh Mid-Peak, $0.189/kWh On-Peak) plus a $12.00/kW-month commercial peak demand charge.

## Simulation Results (8,760 Hours)

| Dispatch Strategy | TOU Energy Cost | Demand Charges | Total Annual Bill | Annual Savings | Annual Peak |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (No BESS)** | $115,585.65 | $30,491.40 | **$146,077.05** | — | 237.1 kW |
| **Rule-Based Heuristic** | $111,374.88 | $32,228.40 | **$143,603.28** | $2,473.77 (1.7%) | 241.0 kW |
| **SciPy LP Optimizer (HiGHS)** | $112,026.72 | $21,376.59 | **$133,403.31** | **$12,673.74 (8.7%)** | **168.0 kW (-29.1%)** |

### Key Engineering Takeaway
A naive rule-based controller charging at full 100 kW at the start of Off-Peak hours (7:00 PM) creates a new evening demand spike (241.0 kW vs. 237.1 kW baseline). Formulating the 8,760-hour dispatch problem as a sparse Linear Program (`scipy.optimize.linprog` with HiGHS) co-optimizes TOU arbitrage and monthly peak shaving, cutting peak grid demand by **29.1%** and increasing annual savings **5.1x** over heuristic control.

## How to Run
```bash
pip install -r requirements.txt
python bess_sim.py