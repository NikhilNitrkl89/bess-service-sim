# `bess_service_sim` — Utility-Scale BESS Service Organization Simulator

Open-source Python framework for bottom-up modeling of utility-scale Battery Energy Storage System (BESS) service organizations across single-site (`N = 1`) and regional multi-site clusters (`N >= 1`) over a 15-year baseline horizon (scalable to longer horizons via configuration).

## Quick Start (Zero External Dependencies for Core Engine)

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 experiments/run_phase1_baseline.py
```

## Key Features Implemented (Phase 1)
- **Provenance-Tagged Configs:** Every parameter traces back to `../01_parameter_and_source_registry.md` (`VERIFIED_PRIMARY`, `ANALOGOUS_PROXY`, or `SENSITIVITY_PARAMETER`).
- **Stochastic Reliability Engine:** Weibull/exponential failure sampling across 5 BESS subsystem classes (`PCS`, `HVAC`, `BMS`, `Battery Module`, `MV Switchgear/Transformer`) with climate thermal multipliers and remote ROC triage filtering.
- **Discrete-Event Service Operations (`heapq` DES):** 5-clock downtime decomposition (`Triage`, `Queue Wait`, `Travel`, `Spare-Part Lead Time`, `Active Wrench`), technician pools, overtime emergency dispatch, risk-aware priority queuing, and two-echelon spare-parts inventory (site + regional hub + OEM).
- **Contractual Availability & LD Engine:** Capacity-weighted Equivalent Unavailable Hours (EUH), excused PM carve-out caps, and both Mode A (Revenue-Exposure) and Mode B (LTSA Fee-Multiplier) liquidated damages with annual caps and severe-breach tail tracking.
- **15-Year Financial Rollup & Sensitivity:** Divergent real escalators (labor inflation vs. hardware deflation) discounted to **NPV $/kWh** and **$/kW-yr**, direct parity comparison vs. NREL ATB and PNNL benchmarks, Monte Carlo P10/P50/P90 risk bands, and Tornado sensitivity analysis.
