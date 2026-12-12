# Renewable Energy Maximization in New England

OR 6205: Deterministic Operations Research, Fall 2026 · Zachary Dihel, Santiago Del Moral, Yu-Chieh Chen

A linear program that decides how much new solar, onshore wind and 4-hour battery storage New England should build under an annual budget, to maximize the renewable energy delivered to load over all 8,760 hours of 2025.

| Notebook | What it does |
|---|---|
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Santitruco/Renewable-Energy-Maximization-in-New-England/blob/main/python%20notebook/OR_project_Data.ipynb) `OR_project_Data.ipynb` | Runs the whole project: steps 1–4 and the verification checks |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Santitruco/Renewable-Energy-Maximization-in-New-England/blob/main/python%20notebook/LP.ipynb) `LP.ipynb` | A short walkthrough: builds the model and solves one scenario ($0.5B/yr) |

## Main results

With ATB capacity factors and the largest capacity caps tested (6,708 MW solar, 1,735 MW onshore wind, 1,106 MW battery):

- **Build order:** onshore wind first, then solar, then batteries.
- **Delivered renewables** rise from 12.27 TWh/yr with no new build to 29.64 TWh/yr with every cap filled, 25.7% of 2025 demand.
- **Diminishing returns:** the budget's shadow price falls from about 26,800 MWh per extra $1M at small budgets to about 4,800 at $1B.
- **Capacity, not money, is the limit:** above about $1.13B/yr the budget stops binding.

## How to run

### In Google Colab (recommended)

1. Click **Open in Colab** next to `OR_project_Data.ipynb` above.
2. Choose **Runtime → Run all**. The first cell clones this repository, so no Google Drive or file uploads are needed. A full run takes about 6–8 minutes.

### On your own computer

```bash
git clone https://github.com/Santitruco/Renewable-Energy-Maximization-in-New-England.git
cd Renewable-Energy-Maximization-in-New-England
pip install -r requirements.txt
cd "python notebook"
python step1_simplex_tableau_toy.py         # toy model, every tableau printed
python step2_simplex_hourly_slice.py 2      # 48-hour slice: our simplex vs HiGHS (use 7 for one week)
python step3_full_year_scenarios.py sweep   # full year; also run with: grid, theta
python step4_plot_results.py                # shadow_price_vs_budget.png
python verify_model.py                      # 32 deterministic checks
```

Step 3 appends to `results_<mode>.csv`, so delete the old file before rerunning a mode.

## Repository structure

```
├── README.md
├── requirements.txt
├── data/
│   ├── lp_inputs_hourly.csv             model input: 8,760 hours × 27 columns
│   ├── ISNE2025.xlsx                    EIA-930 hourly data for ISO New England
│   ├── ISNE_2025_solar_CF_hourly.csv    hourly solar capacity factor
│   ├── ATB_2025_new_england_summary.csv NREL ATB 2025 costs and capacity factors
│   ├── 2025_daygenbyfuel.xlsx           ISO-NE daily generation by fuel (cross-check)
│   └── 2025_smd_hourly.xlsx             ISO-NE hourly demand (cross-check)
└── python notebook/
    ├── OR_project_Data.ipynb            runs everything
    ├── LP.ipynb                         short walkthrough
    ├── lp_model.py                      builds the LP (constraints C1–C7) as sparse matrices
    ├── simplex.py                       our two-phase tableau simplex
    ├── step1_simplex_tableau_toy.py
    ├── step2_simplex_hourly_slice.py
    ├── step3_full_year_scenarios.py
    ├── step4_plot_results.py
    ├── verify_model.py
    ├── results_sweep.csv, results_grid.csv, results_theta.csv
    └── shadow_price_vs_budget.png
```

## Data

| File | Source | Used for |
|---|---|---|
| `lp_inputs_hourly.csv` | Built from `ISNE2025.xlsx` and `ISNE_2025_solar_CF_hourly.csv`, with capacity factors scaled to NREL ATB 2025 | All model inputs that vary by hour |
| `ISNE2025.xlsx` | EIA-930 Hourly Electric Grid Monitor, ISO New England balancing authority ("Adjusted" series) | Demand, generation by fuel, net imports |
| `ISNE_2025_solar_CF_hourly.csv` | Derived from EIA-930 solar generation | Hourly solar capacity factor |
| `ATB_2025_new_england_summary.csv` | NREL Annual Technology Baseline 2025 | Costs and average capacity factors |
| `2025_daygenbyfuel.xlsx`, `2025_smd_hourly.xlsx` | ISO New England | Cross-checks of generation and demand |

Capacity caps come from the 2025 EIA-860 survey (proposed generators and storage) and ISO New England's 2034 solar forecast; see the report for details.

Main columns of `lp_inputs_hourly.csv` (MW in each hour, which equals MWh because each step is one hour):

- `D`: demand
- `Fixed`: nuclear + hydro + biomass/other + existing pumped storage + existing batteries + net imports
- `S`, `W`: existing solar and wind visible to the grid operator
- `CF_s_obs`, `CF_s_atb`, `CF_w_obs`, `CF_w_atb`, `CF_o`: capacity factors (observed 2025, scaled to ATB, offshore placeholder)
- `TH0`: baseline thermal output (D − Fixed − S − W); `HR`: room for wind, solar and thermal (D − Fixed)

## Verification

`verify_model.py` runs 32 deterministic checks, and all pass: matrix structure against the formulation, feasibility of the full-year solution, two hand checks, strong duality and complementary slackness, the exact thermal floor at which the model becomes infeasible, and economic sanity across the budget sweep. Steps 1 and 2 also show that our own simplex and HiGHS reach the same objective and dual prices.

## Known limitations

- Single node: no transmission limits inside New England.
- One weather year (2025); the offshore wind hourly profile is a placeholder.
- EIA-930 wind data likely include Vineyard Wind's test output, so the observed wind capacity factor may be slightly high.
- When the budget does not bind, the LP has many equally optimal solutions, so battery size and cycling in those runs are not unique.

## Use of AI

The code in this repository was written with substantial help from Claude (Anthropic). We reran it ourselves and verified it with the checks above; the Verification and Methodology section of our report describes how AI was used.
