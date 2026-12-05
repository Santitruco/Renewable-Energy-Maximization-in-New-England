"""
STEP 3 -- Full 8,760-hour model (~96,000 variables, ~79,000 rows) solved with
the HiGHS *dual simplex* (scipy method="highs-ds"): the same algorithm family
as steps 1-2, but sparse (LU-factored basis, never a dense tableau).

Usage:
  python step3_full_year_scenarios.py grid      # 72-run grid of Section 7
  python step3_full_year_scenarios.py theta     # thermal-floor sensitivity
  python step3_full_year_scenarios.py sweep     # fine budget sweep (Section 9)
Results append to results_<mode>.csv.
"""
import sys, time, itertools
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from lp_model import load_data, build, PARAMS

df = load_data()
D_TOT = df["D"].sum()
HYD_BIO = df["WAT"].sum() + df["OTH"].sum()
T = len(df); tt = np.arange(T)


def solve(B, Us, Uw, theta, cf):
    m = build(df, B=B, Us=Us, Uw=Uw, theta=theta, cf_basis=cf)
    t0 = time.time()
    r = linprog(m["c"], A_ub=m["A_ub"], b_ub=m["b_ub"], A_eq=m["A_eq"], b_eq=m["b_eq"],
                bounds=m["bounds"], method="highs-ds")
    sec = time.time() - t0
    if r.status != 0:
        return {"B_$bn": B / 1e9, "Us": Us, "Uw": Uw, "theta": theta, "cf": cf, "status": r.message}
    x = r.x; g = lambda v: x[m["idx"](v, tt)]          # noqa: E731
    p = PARAMS
    xs, xw, Pb = x[:3]
    spend = p["a_s"] * xs + p["a_w"] * xw + p["a_b"] * Pb
    Z = -r.fun + m["const"]
    lam = -r.ineqlin.marginals[0]                      # MWh per $ (dZ/dB)
    tol = 1e-3
    binds = [n for n, v, cap in [("solar", xs, Us), ("wind", xw, Uw),
                                 ("battery", Pb, p["Pb_cap"])] if cap > 0 and v >= cap - tol]
    if B - spend < 1.0:
        binds.insert(0, "budget")
    return {
        "B_$bn": B / 1e9, "Us": Us, "Uw": Uw, "theta": theta, "cf": cf,
        "xs_MW": xs, "xw_MW": xw, "Pb_MW": Pb, "spend_$M": spend / 1e6,
        "RE_delivered_TWh": Z / 1e6, "RE_share_of_demand": Z / D_TOT,
        "RE+hydro+bio_share": (Z + HYD_BIO) / D_TOT,
        "new_solar_TWh": g("gs").sum() / 1e6, "new_wind_TWh": g("gw").sum() / 1e6,
        "offshore_TWh": g("go").sum() / 1e6,
        "curt_solar_TWh": g("cs").sum() / 1e6, "curt_wind_TWh": g("cw").sum() / 1e6,
        "curt_offshore_TWh": g("co").sum() / 1e6, "curt_existing_TWh": g("u").sum() / 1e6,
        "batt_discharge_TWh": g("dis").sum() / 1e6,
        "batt_cycles": g("dis").sum() / (4 * Pb) if Pb > 1e-6 else 0.0,
        "thermal_TWh": g("th").sum() / 1e6,
        "shadow_MWh_per_$M": lam * 1e6,
        "marginal_$_per_MWh": 1 / lam if lam > 1e-12 else np.inf,
        "binding": "+".join(binds) if binds else "none",
        "dual_simplex_iters": r.nit, "solve_s": round(sec, 2), "status": "optimal",
    }


mode = sys.argv[1] if len(sys.argv) > 1 else "grid"
budgets = [0.1e9, 0.25e9, 0.5e9, 1e9, 2e9, 3e9]
if mode == "grid":
    cf_list = sys.argv[2:] or ["obs", "atb"]
    runs = [(B, Us, Uw, 1399.0, cf) for cf in cf_list for Us in (1051.0, 6708.0)
            for Uw in (0.0, 100.0, 1735.0) for B in budgets]
elif mode == "theta":
    runs = [(B, 6708.0, 1735.0, th, cf) for cf in ("obs", "atb")
            for th in (0.0, 1399.0, 2716.0) for B in (0.25e9, 0.5e9, 1e9)]
elif mode == "sweep":
    Bs = np.round(np.arange(0.05, 1.251, 0.05), 2) * 1e9
    runs = [(B, 6708.0, 1735.0, 1399.0, cf) for cf in ("obs", "atb") for B in Bs]

out = f"results_{mode}.csv"
rows = []
for k, run in enumerate(runs, 1):
    res = solve(*run)
    rows.append(res)
    print(f"[{k:2d}/{len(runs)}] B={run[0]/1e9:5.2f}bn Us={run[1]:5.0f} Uw={run[2]:5.0f} "
          f"th={run[3]:5.0f} {run[4]} -> Z={res.get('RE_delivered_TWh', np.nan):6.2f} TWh "
          f"xs={res.get('xs_MW', 0):6.0f} xw={res.get('xw_MW', 0):5.0f} "
          f"Pb={res.get('Pb_MW', 0):5.0f} lam={res.get('shadow_MWh_per_$M', 0):8.1f} "
          f"[{res.get('binding', res['status'])}] {res.get('solve_s', 0)}s", flush=True)
pd.DataFrame(rows).to_csv(out, mode="a", header=not pd.io.common.file_exists(out), index=False)
print("saved", out)
