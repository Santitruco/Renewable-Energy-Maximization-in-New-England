"""
STEP 2 -- The full hourly formulation (C1-C7, all 11 hourly variables) on a
short slice of 2025, solved by our from-scratch two-phase simplex and checked
against SciPy's HiGHS dual simplex. The budget is pro-rated (B * hours/8760)
and the battery state of charge is cyclic over the slice.

This proves the formulation + our simplex are correct before scaling up.
Phase I is needed here: the balance (C3) and SOC (C6) rows are equalities, so
there is no all-slack starting basis.
"""
import sys, time
import numpy as np
from scipy.optimize import linprog
from lp_model import load_data, build, bounds_to_rows, var_names
from simplex import simplex

days = int(sys.argv[1]) if len(sys.argv) > 1 else 2
df = load_data()

# choose the sunniest low-demand stretch (where curtailment/storage matter most)
daily = df.groupby((df["t"] - 1) // 24).agg(sun=("CF_s_atb", "sum"), D=("D", "mean"))
score = (daily["sun"] / daily["D"]).rolling(days).sum().shift(-(days - 1))
d0 = int(score.idxmax())
sl = df.iloc[d0 * 24:(d0 + days) * 24].reset_index(drop=True)
print(f"Slice: {sl['utc'].iloc[0]} UTC  +{len(sl)} h   (day index {d0})")

scen = dict(B=1.0e9, Us=6708.0, Uw=1735.0, theta=1399.0, cf_basis="atb")
m = build(sl, budget_scale=len(sl) / 8760, **scen)
print(f"Scenario: {scen}   variables = {m['nV']}, "
      f"rows = {m['A_eq'].shape[0]} eq + {m['A_ub'].shape[0]} ub (+ bounds)")

# ---- our simplex -------------------------------------------------------
A_ub, b_ub, A_eq, b_eq, shift = bounds_to_rows(m)
t0 = time.time()
res = simplex(m["c"], A_ub, b_ub, A_eq, b_eq, var_names=var_names(m["T"]), verbose=True)
t_own = time.time() - t0
x = res.x + shift
print("\nFirst and last pivots of our simplex:")
print("\n".join(res.log[:8] + ["   ..."] + res.log[-5:]))
Z_own = -(m["c"] @ x) + m["const"]

# ---- HiGHS dual simplex ------------------------------------------------
t0 = time.time()
ref = linprog(m["c"], A_ub=m["A_ub"], b_ub=m["b_ub"], A_eq=m["A_eq"], b_eq=m["b_eq"],
              bounds=m["bounds"], method="highs-ds")
t_hi = time.time() - t0
Z_hi = -ref.fun + m["const"]

idx, T = m["idx"], m["T"]
def summary(xv, label):
    get = lambda v: xv[idx(v, np.arange(T))]
    print(f"{label:>14s}: Z = {sum([0]) + -(m['c'] @ xv) + m['const']:12.2f} MWh | "
          f"xs={xv[0]:8.1f} xw={xv[1]:7.1f} Pb={xv[2]:7.1f} MW | "
          f"curtail s/w/o/exist = {get('cs').sum():.0f}/{get('cw').sum():.0f}/"
          f"{get('co').sum():.0f}/{get('u').sum():.0f} MWh | discharge {get('dis').sum():.0f} MWh")

print(f"\nOur simplex : status {res.status}, {res.nit} pivots, {t_own:.1f} s")
print(f"HiGHS (ds)  : status {ref.status}, {ref.nit} iterations, {t_hi:.2f} s\n")
summary(x, "our simplex"); summary(ref.x, "HiGHS")
print(f"\nObjective gap: {abs(Z_own - Z_hi):.2e} MWh")
print(f"Budget shadow price: ours {-res.duals_ub[0]*1e6:,.2f}  "
      f"HiGHS {-ref.ineqlin.marginals[0]*1e6:,.2f}  MWh per extra $1M (pro-rated budget)")
print("(Capacities can differ between solvers if the LP has alternative optima;"
      " the objective must match.)")
