"""
STEP 1 -- The simplex algorithm, tableau by tableau, on an annual-average
miniature of the model (no hours, so no curtailment or storage timing).

    max  Z = 8760*(CFs_bar*xs + CFw_bar*xw) + 0*Pb       (MWh/yr of new RE)
    s.t. a_s xs + a_w xw + a_b Pb <= B                  (C1 budget)
         xs <= Us,  xw <= Uw,  Pb <= 1,106.25            (C7 caps)
         xs, xw, Pb >= 0
Solved as min -Z.
"""
import numpy as np
from scipy.optimize import linprog
from lp_model import load_data, PARAMS
from simplex import simplex

df = load_data()
p = PARAMS
B, Us, Uw = 0.25e9, 6708.0, 1735.0
CFs, CFw = df["CF_s_atb"].mean(), df["CF_w_atb"].mean()

c = -8760.0 * np.array([CFs, CFw, 0.0])
A_ub = np.array([[p["a_s"], p["a_w"], p["a_b"]],
                 [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
b_ub = np.array([B, Us, Uw, p["Pb_cap"]])

print(f"MWh per $ :  solar {8760*CFs/p['a_s']:.5f}   wind {8760*CFw/p['a_w']:.5f}"
      "   battery 0 (no energy in an annual-average model)\n")

res = simplex(c, A_ub, b_ub, var_names=["xs", "xw", "Pb"], verbose="tableau")
print("\n\n".join(res.log))
print(f"\nStatus: {res.status}, pivots: {res.nit}")
print(f"xs = {res.x[0]:,.1f} MW, xw = {res.x[1]:,.1f} MW, Pb = {res.x[2]:,.1f} MW")
print(f"Z = {-res.fun/1e6:,.4f} TWh/yr of new renewable energy")
print(f"Shadow price of budget = {-res.duals_ub[0]*1e6:,.2f} MWh per extra $1M/yr")

ref = linprog(c, A_ub=A_ub, b_ub=b_ub, method="highs-ds")
print(f"\nCheck vs SciPy HiGHS dual simplex: Z = {-ref.fun/1e6:,.4f} TWh, "
      f"x = {np.round(ref.x, 1)}, budget dual = {-ref.ineqlin.marginals[0]*1e6:,.2f}")
