"""
verify_model.py -- deterministic checks for the New England renewable-mix LP.

Runs the checks reported in the Verification and Methodology section:
  1. Structure: index/shape (nonzeros per row match the formulation), vacuous rows, scale
  2. Feasibility: residuals of the full-year solution, plus two hand checks (C1, C3)
  3. Order of magnitude: delivered renewables vs. demand and vs. the absorbable maximum
  4. Duality: strong duality and complementary slackness (balance price = thermal-floor price)
  5. Infeasibility diagnosis: the largest feasible thermal floor
  6. Economic sanity: Z rises and is concave in B, the budget shadow price never rises,
     and $2B and $3B give identical results (skip with --quick)

Usage (from the folder that holds lp_model.py):
  python verify_model.py                       # data at ../data/lp_inputs_hourly.csv
  python verify_model.py path/to/lp_inputs_hourly.csv --quick
"""
import sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from lp_model import load_data, build, PARAMS

args = [a for a in sys.argv[1:] if not a.startswith("--")]
QUICK = "--quick" in sys.argv
DATA = Path(args[0]) if args else Path(__file__).resolve().parent.parent / "data" / "lp_inputs_hourly.csv"
df = load_data(DATA)
T, tt, p = len(df), np.arange(len(df)), PARAMS
FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def solve(B, Us=6708.0, Uw=1735.0, theta=1399.0, cf="atb"):
    m = build(df, B=B, Us=Us, Uw=Uw, theta=theta, cf_basis=cf)
    t0 = time.time()
    r = linprog(m["c"], A_ub=m["A_ub"], b_ub=m["b_ub"], A_eq=m["A_eq"], b_eq=m["b_eq"],
                bounds=m["bounds"], method="highs-ds")
    return m, r, time.time() - t0


print(f"Data: {DATA}  ({T} hours, demand {df.D.sum() / 1e6:.2f} TWh)\n")

# ---- 1. Structure ------------------------------------------------------------
m, r, sec = solve(1e9)
Aeq, Aub = m["A_eq"], m["A_ub"]
rows = Aeq.shape[0] + Aub.shape[0]
check("Scale: 3 + 11 x 8,760 variables", m["nV"] == 3 + 11 * T, f"{m['nV']:,} vars, {rows:,} rows, {Aeq.nnz + Aub.nnz:,} nonzeros")
eq_nnz, ub_nnz = np.diff(Aeq.indptr), np.diff(Aub.indptr)
expected = [("C2 solar", eq_nnz[0:T], 3), ("C2 wind", eq_nnz[T:2 * T], 3), ("C2 offshore", eq_nnz[2 * T:3 * T], 2),
            ("C3 balance", eq_nnz[3 * T:4 * T], 7), ("C6 state of charge", eq_nnz[4 * T:5 * T], 4),
            ("C1 budget", ub_nnz[0:1], 3), ("C6 soc <= 4Pb", ub_nnz[1:1 + T], 2), ("C6 ch <= Pb", ub_nnz[1 + T:1 + 2 * T], 2),
            ("C6 dis <= Pb", ub_nnz[1 + 2 * T:1 + 3 * T], 2), ("(9) charge only from renewables", ub_nnz[1 + 3 * T:], 5)]
for name, nnz, k in expected:
    check(f"Index/shape: {name} has {k} terms in every row", bool(np.all(nnz == k)))
check("No vacuous (empty) constraint rows", int((eq_nnz == 0).sum() + (ub_nnz == 0).sum()) == 0)

# ---- 2. Feasibility of the full-year solution ($1B, ATB) ---------------------
x, lb, ub = r.x, m["bounds"][:, 0], m["bounds"][:, 1]
check("Full-year solve is optimal", r.status == 0, f"{r.nit:,} dual simplex iterations, {sec:.1f} s")
res = max(np.abs(Aeq @ x - m["b_eq"]).max(), max(0, (Aub @ x - m["b_ub"]).max()),
          max(0, (lb - x).max()), max(0, np.max(np.where(np.isfinite(ub), x - ub, -np.inf))))
check("All constraints satisfied", res < 1e-6, f"max violation {res:.1e}")
xs, xw, Pb = x[:3]
spend = p["a_s"] * xs + p["a_w"] * xw + p["a_b"] * Pb
check("Hand check C1: spend <= budget", spend <= 1e9 + 1, f"${spend:,.0f} for xs={xs:,.1f}, xw={xw:,.1f}, Pb={Pb:,.1f} MW")
g = lambda v: x[m["idx"](v, tt)]  # noqa: E731
t0 = int(np.argmax(g("cs")))
supply = (g("gs")[t0] + g("gw")[t0] + g("go")[t0] + df.S[t0] + df.W[t0] - g("u")[t0]
          + df.Fixed[t0] + g("dis")[t0] - g("ch")[t0] + g("th")[t0])
check("Hand check C3: supply = demand in the hour with most solar curtailment", abs(supply - df.D[t0]) < 1e-3,
      f"{df.utc[t0]} UTC: {supply:,.1f} vs {df.D[t0]:,.1f} MWh, thermal {g('th')[t0]:,.1f} MW")

# ---- 3. Order of magnitude ---------------------------------------------------
Z = -r.fun + m["const"]
bound = np.maximum(df.D - df.Fixed - 1399, 0).sum()
check("Z below what the grid can absorb", Z < bound, f"Z = {Z / 1e6:.2f} TWh ({Z / df.D.sum():.1%} of demand) < {bound / 1e6:.1f} TWh")

# ---- 4. Duality --------------------------------------------------------------
W = (m["b_eq"] @ r.eqlin.marginals + m["b_ub"] @ r.ineqlin.marginals + lb @ r.lower.marginals
     + np.where(np.isfinite(ub), ub, 0) @ r.upper.marginals)
check("Strong duality: primal = dual", abs(r.fun - W) < 1e-3, f"{Z / 1e6:.4f} TWh both, gap {abs(r.fun - W):.1e} MWh")
pi = -r.eqlin.marginals[3 * T:4 * T]
mu = r.lower.marginals[m["idx"]("th", tt)]
check("Complementary slackness: balance price = thermal-floor price every hour", np.abs(pi - mu).max() < 1e-6,
      f"{int((pi > 1e-6).sum())} hours with a positive price, all at the thermal floor")

# ---- 5. Infeasibility diagnosis ----------------------------------------------
HR = (df.D - df.Fixed).to_numpy()
th_max = float(np.floor(HR.min()))
ok_at, bad_at = solve(1e9, theta=th_max)[1].status, solve(1e9, theta=th_max + 1)[1].status
check("Largest feasible thermal floor = min(D - F)", ok_at == 0 and bad_at == 2,
      f"feasible at {th_max:,.0f} MW, infeasible at {th_max + 1:,.0f} MW; {(HR < 2716).sum()} hours have D - F < 2,716")

# ---- 6. Economic sanity ------------------------------------------------------
if not QUICK:
    Bs = np.round(np.arange(0.05, 1.251, 0.05), 2) * 1e9
    for cf in ["atb", "obs"]:
        out = [solve(B, cf=cf)[1] for B in Bs]
        Zs = np.array([-o.fun for o in out])
        lam = np.array([-o.ineqlin.marginals[0] for o in out])
        check(f"{cf}: Z never falls as B rises", bool(np.all(np.diff(Zs) >= -1e-6)))
        check(f"{cf}: Z is concave in B", bool(np.all(np.diff(np.diff(Zs)) <= 1e-3)))
        check(f"{cf}: budget shadow price never rises", bool(np.all(np.diff(lam) <= 1e-12)))
    for Us, Uw in [(1051.0, 0.0), (6708.0, 100.0), (6708.0, 1735.0)]:
        for cf in ["atb", "obs"]:
            z2, z3 = -solve(2e9, Us, Uw, cf=cf)[1].fun, -solve(3e9, Us, Uw, cf=cf)[1].fun
            check(f"$2B = $3B (Us={Us:,.0f}, Uw={Uw:,.0f}, {cf})", abs(z2 - z3) < 1e-3)

print(f"\n{'All checks passed.' if not FAILS else f'{len(FAILS)} check(s) failed: ' + '; '.join(FAILS)}")
sys.exit(1 if FAILS else 0)
