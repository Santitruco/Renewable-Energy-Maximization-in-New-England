"""
lp_model.py  --  Builds the New England hourly renewable-mix LP
(renewable_mix_LP_specification.pdf) as sparse matrices.

linprog form:  min -Z   s.t.  A_ub x <= b_ub,  A_eq x = b_eq,  bounds.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pathlib import Path

# Repo layout: <repo>/python notebook/lp_model.py and <repo>/data/lp_inputs_hourly.csv
DATA = Path(__file__).resolve().parents[1] / "data" / "lp_inputs_hourly.csv"

PARAMS = dict(
    a_s=102_875.0,          # $/MW-yr, utility PV (ATB 2025, moderate, no ITC)
    a_w=142_967.0,          # $/MW-yr, land-based wind
    a_b=173_000.0,          # $/MW-yr, 4-h Li-ion battery
    eta_rt=0.85,            # battery round-trip efficiency
    O_bar=1515.0,           # committed offshore wind, MW
    Pb_cap=min(1295.0, 4425.0 / 4.0),   # C7: power cap and energy cap/4 -> 1,106.25 MW
)

HOURLY_VARS = ["gs", "gw", "go", "cs", "cw", "co", "u", "ch", "dis", "soc", "th"]


def load_data(path=DATA):
    return pd.read_csv(path)


def build(df, B, Us, Uw, theta, cf_basis="atb", params=PARAMS, budget_scale=1.0):
    """Return a dict with c, A_ub, b_ub, A_eq, b_eq, bounds and index helpers.

    budget_scale lets a short slice (e.g. 24 h) use a pro-rated budget
    B * hours/8760 so the slice is a faithful miniature of the annual model.
    """
    p = params
    T = len(df)
    cfs = df[f"CF_s_{cf_basis}"].to_numpy(float)
    cfw = df[f"CF_w_{cf_basis}"].to_numpy(float)
    cfo = df["CF_o"].to_numpy(float)
    S, W = df["S"].to_numpy(float), df["W"].to_numpy(float)
    D, F = df["D"].to_numpy(float), df["Fixed"].to_numpy(float)
    eta = np.sqrt(p["eta_rt"])

    nG = 3                                    # xs, xw, Pb
    nV = nG + len(HOURLY_VARS) * T
    k = {v: i for i, v in enumerate(HOURLY_VARS)}
    idx = lambda v, t: nG + k[v] * T + t       # noqa: E731
    t_all = np.arange(T)
    XS, XW, PB = 0, 1, 2

    # objective: max sum(gs+gw+go - u - ch + dis) + sum(S+W)   -> min the negative
    c = np.zeros(nV)
    for v, coef in [("gs", 1), ("gw", 1), ("go", 1), ("u", -1), ("ch", -1), ("dis", 1)]:
        c[idx(v, t_all)] = -coef
    const = float((S + W).sum())

    # ---------- equality rows ----------
    r, cidx, val, beq = [], [], [], []
    row = 0
    def add(rows, cols, vals):
        r.append(np.broadcast_to(rows, np.shape(cols)).ravel())
        cidx.append(np.ravel(cols)); val.append(np.broadcast_to(vals, np.shape(cols)).ravel())

    # C2 availability: g + c - CF*x = 0 (solar, wind);  go + co = CF_o * O_bar
    for g, cv, cf, X in [("gs", "cs", cfs, XS), ("gw", "cw", cfw, XW)]:
        rows = row + t_all
        add(rows, idx(g, t_all), 1.0); add(rows, idx(cv, t_all), 1.0)
        add(rows, np.full(T, X), -cf)
        beq.append(np.zeros(T)); row += T
    rows = row + t_all
    add(rows, idx("go", t_all), 1.0); add(rows, idx("co", t_all), 1.0)
    beq.append(cfo * p["O_bar"]); row += T
    r_avail_end = row

    # C3 balance: gs+gw+go - u + dis - ch + th = D - F - S - W
    rows = row + t_all
    for v, coef in [("gs", 1), ("gw", 1), ("go", 1), ("u", -1), ("dis", 1), ("ch", -1), ("th", 1)]:
        add(rows, idx(v, t_all), float(coef))
    beq.append(D - F - S - W); r_bal = (row, row + T); row += T

    # C6 SOC: soc_t - soc_{t-1} - eta*ch_t + dis_t/eta = 0, cyclic (soc_0 = soc_T)
    rows = row + t_all
    add(rows, idx("soc", t_all), 1.0)
    add(rows, idx("soc", (t_all - 1) % T), -1.0)
    add(rows, idx("ch", t_all), -eta); add(rows, idx("dis", t_all), 1.0 / eta)
    beq.append(np.zeros(T)); row += T
    m_eq = row
    A_eq = sp.csr_matrix((np.concatenate(val), (np.concatenate(r), np.concatenate(cidx))),
                         shape=(m_eq, nV))
    b_eq = np.concatenate(beq)

    # ---------- inequality rows ----------
    r, cidx, val, bub = [], [], [], []
    row = 0
    # C1 budget (row 0)
    add(np.array([0, 0, 0]), np.array([XS, XW, PB]),
        np.array([p["a_s"], p["a_w"], p["a_b"]]))
    bub.append(np.array([B * budget_scale])); row += 1
    # C6 battery limits: soc - 4Pb <= 0, ch - Pb <= 0, dis - Pb <= 0
    for v, mult in [("soc", 4.0), ("ch", 1.0), ("dis", 1.0)]:
        rows = row + t_all
        add(rows, idx(v, t_all), 1.0); add(rows, np.full(T, PB), -mult)
        bub.append(np.zeros(T)); row += T
    # C6 (9) charge only from delivered renewables: ch - gs - gw - go + u <= S + W
    rows = row + t_all
    for v, coef in [("ch", 1), ("gs", -1), ("gw", -1), ("go", -1), ("u", 1)]:
        add(rows, idx(v, t_all), float(coef))
    bub.append(S + W); row += T
    A_ub = sp.csr_matrix((np.concatenate(val), (np.concatenate(r), np.concatenate(cidx))),
                         shape=(row, nV))
    b_ub = np.concatenate(bub)

    # ---------- variable bounds: C4, C5, C7 ----------
    lb = np.zeros(nV); ub = np.full(nV, np.inf)
    ub[XS], ub[XW], ub[PB] = Us, Uw, p["Pb_cap"]
    lb[idx("th", t_all)] = theta                       # C4
    ub[idx("u", t_all)] = S + W                        # C5
    bounds = np.column_stack([lb, ub])

    return dict(c=c, const=const, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                bounds=bounds, idx=idx, T=T, nV=nV, D=D, S=S, W=W, cfs=cfs, cfw=cfw,
                cfo=cfo, params=p)


def var_names(T):
    return ["xs", "xw", "Pb"] + [f"{v}[{t}]" for v in HOURLY_VARS for t in range(T)]


def bounds_to_rows(m):
    """For the from-scratch solver (x >= 0 only): turn bounds into extra <= rows."""
    lb, ub = m["bounds"][:, 0], m["bounds"][:, 1]
    nV = m["nV"]
    A_ub = m["A_ub"].toarray(); b_ub = m["b_ub"].copy()
    A_eq = m["A_eq"].toarray(); b_eq = m["b_eq"].copy()
    # shift x = lb + x'  so that x' >= 0
    shift = lb.copy()
    b_ub = b_ub - A_ub @ shift
    b_eq = b_eq - A_eq @ shift
    extra_A, extra_b = [], []
    for j in np.nonzero(np.isfinite(ub))[0]:
        row = np.zeros(nV); row[j] = 1.0
        extra_A.append(row); extra_b.append(ub[j] - lb[j])
    if extra_A:
        A_ub = np.vstack([A_ub, np.array(extra_A)]); b_ub = np.concatenate([b_ub, extra_b])
    return A_ub, b_ub, A_eq, b_eq, shift
