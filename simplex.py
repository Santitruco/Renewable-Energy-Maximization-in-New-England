"""
simplex.py  --  A from-scratch two-phase tableau simplex solver.

Solves     min  c @ x
           s.t. A_ub @ x <= b_ub
                A_eq @ x == b_eq
                x >= 0

Steps (textbook):
  1. Standard form: flip rows so every b_i >= 0; add a slack (+1) to each <= row,
     a surplus (-1) to each >= row, and an artificial variable to every row that
     has no obvious starting basic variable (>= rows and = rows).
  2. Phase I: minimise the sum of artificials. If the optimum is > 0 the LP is
     infeasible; otherwise we hold a basic feasible solution.
  3. Drive any artificials left in the basis (at value 0) out, drop their columns.
  4. Phase II: minimise the real objective from that basis.
  Each pivot: entering column = most negative reduced cost (Dantzig's rule;
  switches to Bland's rule after a run of degenerate pivots, which prevents
  cycling). Leaving row = minimum ratio test.
"""
import numpy as np


class SimplexResult:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _pivot(T, r, c):
    T[r, :] /= T[r, c]
    col = T[:, c].copy()
    col[r] = 0.0
    nz = np.nonzero(np.abs(col) > 0)[0]
    T[nz, :] -= np.outer(col[nz], T[r, :])


def _run_phase(T, basis, allowed, tol, max_iter, log, names, phase, verbose, it0):
    """Pivot until no improving column. Last row of T holds reduced costs and -objective."""
    it, degen_run = it0, 0
    while True:
        rc = T[-1, :-1].copy()
        rc[~allowed] = 0.0
        use_bland = degen_run > 50
        if use_bland:
            cand = np.nonzero(rc < -tol)[0]
            if cand.size == 0:
                return "optimal", it
            e = cand[0]
        else:
            e = int(np.argmin(rc))
            if rc[e] >= -tol:
                return "optimal", it
        colv = T[:-1, e]
        rhs = T[:-1, -1]
        pos = colv > tol
        if not pos.any():
            return "unbounded", it
        ratios = np.full(colv.shape, np.inf)
        ratios[pos] = rhs[pos] / colv[pos]
        rmin = ratios.min()
        ties = np.nonzero(ratios <= rmin + 1e-12)[0]
        l = ties[np.argmin([basis[i] for i in ties])]       # Bland tie-break
        degen_run = degen_run + 1 if rmin <= tol else 0
        it += 1
        if verbose:
            log.append(f"Phase {phase} iter {it:4d}: enter {names[e]:>12s}  "
                       f"leave {names[basis[l]]:>12s}  step {rmin:12.4f}  "
                       f"obj {-T[-1, -1]:16.4f}")
        _pivot(T, l, e)
        basis[l] = e
        if verbose == "tableau":
            log.append(format_tableau(T, basis, names))
        if it >= max_iter:
            return "iteration_limit", it


def format_tableau(T, basis, names, width=10):
    cols = [n for n in names] + ["RHS"]
    out = ["      basis | " + " ".join(f"{c:>{width}s}" for c in cols)]
    for i, b in enumerate(basis):
        out.append(f"{names[b]:>11s} | " + " ".join(f"{v:{width}.4g}" for v in T[i]))
    out.append(f"{'reduced c':>11s} | " + " ".join(f"{v:{width}.4g}" for v in T[-1]))
    return "\n".join(out)


def simplex(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, var_names=None,
            verbose=False, tol=1e-9, max_iter=200000):
    c = np.asarray(c, float)
    n = c.size
    A_ub = np.zeros((0, n)) if A_ub is None else np.asarray(A_ub, float)
    b_ub = np.zeros(0) if b_ub is None else np.asarray(b_ub, float)
    A_eq = np.zeros((0, n)) if A_eq is None else np.asarray(A_eq, float)
    b_eq = np.zeros(0) if b_eq is None else np.asarray(b_eq, float)
    m_ub, m_eq = A_ub.shape[0], A_eq.shape[0]
    m = m_ub + m_eq
    var_names = list(var_names) if var_names else [f"x{j}" for j in range(n)]

    # ---- Step 1: standard form -------------------------------------------
    A = np.vstack([A_ub, A_eq])
    b = np.concatenate([b_ub, b_eq])
    kind = np.array(["L"] * m_ub + ["E"] * m_eq)           # L: <=, G: >=, E: =
    sign = np.ones(m)
    neg = b < 0
    A[neg] *= -1; b[neg] *= -1; sign[neg] = -1
    kind[neg & (kind == "L")] = "G"

    slack_cols, art_rows, names = [], [], list(var_names)
    extra = []
    for i in range(m):
        if kind[i] in ("L", "G"):
            col = np.zeros(m); col[i] = 1.0 if kind[i] == "L" else -1.0
            extra.append(col); names.append(("s" if kind[i] == "L" else "e") + str(i))
            slack_cols.append((i, n + len(extra) - 1))
    n_struct = n + len(extra)
    basis = [-1] * m
    for i, j in slack_cols:
        if kind[i] == "L":
            basis[i] = j
    for i in range(m):
        if basis[i] == -1:
            col = np.zeros(m); col[i] = 1.0
            extra.append(col); names.append(f"a{i}")
            basis[i] = n + len(extra) - 1
            art_rows.append(i)
    N = n + len(extra)
    is_art = np.zeros(N, bool); is_art[n_struct:] = True

    T = np.zeros((m + 1, N + 1))
    T[:m, :n] = A
    if extra:
        T[:m, n:N] = np.column_stack(extra)
    T[:m, -1] = b
    log = []

    # ---- Step 2: Phase I --------------------------------------------------
    it = 0
    if art_rows:
        T[-1, :] = 0.0
        T[-1, :N][is_art] = 1.0
        for i in art_rows:                                # price out artificials
            T[-1, :] -= T[i, :]
        if verbose == "tableau":
            log.append("Initial Phase I tableau:\n" + format_tableau(T, basis, names))
        status, it = _run_phase(T, basis, np.ones(N, bool), tol, max_iter, log,
                                names, "I", verbose, it)
        if -T[-1, -1] > 1e-6 * max(1.0, np.abs(b).max()):
            return SimplexResult(status="infeasible", x=None, fun=None, nit=it, log=log)

        # ---- Step 3: drive remaining artificials out ----------------------
        keep = np.ones(m, bool)
        for i in range(m):
            if is_art[basis[i]]:
                cand = np.nonzero((np.abs(T[i, :N]) > 1e-9) & ~is_art)[0]
                if cand.size:
                    _pivot(T, i, cand[0]); basis[i] = cand[0]
                else:
                    keep[i] = False                       # redundant row
        rows = np.nonzero(keep)[0]
        T = np.vstack([T[rows], T[-1:]])
        basis = [basis[i] for i in rows]
    else:
        rows = np.arange(m)

    # drop artificial columns
    colkeep = np.concatenate([~is_art, [True]])
    T = T[:, colkeep]
    names = [nm for nm, a in zip(names, is_art) if not a]
    N2 = n_struct

    # ---- Step 4: Phase II -------------------------------------------------
    cost = np.zeros(N2); cost[:n] = c
    T[-1, :] = 0.0
    T[-1, :N2] = cost
    for i, bj in enumerate(basis):
        if cost[bj] != 0:
            T[-1, :] -= cost[bj] * T[i, :]
    if verbose == "tableau":
        log.append("Initial Phase II tableau:\n" + format_tableau(T, basis, names))
    status, it = _run_phase(T, basis, np.ones(N2, bool), tol, max_iter, log,
                            names, "II", verbose, it)

    xfull = np.zeros(N2)
    for i, bj in enumerate(basis):
        xfull[bj] = T[i, -1]
    x = xfull[:n]

    # duals y (for the original rows): solve B^T y = c_B on standard-form columns
    Astd = np.zeros((m, N2)); Astd[:, :n] = A
    if extra[: N2 - n]:
        Astd[:, n:N2] = np.column_stack(extra[: N2 - n])
    Bm = Astd[rows][:, basis]
    y_rows = np.linalg.solve(Bm.T, cost[basis])
    y = np.zeros(m); y[rows] = y_rows
    y *= sign                                            # undo row flips
    return SimplexResult(status=status, x=x, fun=float(c @ x), nit=it,
                         duals_ub=y[:m_ub], duals_eq=y[m_ub:], basis=basis,
                         names=names, log=log)
