"""Finite-sample directional VRS path diagnostics. Units: any single return unit."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog


@dataclass
class Solution:
    value: float  # signed improvement or least benchmark switching
    path: np.ndarray  # one optimum (ties are not uniquely ranked)
    gap: float  # primal-dual gap from HiGHS marginals
    violation: float  # max absolute primal constraint violation


def movement(w):
    """Half-L1 variation of identity weights, not drift-adjusted trading turnover."""
    return float(np.abs(np.diff(w, axis=0)).sum() / 2)


def frontier(gains, exposure=None, *, budget=None, threshold=None, band=0.0, shock_radius=None):
    """One of two inverse LPs. Infeasibility returns None; numerics errors raise.

    gains[t,j] = peer return minus target. exposure[t,j,k] = pre-evaluation
    peer loading minus target. Remove target before calling. band>0: each
    exposure coordinate allowed this fraction of full cross-sectional range.
    Exactly one of budget (maximize common improvement) or threshold (minimize
    movement at this common improvement) must be specified. Optional
    shock_radius=R replaces matching by a worst-case scalar exposure price:
    G_t w_t - R |D_t' w_t|. This is a post-design mathematical extension
    only; never applied to the frozen ETF comparison.
    """
    G = np.asarray(gains, dtype=float)
    if G.ndim != 2 or not np.isfinite(G).all() or G.shape[0] == 0:
        raise ValueError("finite T x n gains required, T>=1")
    T, n = G.shape
    if (budget is None) == (threshold is None):
        raise ValueError("supply exactly one of budget or threshold")
    maximize = budget is not None
    if not np.isfinite(band) or band < 0 or (
        maximize and (not np.isfinite(budget) or budget < 0)
    ) or (not maximize and not np.isfinite(threshold)):
        raise ValueError("invalid budget, threshold or band")
    if n == 0:
        return None
    if exposure is None:
        D = np.zeros((T, n, 0))
    else:
        D = np.asarray(exposure, dtype=float)
        if D.ndim == 2:
            D = D[:, :, None]
        if D.ndim != 3 or D.shape[:2] != G.shape or not np.isfinite(D).all():
            raise ValueError("finite T x n x k exposure differences required")
    if shock_radius is not None:
        if D.shape[2] != 1 or band != 0 or not np.isfinite(shock_radius) or shock_radius < 0:
            raise ValueError("scalar exposure, zero band and finite nonnegative radius needed")
    # Concatenate rows of w, then u (positive changes), then free improvement.
    N = n * (2 * T - 1) + int(maximize)
    cost = np.zeros(N)
    lo = [(0.0, None)] * N
    if maximize:
        cost[-1], lo[-1] = -1, (None, None)
    else:
        cost[n * T:] = 1
    A, b, C, d = [], [], [], []
    for t in range(T):
        s = slice(t * n, (t + 1) * n)
        row = np.zeros(N)
        row[s] = 1
        C.append(row)
        d.append(1)
        for diff in (D[t].T if shock_radius is None else []):
            span = max(0, diff.max()) - min(0, diff.min())
            if span == 0:
                continue
            row = np.zeros(N)
            row[s] = diff / span
            if band == 0:
                C.append(row)
                d.append(0)
            else:
                A.extend([row, -row])
                b.extend([band, band])
        candidates = (G[t],) if shock_radius is None else (
            G[t] + D[t,:,0] * shock_radius, G[t] - D[t,:,0] * shock_radius
        )
        for g in candidates:
            row = np.zeros(N)
            row[s] = -g
            if maximize:
                row[-1] = 1
            A.append(row)
            b.append(0 if maximize else -threshold)
        if t:
            for j in range(n):
                row = np.zeros(N)
                row[t*n+j], row[(t-1)*n+j], row[(T+t-1)*n+j] = 1, -1, -1
                A.append(row)
                b.append(0)
    if maximize:
        row = np.zeros(N)
        row[T*n:-1] = 1
        A.append(row)
        b.append(budget)
    res = linprog(cost, A_ub=A, b_ub=b, A_eq=C, b_eq=d, bounds=lo, method="highs")
    if res.status == 2:
        return None
    if not res.success:
        raise ArithmeticError(res.message)
    x = res.x
    w = x[:T*n].reshape(T, n)
    dual = res.ineqlin.marginals @ b + res.eqlin.marginals @ d
    diff = float(abs(res.fun - dual))
    violation = float(max(0., max(A @ x - b), max(abs(C @ x - d)),
                          -min(x[:N-int(maximize)])))
    if diff > 1e-6 or violation > 1e-6:
        raise ArithmeticError("LP failed feasibility or duality checks")
    gains = np.sum(w * G, axis=1)
    if shock_radius is not None:
        gains -= shock_radius * np.abs((D[:,:,0] * w).sum(axis=1))
    realized = gains.min()
    if maximize:
        if movement(w) > budget + 1e-6 or abs(realized + res.fun) > 1e-6:
            raise ArithmeticError("incorrect path or margin")
    elif realized < threshold - 1e-6 or abs(movement(w) - res.fun) > 1e-6:
        raise ArithmeticError("incorrect minimum movement")
    return Solution(float(-res.fun if maximize else res.fun), w, diff, violation)


def two_peer_cost(delta, h):
    """Independent scalar interval algorithm for a fixed pair and a required gain.

    Returns +infinity if any period is impossible. No LP solver involved.
    """
    lo, hi, total = 0., 1., 0.
    for left, right in np.asarray(delta, dtype=float):
        if max(left, right) < h:
            return float("inf")
        a, b = 0., 1.
        if right < h:
            a = (h - right) / (left - right)
        if left < h:
            b = (h - right) / (left - right)
        if a > hi:
            total += a - hi
            lo = hi = a
        elif b < lo:
            total += lo - b
            lo = hi = b
        else:
            lo, hi = max(lo, a), min(hi, b)
    return total


def two_peer_margin(delta, budget):
    """Bisect inverse value for two fixed peers, measured in supplied return units."""
    lo, hi = float(np.min(delta)), float(np.max(delta))
    for _ in range(65):
        mid = (lo + hi) / 2
        if two_peer_cost(delta, mid) <= budget + 1e-12:
            lo = mid
        else:
            hi = mid
    return lo
