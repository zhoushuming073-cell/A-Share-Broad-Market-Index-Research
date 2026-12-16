"""Independent checks: run from repository root, no imports from either analysis.

Print JSON to stdout; no network, no downloads, no edits. Includes a solver-free
3-year ETF check using only the bp differences transcribed for the audit.
"""
from datetime import date
from pathlib import Path
import csv
import hashlib
import itertools
import json
import math
import sys

import numpy as np


CODES = "399311 000903 000132 000300 000001 000985 000905 399006 000688".split()
HORIZONS = (1, 5, 21, 63, 126, 252)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def panel(base):
    manifests = [json.loads((base / "data" / f).read_text(encoding="utf-8-sig"))
                 for f in ("ingest_report.json", "ingest_report_nine.json")]
    cols, dates, blobs = {}, None, {}
    for meta in sum(manifests, []):
        p = base / meta["raw"].replace("\\", "/")
        b = p.read_bytes()
        lf = b.replace(b"\r\n", b"\n")
        reconstructed = lf.replace(b"\n", b"\r\n")
        if digest(reconstructed) != meta["sha256"]:
            raise ValueError(f"Neither the expected CRLF manifest nor snapshot is safe: {p}")
        table = read_csv(p)
        d = [x["date"] for x in table]
        if (d != sorted(set(d)) or any(date.fromisoformat(t).weekday() >= 5 for t in d)
                or (len(d), d[0], d[-1]) != (meta["rows"], meta["first"], meta["last"])):
            raise ValueError(f"Date check failed: {p}")
        code = meta["code"]
        blobs[code] = digest(lf)
        selected = [x for x in table if x["date"] >= "2020-07-23"]
        current = [x["date"] for x in selected]
        if dates is not None and dates != current:
            raise ValueError("Missing or conflicting post-launch dates")
        dates = current
        cols[code] = [float(x["close"]) for x in selected]
    prices = np.column_stack([cols[c] for c in CODES])
    if not (prices.shape == (1532, 9) and set(cols) == set(CODES)
            and np.isfinite(prices).all() and prices.min() > 0):
        raise ValueError("Panel check failed")
    for f, name in [
        ("outputs/tables/index_closes_nine.csv", "trade_date"),
        ("experiments/nine_index_path_dependence_v1/results/input_closes.csv", "date"),
    ]:
        archived = read_csv(base / f)
        expected = [[float(x[c]) for c in CODES] for x in archived]
        if [x[name] for x in archived] != dates or not np.array_equal(expected, prices):
            raise ValueError(f"Legacy archive mismatch: {f}")
    return prices, dates, blobs


def metrics(z):
    z = z - z.mean(axis=0)
    s = np.linalg.svd(z, full_matrices=False, compute_uv=False)
    # SSE of best rank-one approximation; SSE of equal-direction projection.
    equal = z - z.mean(axis=1, keepdims=True)
    ss = np.sum(z*z)
    return np.array([s[1:] @ s[1:], np.sum(equal*equal)]) / ss


def rounded(x):
    return np.round(x, 10).tolist()


def independent_estimates(prices):
    out = {}
    # Direct ratios, not cumulative sums of log increments.
    for h in HORIZONS:
        x = np.log(prices[h:] / prices[:-h])
        phases = [x[r::h] for r in range(h)]
        values = np.vstack([metrics(z) for z in phases])
        out[h] = {
            "overlap_psi_Q": rounded(metrics(x)),
            "phase_windows_min_max": [min(map(len, phases)), max(map(len, phases))],
            "phase_min_psi_Q": rounded(values.min(0)),
            "phase_median_psi_Q": rounded(np.median(values, axis=0)),
            "phase_max_psi_Q": rounded(values.max(0)),
        }
    a = np.log(prices[21:] / prices[20:-1])
    b = np.log(prices[21:] / prices[:-21]) / np.sqrt(21)
    return out, a, b


def resample(a, b):
    # Resample raw endpoint rows and center within each draw. Separate seed
    # from the main study. This replicates the estimand, not the random stream.
    n = len(a)
    point = metrics(b)-metrics(a)
    result = {}
    for block in [42, 63, 126]:
        r = np.random.default_rng(834099+block)
        distances = []
        for _ in range(1999):
            offsets = r.integers(n, size=(math.ceil(n/block), 1))
            rows = (offsets+np.arange(block)).reshape(-1)[:n] % n
            d = metrics(b[rows])-metrics(a[rows])
            distances.append(np.max(abs(d-point)))
        width = np.quantile(distances, .95, method="higher")
        result[block] = dict(radius=round(float(width), 10),
                             low=rounded(point-width), high=rounded(point+width))
    return dict(endpoints=n, daily=rounded(metrics(a)), monthly=rounded(metrics(b)),
                delta=rounded(point), paired_bands=result)


def matrix_checks(a, b):
    # Avoid main study's eigenvalue formula for the equal-loading floor:
    # take the largest Rayleigh quotient on an explicit contrast basis.
    q = np.linalg.qr(np.ones((a.shape[1], 1)), mode="complete")[0][:, 1:]
    one, month = (np.cov(x.T, ddof=0) for x in (a, b))
    eig = np.linalg.eigvalsh
    unit = np.trace(one)
    floor = max(0, -eig(one-month)[0]/2, -eig(21*month-one)[0]/22)
    rows = []
    for cap in (.7, .95, .995):
        g = (1-cap**21)/((1-cap)*21)
        h = (month-g*one)/(1+g)
        rank1_floor = max(0, eig(h)[-2])
        equal_floor = max(0, eig(q.T @ h @ q)[-1])
        rows.append(dict(cap=cap, uncombined_floors_model_rank1_equal=rounded(
            np.array([floor, rank1_floor, equal_floor])/unit)))
    return rows


def finite_law_check():
    n, p = 7, 3
    J = np.ones((p, p))
    c = np.eye(n)
    incidence = np.column_stack((-c, c))/np.sqrt(2)
    # For L=n the stationary residual increment loads disjoint noise pairs.
    omega_window_a = np.kron(c, J+np.eye(p))
    omega_window_b = np.kron(c, J)+np.kron(incidence@incidence.T, np.eye(p))
    np.testing.assert_allclose(omega_window_a, omega_window_b, atol=1e-14)
    return [int(np.linalg.matrix_rank(x)) for x in (J+np.eye(p), J)]


def enumerate_vertices(gap, budget):
    """No simplex optimizer. 3 coordinates w_t in [0,1], last is margin."""
    coefficients, bounds = [], []
    for t, (left, right) in enumerate(gap):
        e = np.eye(4)[t]
        coefficients.extend([e, -e, (right-left)*e+np.eye(4)[3]])
        bounds.extend([1, 0, right])
    for s, v in itertools.product((-1, 1), repeat=2):
        coefficients.append([-s, s-v, v, 0])
        bounds.append(budget)
    A, b = np.asarray(coefficients), np.asarray(bounds)
    best = -np.inf
    for comb in itertools.combinations(range(len(b)), 4):
        ix = list(comb)
        if abs(np.linalg.det(A[ix])) < 1e-9:
            continue
        x = np.linalg.solve(A[ix], b[ix])
        if np.max(A@x-b) <= 1e-8:
            best = max(best, x[-1])
    if not np.isfinite(best):
        raise ValueError("No feasible vertex")
    return round(float(best), 8)


def nested_benchmark():
    # Within-mandate differences in 2023/24/25 NAV growth (bp), relative to
    # alphabetically first fund. These are never absolute fund returns.
    groups = [
        (["510300", "510310", "510330"], [[0, 0, 0], [51, 39, 6], [17, 2, 0]]),
        (["510500", "510510", "512500"], [[0, 0, 0], [19, 45, 7], [-17, 12, 16]]),
    ]
    out = {}
    for labels, rows in groups:
        values = np.array(rows)
        for i, code in enumerate(labels):
            gaps = (np.delete(values, i, axis=0)-values[i]).T
            out[code] = [enumerate_vertices(gaps, b) for b in [0., .5, 2.]]
    return out


def main():
    prices, dates, blobs = panel(Path(sys.argv[1] if len(sys.argv)>1 else "."))
    phase, a, b = independent_estimates(prices)
    print(json.dumps(dict(
        index_snapshot_lf_sha256=blobs, legacy_crlf_hash_checks=len(blobs),
        checked_archives=2, shape=list(prices.shape), dates=[dates[0], dates[-1]],
        independent_svd=phase, paired=resample(a, b),
        necessary_operator_error_floors=matrix_checks(a, b),
        equal_window_law_example_long_run_ranks=finite_law_check(),
        exact_match_vertex_check_bp_B0_B05_B2=nested_benchmark(),
    ), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

