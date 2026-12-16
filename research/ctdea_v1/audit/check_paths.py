"""Independent fund check via a probability distribution on all peer paths.

Usage from repository root:
python -B research/ctdea_v1/audit/check_paths.py --pdf-dir /path/to/verified_pdfs
The six official annual statements must already be cached. No network access.
"""
from argparse import ArgumentParser
from decimal import Decimal
from itertools import product
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from scipy.optimize import linprog

from check import CODES, digest, panel, read_csv

DEA = Path(__file__).resolve().parent.parent / "dea"


def validate(expected, actual, label):
    if expected is None and actual is None:
        return
    if (expected is None or actual is None or not np.isfinite(actual)
            or not np.isfinite(expected) or abs(expected - actual) > 1e-7):
        raise AssertionError(f"{label}: {expected} vs {actual}")


def verify_sources(folder):
    y = {}
    for meta in read_csv(DEA / "reports.csv"):
        code = meta["code"]
        pdf = folder / f"{code}.pdf"
        if digest(pdf.read_bytes()) != meta["sha256"]:
            raise ValueError(f"Unexpected PDF bytes: {code}")
        p = meta["page"]
        page = subprocess.check_output(["pdftotext", "-raw", "-f", p, "-l", p,
                                        str(pdf), "-"]).decode("utf-8")
        s = re.sub(r"\s", "", page)
        section = s.split("3.1.1", 1)[1].split("3.1.2", 1)[0]
        if "2025年2024年2023年" not in section:
            raise ValueError(f"Review headers: {code}")
        # Reading order may put label fragments after values: take the final
        # three percentage tokens before section 3.1.2, not the NAV levels.
        rates = re.findall(r"(-?\d+\.\d+)%", section)
        if len(rates) < 3 or "本期基金份额净值" not in section:
            raise ValueError(f"Review section 3.1.1: {code}")
        y[code] = [int(Decimal(v)*100) for v in rates[:-4:-1]]
    codes = sorted(y)
    if codes != ["510300", "510310", "510330", "510500", "510510", "512500"]:
        raise ValueError("ETF selection changed")
    return codes, np.column_stack([y[k] for k in codes])


def anchor_checks(base, expected):
    px, dates, _ = panel(base)
    p = px[:, [CODES.index(k) for k in ("000300", "000905")]]
    daily = np.diff(p, axis=0) / p[:-1]
    years = np.array([int(x[:4]) for x in dates[1:]])
    exposure, f = [], []
    for row in expected:
        t = row["year"]
        z = daily[years < t][-252:]
        assert len(z) == 252
        # Closed form beta from raw two-index covariance, no least squares.
        sigma = np.cov(z.T)
        beta = 2*sigma.sum(0)/sigma.sum()
        m = np.mean(daily[years == t], axis=1)
        annual = 10000*np.expm1(np.log1p(m).sum())
        validate(row["beta300"], beta[0], "beta300")
        validate(row["beta500"], beta[1], "beta500")
        validate(row["factor_bp"], annual, "annual")
        assert abs(beta[0]-beta[1]) > 1e-8
        exposure.append(np.repeat(beta, 3))
        f.append(annual)
    return np.array(exposure), np.array(f)[:, None]


def via_full_paths(g, other=None, cap=.5, band=0., demand=None):
    """One probability per full path; explicitly sum expected jump counts."""
    t, n = g.shape
    paths = np.asarray(list(product(range(n), repeat=t))).T
    switches = np.sum(paths[:-1] != paths[1:], axis=0)
    at = np.arange(t)[:, None]
    gains = g[at, paths]
    m = len(switches)
    A = -gains
    rhs = np.full(t, 0. if demand is None else -demand)
    if other is not None:
        rho = other[at, paths]
        A = np.vstack([A, rho, -rho])
        rhs = np.r_[rhs, np.full(2*t, band)]
    if demand is None:
        A = np.column_stack((np.vstack([A, switches]),
                             np.r_[np.ones(t), np.zeros(len(rhs)+1-t)]))
        rhs = np.r_[rhs, cap]
        cost = np.r_[np.zeros(m), -1.]
        mass = np.r_[np.ones(m), 0.]
        bounds = [(0., 1.)]*m + [(None, None)]
    else:
        cost = switches
        mass = np.ones(m)
        bounds = (0., 1.)
    ans = linprog(cost, A, rhs, mass[None, :], [1.], bounds=bounds, method="highs-ds")
    if ans.status == 2:
        return None
    if not ans.success:
        raise RuntimeError(ans.message)
    return -ans.fun if demand is None else ans.fun


def main():
    parser = ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--pdf-dir", type=Path, required=True)
    opts = parser.parse_args()
    codes, y = verify_sources(opts.pdf_dir)
    study = json.loads((DEA/"study.json").read_text())
    beta, annual = anchor_checks(opts.repo, study["anchors"])
    z = y-beta*annual
    tally = 0
    for entry in study["margins_bp_and_minimum_switching"]:
        i = codes.index(entry["code"])
        mask = np.arange(6) != i
        other = np.repeat((np.arange(6)[mask]//3 != i//3)[None, :], 3, axis=0).astype(float)
        g = y[:, mask]-y[:, [i]]
        residual = z[:, mask]-z[:, [i]]
        same = other[0] == 0
        comparisons = dict(
            fixed=via_full_paths(g, other, 0),
            primary=via_full_paths(g, other),
            free=via_full_paths(g, other, 2),
            band_10pct=via_full_paths(g, other, band=.1),
            raw_unmatched=via_full_paths(g),
            residual_unmatched=via_full_paths(residual),
            residual_exact=via_full_paths(residual, other),
            group_only=via_full_paths(g[:, same]),
            Bmin_0bp=via_full_paths(g, other, demand=0.),
            Bmin_2bp=via_full_paths(g, other, demand=2.),
        )
        for key, value in comparisons.items():
            validate(entry[key], value, (codes[i], key))
            tally += 1
    if tally != 60:
        raise ValueError("Unexpected number of LP checks")
    print("Verified 6 annual filings, 3 lagged anchors, and 60 path LP values/statuses.")


if __name__ == "__main__":
    main()

