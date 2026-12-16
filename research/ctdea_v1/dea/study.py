"""Recompute study without bundling raw fund reports or reproducing their tables.

Usage: python -B study.py --pdf-dir /path/to/external/cache --fetch
Run without --fetch for a strictly offline check of already downloaded PDFs.
"""
import argparse
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from peer_path import frontier, two_peer_cost, two_peer_margin

HERE = Path(__file__).resolve().parent
RAW = {
    "300": ("eastmoney_index_000300_2015-01-01_2026-11-17_20261117T235504.csv",
            "515374c6ceae12b3af1077fdae2c5cbb792a5e32ee5c4a8f9a9838445d32f5c6"),
    "500": ("sina_index_000905_2015-01-01_2026-11-17_20261122T192056.csv",
            "224af13dd5b213381500f455daa84b103330eb853daac36ad5c4202dedcb08a4"),
}
YEARS = (2023, 2024, 2025)


def check(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Source changed or incomplete: {path.name}; do not silently update.")


def get_nav(fund, cache, fetch):
    """Fail closed on a changed hash, fund ID, key label, precision, order or page."""
    code = fund['code']
    dest = cache / f"{code}.pdf"
    if fetch and not dest.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as tmp:
            provisional = Path(tmp) / dest.name
            subprocess.run(["curl", "-fsSL", "--proto", "=https", "--max-time", "900",
                            fund["url"], "-o", str(provisional)], check=True)
            check(provisional, fund["sha256"])
            provisional.replace(dest)
    check(dest, fund["sha256"])
    text = subprocess.check_output(
        ["pdftotext", "-f", "1", "-l", "15", "-layout", str(dest), "-"]
    ).decode("utf8")
    pages = ["".join(p.split()) for p in text.split("\f")]
    raw = "".join(pages)
    if ("基金主代码" + code) not in raw or "2025年年度报告" not in raw:
        raise ValueError("Fund identity check failed: " + code)
    s = pages[int(fund["page"])-1]
    matches = re.findall(r"3\.1\.1(.*?)3\.1\.2", s)
    if len(matches) != 1 or "2025年2024年2023年" not in matches[0]:
        raise ValueError("Check annual report section layout: " + code)
    segment = matches[0].split("本期基金份额净值")
    if len(segment) != 2 or "增长率" not in segment[1]:
        raise ValueError("Check growth measure: " + code)
    rates = re.findall(r"(-?\d+\.\d\d)%", segment[1])
    if len(rates) != 3:
        raise ValueError("Check reporting precision: " + code)
    return [int(Decimal(v) * 100) for v in reversed(rates)]


def anchors(repo):
    px = {}
    for label, (name, digest) in RAW.items():
        path = repo / "data" / "raw_index" / name
        check(path, digest)
        frame = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["date"])
        series = frame.set_index("date")["close"].sort_index()
        if not series.index.is_unique or not (series > 0).all():
            raise ValueError("Corrupted index price")
        px[label] = series
    merged = pd.concat(px, axis=1, join="inner")
    returns = merged.pct_change(fill_method=None).iloc[1:]
    records = []
    for year in YEARS:
        block = returns.loc[returns.index.year < year].tail(252)
        if len(block) != 252:
            raise ValueError("Insufficient lagged observations")
        x = block.mean(axis=1).to_numpy()
        if np.var(x) <= 1e-16:
            raise ValueError("Degenerate anchor")
        fits = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]),
                               block.to_numpy(), rcond=None)[0]
        ex_post = returns.loc[returns.index.year == year]
        if ex_post.empty or ex_post.index[-1].month != 12:
            raise ValueError("Missing evaluation year")
        realized = float(((1 + ex_post.mean(axis=1)).prod() - 1) * 10000)
        records.append(dict(year=year, lag_first=str(block.index[0].date()),
                            lag_last=str(block.index[-1].date()), lag_n=len(x),
                            year_n=len(ex_post), beta300=fits[1,0], beta500=fits[1,1],
                            factor_bp=realized))
    return records


def solve(funds, Y, records):
    labels = np.array([f['mandate'] for f in funds])
    beta = np.array([[r["beta"+label] for label in labels] for r in records])
    # Artificial residualized comparator; not Jensen's alpha.
    Z = Y - beta * np.array([r["factor_bp"] for r in records])[:, None]
    if np.min(np.ptp(beta, axis=1)) <= 1e-8:
        raise ArithmeticError("Indistinguishable annual mandates: do not claim group equivalence")
    checks = []
    scores = []
    def score(g, d=None, **kw):
        sol = frontier(g, d, **kw)
        if sol is None:
            if 'threshold' not in kw:
                raise ArithmeticError("Unexpected infeasible benchmark")
            return float('inf')
        checks.append((sol.gap, sol.violation))
        return sol.value

    for j, fund in enumerate(funds):
        peers = np.arange(len(funds)) != j
        g = Y[:,peers] - Y[:,[j]]
        r = Z[:,peers] - Z[:,[j]]
        d = beta[:,peers] - beta[:,[j]]
        pair = g[:,labels[peers] == labels[j]]
        if pair.shape[1] != 2:
            raise ArithmeticError("Protocol requires two same-mandate peers")
        vals = {}
        for B, suffix in [(0, "fixed"), (.5, "primary"), (2, "free")]:
            vals[suffix] = score(g, d, budget=B)
            if abs(two_peer_margin(pair, B) - vals[suffix]) > 1e-6:
                raise ArithmeticError("Independent interval vs matched LP disagreement")
        vals.update(
            group_only=score(pair, budget=.5), band_10pct=score(g, d, budget=.5, band=.1),
            raw_unmatched=score(g, budget=.5), residual_unmatched=score(r, budget=.5),
            residual_exact=score(r, d, budget=.5)
        )
        for comp in ("group_only", "residual_exact"):
            if abs(vals["primary"]-vals[comp]) > 1e-6:
                raise ArithmeticError("Redundancy falsification failed")
        for h in (0, 2):
            needed = score(g, d, threshold=h)
            if not np.isclose(needed, two_peer_cost(pair, h), atol=1e-8, rtol=0):
                raise ArithmeticError("Independent inverse cost disagreement")
            vals[f"Bmin_{h}bp"] = None if np.isinf(needed) else needed
        vals["robust_positive_if_nearest_bp"] = bool(vals["primary"] > 1 + 1e-8)
        scores.append(dict(code=fund["code"], mandate=fund["mandate"], **vals))
    return dict(margins_bp_and_minimum_switching=scores, anchors=records,
                feasible_lp_count=len(checks),
                maximum_duality_gap=float(np.max(checks, axis=0)[0]),
                maximum_primal_violation=float(np.max(checks, axis=0)[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=HERE.parents[2])
    p.add_argument("--pdf-dir", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    with (HERE / 'reports.csv').open(encoding="utf-8") as f:
        funds = list(csv.DictReader(f))
    if len(funds) != 6 or len({f['code'] for f in funds}) != 6:
        raise ValueError("Missing or duplicate fund")
    Y = np.array([get_nav(f, args.pdf_dir, args.fetch) for f in funds], dtype=float).T
    result = solve(funds, Y, anchors(args.repo))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
