"""Derive separate private pilot inputs; do not commit source or output CSV."""
from argparse import ArgumentParser
from pathlib import Path
import pandas as pd


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("combined",type=Path)
    p.add_argument("destination",type=Path)
    p.add_argument("--unit-normalized", action="store_true")
    args=p.parse_args()
    args.destination.mkdir(parents=True,exist_ok=True)
    frame=pd.read_csv(args.combined,parse_dates=["date"]).set_index("date")
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
        raise ValueError("dates not sorted/unique")
    if frame.isna().any().any() or (frame<=0).any().any():
        raise ValueError("data must be aligned, positive, and complete before assembly")
    if args.unit_normalized:
        # 510310 consolidation: official SSE disclosure 510310_20240923_G18B.pdf,
        # .49977589 new units per old, traded under new units from Sept. 23.
        # Keep all prior inputs in existing units; change only dates on/after event.
        frame.loc[frame.index >= pd.Timestamp("2024-09-23"), "510310"] *= .49977589
        # 510500 split from 2022-08-29 trading. See PRICE_QUALITY.md.
        frame.loc[frame.index >= pd.Timestamp("2022-08-29"), "510500"] *= 1.14539
    daily=frame[["csi300","csi500"]].pct_change(fill_method=None)
    common=(1+daily.mean(axis=1,skipna=False).fillna(0)).cumprod()
    for name,cols in (("CSI300",["510300","510310","510330"]),
                      ("CSI500",["510500","510510","512500"])):
        for proxy in ("mandate","common"):
            f=frame[cols].copy()
            f.insert(0,"anchor",frame[name.lower()] if proxy=="mandate" else common)
            dest=args.destination/f"{name}_{proxy}.csv"
            f.to_csv(dest,float_format="%.14g")


if __name__=="__main__":
    main()
