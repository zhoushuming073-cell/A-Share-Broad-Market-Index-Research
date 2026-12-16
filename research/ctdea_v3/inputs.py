"""Fetch/rebuild archived public-view market inputs, never redistribute closes.

Providers can revise their history. Compare canonicalized CSV digests against
SOURCES.json; raw HTTP byte digests are informational. Argument --cache must
be an external folder. Do not commit the cache or full provider response.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date, datetime, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
CODES = ["510300","510310","510330","510500","510510","512500"]
INDEX = ["SP500","DJIA","NASDAQCOM"]
EAST = ("https://push2his.eastmoney.com/api/qt/stock/kline/get?"
        "secid=1.%s&klt=101&fqt=0&beg=20201231&end=20251231&lmt=2000"
        "&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53")
FRED = ("https://fred.stlouisfed.org/graph/fredgraph.csv?"
        "id=SP500,DJIA,NASDAQCOM&cosd=2020-01-02&coed=2025-12-31")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get(cache,name,url,fetch):
    dest = cache/name
    if dest.exists() or not fetch:
        return dest
    error = None
    for delay in (0,1,3):
        time.sleep(delay)
        try:
            request = Request(url,headers={"User-Agent":"CTDEA-data-replication/1.0","Accept":"*/*"})
            with urlopen(request,timeout=45) as f:
                data = f.read()
            if len(data)<100:
                raise ValueError("Truncated data response")
            temp=dest.with_suffix(dest.suffix+".partial")
            temp.write_bytes(data)
            temp.replace(dest)
            return dest
        except Exception as exc:
            error = exc
    raise RuntimeError(f"No valid response for {name}") from error


def valid(series,label,min_n):
    if len(series)<min_n or len(series)!=len(set(series)):
        raise ValueError(f"Missing or duplicate dates for {label}")
    for d,p in series.items():
        if date.fromisoformat(d).weekday()>=5 or not p.is_finite() or p<=0:
            raise ValueError(f"Invalid trading day or close for {label}")


def east(code,cache,fetch):
    url=EAST%code
    path=get(cache,code+".json",url,fetch)
    raw=json.loads(path.read_text())
    obj=raw.get("data") or {}
    if str(obj.get("code"))!=code:
        raise ValueError(f"Wrong ETF code or missing response: {code}")
    series = {}
    for row in obj["klines"]:
        d,opening,close=row.split(",")
        if d in series or not "2020-12-31" <= d <= "2025-12-31":
            raise ValueError(f"Duplicate or out-of-range ETF session: {code} {d}")
        series[d]=Decimal(close)
    valid(series,code,1000)
    return series,dict(code=code,name=obj["name"],rows=len(series),first=min(series),last=max(series),
                       vendor="Eastmoney public price lookup, fqt=0",url=url,source_sha256=sha(path))


def fred(cache,fetch):
    path=get(cache,"fred-bundle.csv",FRED,fetch)
    by={k:{} for k in INDEX}
    seen=set()
    with path.open(newline="",encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            d=r["observation_date"]
            if not "2020-01-02" <= d <= "2025-12-31":
                continue
            if d in seen:
                raise ValueError("Duplicate FRED date")
            seen.add(d)
            for k in INDEX:
                value=r[k].strip()
                if value not in ("","."):
                    by[k][d]=Decimal(value)
    for k in INDEX:
        valid(by[k],k,1300)
    d=set.intersection(*(set(x) for x in by.values()))
    out=cache/"indices_price.csv"
    canonical(by,INDEX,d,out)
    return dict(source_url=FRED,vendor="FRED open viewing; series redistribution not granted",
                source_sha256=sha(path), 
                selected_canonical_sha256=sha(out),common_rows=len(d),first=min(d),last=max(d),
                provider_rows={k:len(by[k]) for k in INDEX}, 
                unmatched_dates={k:sorted(set(by[k])-d) for k in INDEX})


def canonical(by,codes,dest,out):
    with out.open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["date",*codes])
        for d in sorted(dest):
            w.writerow([d,*[format(by[k][d].normalize(),"f") for k in codes]])


def archive(code,repo):
    file,=(repo/"data/raw_index").glob(f"*_index_{code}_*.csv")
    with file.open(encoding="utf-8-sig",newline="") as f:
        series={r["date"]:Decimal(r["close"]) for r in csv.DictReader(f)
                if "2020-12-31" <= r["date"] <= "2025-12-31"}
    valid(series,code,1000)
    return series,dict(archived_code=code,source_path=str(file.relative_to(repo)),source_sha256=sha(file),
                       rows=len(series),first=min(series),last=max(series))


def funds(repo,cache,fetch):
    symbols=["csi300","csi500",*CODES]
    with ThreadPoolExecutor(max_workers=3) as pool:
        inputs=list(pool.map(lambda c:east(c,cache,fetch),CODES))
    inputs=[archive(c,repo) for c in ("000300","000905")]+inputs
    by={k:z[0] for k,z in zip(symbols,inputs)}
    d=set.intersection(*(set(v) for v in by.values()))
    union=set.union(*(set(v) for v in by.values()))
    # Do not let missing ETF rows silently shift the 21 trading day blocks.
    if d!=set(by["csi300"]) or d!=set(by["csi500"]) or len(d)<1000:
        raise ValueError("ETF missing a common archived exchange session (no fill)")
    out=cache/"funds_price.csv"
    canonical(by,symbols,d,out)
    return dict(inputs=[z[1] for z in inputs],selected_canonical_sha256=sha(out),
                common_rows=len(d),first=min(d),last=max(d),
                unmatched_dates={k:sorted(set(by[k])-d) for k in symbols},
                missing_by_source={k:sorted(union-set(by[k])) for k in symbols})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=HERE.parents[1])
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--ignore-pin",action="store_true",
                   help="Explicitly opt in to a changed historical snapshot; not exact replication")
    a=p.parse_args()
    cache=a.cache.resolve()
    repo=a.repo.resolve()
    if cache==repo or repo in cache.parents:
        p.error("Choose a cache not inside the repository")
    cache.mkdir(parents=True,exist_ok=True)
    ledger={}
    failures=[]
    for k,func in (("funds",lambda: funds(repo,cache,a.fetch)),("indices",lambda:fred(cache,a.fetch))):
        try:
            ledger[k]=func()
        except Exception as e:
            failures.append(k)
            print(f"BLOCKED {k}: {e}")
    (cache/"current_sources.json").write_text(json.dumps(ledger,ensure_ascii=False,indent=2)+"\n")
    pin=HERE/"SOURCES.json"
    if pin.exists() and not a.ignore_pin:
        pinned=json.loads(pin.read_text())
        for k,o in ledger.items():
            if o["selected_canonical_sha256"]!=pinned[k]["selected_canonical_sha256"]:
                failures.append(f"{k} revised history")
    for k,o in ledger.items():
        print(k, o["common_rows"],o["first"],o["last"],o["selected_canonical_sha256"])
    if failures:
        raise RuntimeError("Unverified data: "+", ".join(failures))


if __name__ == "__main__":
    main()
