#!/usr/bin/env python3
import re
from pathlib import Path

LAMBDAS = [0.5, 0.7, 0.9]
ROW_RE = re.compile(r"^\s*(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$")

def parse(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        m = ROW_RE.match(line)
        if m:
            L = int(m.group(1))
            out[L] = {"recall": float(m.group(2)), "cmps": float(m.group(3)), "lat": float(m.group(4))}
    if not out:
        raise RuntimeError(f"No rows in {path}")
    return out

base = parse("baseline.txt")
cands = {l: parse(f"oap_improved_lambda_{l}.txt") for l in LAMBDAS}
Ls = sorted(base)

print("L,baseline_recall,baseline_cmps,baseline_lat_us,lambda,recall,oap_cmps,oap_lat_us,recall_diff,cmps_reduction_pct")
for L in Ls:
    for lam in LAMBDAS:
        r = cands[lam][L]
        rd = r["recall"] - base[L]["recall"]
        cr = 100.0 * (base[L]["cmps"] - r["cmps"]) / base[L]["cmps"]
        print(f"{L},{base[L]['recall']:.4f},{base[L]['cmps']:.1f},{base[L]['lat']:.1f},{lam},{r['recall']:.4f},{r['cmps']:.1f},{r['lat']:.1f},{rd:+.4f},{cr:.2f}")

print("\nSummary by lambda")
print("lambda,max_recall_drop,avg_cmps_reduction_pct,avg_latency_delta_us")
summary=[]
for lam in LAMBDAS:
    rows=cands[lam]
    max_drop=max(base[L]["recall"]-rows[L]["recall"] for L in Ls)
    avg_red=sum(100.0*(base[L]["cmps"]-rows[L]["cmps"])/base[L]["cmps"] for L in Ls)/len(Ls)
    avg_lat_delta=sum(rows[L]["lat"]-base[L]["lat"] for L in Ls)/len(Ls)
    summary.append((lam,max_drop,avg_red,avg_lat_delta))
    print(f"{lam},{max_drop:.4f},{avg_red:.2f},{avg_lat_delta:.2f}")

feasible=[s for s in summary if s[1] <= 1e-12]
if feasible:
    best=max(feasible,key=lambda x:(x[2], -x[3]))
    print(f"\nBEST_LAMBDA={best[0]} (identical recall, avg cmps reduction={best[2]:.2f}%, avg latency delta={best[3]:.2f}us)")
else:
    best=min(summary,key=lambda x:x[1])
    print(f"\nBEST_LAMBDA={best[0]} (smallest recall drop={best[1]:.4f}, avg cmps reduction={best[2]:.2f}%)")
