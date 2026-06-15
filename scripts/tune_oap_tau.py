#!/usr/bin/env python3
import re
from pathlib import Path

ROW_RE = re.compile(r"^\s*(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$")
TAUS = [0.002, 0.005, 0.01, 0.02]


def parse_table(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        m = ROW_RE.match(line)
        if m:
            L = int(m.group(1))
            rows[L] = {
                "recall": float(m.group(2)),
                "cmps": float(m.group(3)),
                "lat": float(m.group(4)),
            }
    if not rows:
        raise RuntimeError(f"No rows parsed from {path}")
    return rows


def summarize(baseline, cand):
    Ls = sorted(set(baseline) & set(cand))
    drops = [baseline[L]["recall"] - cand[L]["recall"] for L in Ls]
    cmps_delta = [baseline[L]["cmps"] - cand[L]["cmps"] for L in Ls]
    return {
        "max_recall_drop": max(drops),
        "avg_recall_drop": sum(drops) / len(drops),
        "avg_cmps": sum(cand[L]["cmps"] for L in Ls) / len(Ls),
        "avg_cmps_reduction_pct": 100.0 * sum(cmps_delta) / sum(baseline[L]["cmps"] for L in Ls),
        "avg_lat": sum(cand[L]["lat"] for L in Ls) / len(Ls),
        "Ls": Ls,
    }


def main():
    baseline = parse_table("baseline.txt")

    print("Per-L comparison (baseline vs each tau)")
    header = "L  base_recall  base_cmps   " + "  ".join([f"tau={t:g} recallΔ cmps_red%" for t in TAUS])
    print(header)

    tau_rows = {t: parse_table(f"oap_tau_{t}.txt") for t in TAUS}
    Ls = sorted(baseline)
    for L in Ls:
        row = f"{L:>3}  {baseline[L]['recall']:.4f}      {baseline[L]['cmps']:.1f}"
        for t in TAUS:
            r = tau_rows[t][L]
            recall_diff = r["recall"] - baseline[L]["recall"]
            cmps_red = 100.0 * (baseline[L]["cmps"] - r["cmps"]) / baseline[L]["cmps"]
            row += f"   {recall_diff:+.4f}   {cmps_red:>6.2f}"
        print(row)

    print("\nTau summary")
    print("tau   max_recall_drop   avg_recall_drop   avg_cmps   avg_cmps_reduction%   avg_latency_us")
    summaries = {}
    for t in TAUS:
        s = summarize(baseline, tau_rows[t])
        summaries[t] = s
        print(f"{t:<5} {s['max_recall_drop']:<16.4f} {s['avg_recall_drop']:<17.4f} {s['avg_cmps']:<9.1f} {s['avg_cmps_reduction_pct']:<20.2f} {s['avg_lat']:.2f}")

    feasible = [
        (t, s) for t, s in summaries.items() if s["max_recall_drop"] <= 0.002 + 1e-12
    ]
    if feasible:
        best_tau, best = min(feasible, key=lambda ts: ts[1]["avg_cmps"])
        print(f"\nBEST_TAU={best_tau} (max_recall_drop={best['max_recall_drop']:.4f}, avg_cmps={best['avg_cmps']:.1f})")
    else:
        print("\nBEST_TAU=None (no tau satisfied max recall drop <= 0.002)")


if __name__ == "__main__":
    main()
