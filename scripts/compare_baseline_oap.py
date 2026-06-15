#!/usr/bin/env python3
import re
from pathlib import Path

ROW_RE = re.compile(r"^\s*(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$")


def parse(path: str):
    rows = {}
    for line in Path(path).read_text().splitlines():
        m = ROW_RE.match(line)
        if not m:
            continue
        L = int(m.group(1))
        rows[L] = {
            "recall": float(m.group(2)),
            "cmps": float(m.group(3)),
            "lat_us": float(m.group(4)),
            "p99_us": float(m.group(5)),
        }
    if not rows:
        raise RuntimeError(f"No result rows parsed from {path}")
    return rows


def write_simple_line_svg(path: Path, xs, ys1, ys2, label1, label2, title, y_label):
    width, height = 800, 480
    ml, mr, mt, mb = 70, 20, 50, 60
    plot_w = width - ml - mr
    plot_h = height - mt - mb

    min_x, max_x = min(xs), max(xs)
    min_y = min(min(ys1), min(ys2))
    max_y = max(max(ys1), max(ys2))
    if max_y == min_y:
        max_y = min_y + 1.0

    def x_px(x):
        return ml + (x - min_x) / (max_x - min_x) * plot_w if max_x != min_x else ml + plot_w / 2

    def y_px(y):
        return mt + (max_y - y) / (max_y - min_y) * plot_h

    def polyline(xs_, ys_):
        return " ".join(f"{x_px(x):.1f},{y_px(y):.1f}" for x, y in zip(xs_, ys_))

    xticks = xs
    yticks = [min_y + i * (max_y - min_y) / 5 for i in range(6)]

    svg = []
    svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">')
    svg.append('<rect width="100%" height="100%" fill="white"/>')
    svg.append(f'<text x="{width/2}" y="28" text-anchor="middle" font-size="18" font-family="sans-serif">{title}</text>')
    svg.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+plot_h}" stroke="black"/>')
    svg.append(f'<line x1="{ml}" y1="{mt+plot_h}" x2="{ml+plot_w}" y2="{mt+plot_h}" stroke="black"/>')

    for x in xticks:
        xp = x_px(x)
        svg.append(f'<line x1="{xp:.1f}" y1="{mt+plot_h}" x2="{xp:.1f}" y2="{mt+plot_h+5}" stroke="#666"/>')
        svg.append(f'<text x="{xp:.1f}" y="{mt+plot_h+22}" text-anchor="middle" font-size="12" font-family="sans-serif">{x}</text>')

    for y in yticks:
        yp = y_px(y)
        svg.append(f'<line x1="{ml-5}" y1="{yp:.1f}" x2="{ml}" y2="{yp:.1f}" stroke="#666"/>')
        svg.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" font-size="12" font-family="sans-serif">{y:.3f}</text>')
        svg.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+plot_w}" y2="{yp:.1f}" stroke="#eee"/>')

    svg.append(f'<polyline fill="none" stroke="#1f77b4" stroke-width="2.5" points="{polyline(xs, ys1)}"/>')
    svg.append(f'<polyline fill="none" stroke="#ff7f0e" stroke-width="2.5" points="{polyline(xs, ys2)}"/>')
    for x, y in zip(xs, ys1):
        svg.append(f'<circle cx="{x_px(x):.1f}" cy="{y_px(y):.1f}" r="3" fill="#1f77b4"/>')
    for x, y in zip(xs, ys2):
        svg.append(f'<circle cx="{x_px(x):.1f}" cy="{y_px(y):.1f}" r="3" fill="#ff7f0e"/>')

    legend_x, legend_y = ml + 10, mt + 10
    svg.append(f'<rect x="{legend_x}" y="{legend_y}" width="170" height="45" fill="white" stroke="#ddd"/>')
    svg.append(f'<line x1="{legend_x+10}" y1="{legend_y+15}" x2="{legend_x+40}" y2="{legend_y+15}" stroke="#1f77b4" stroke-width="2.5"/>')
    svg.append(f'<text x="{legend_x+48}" y="{legend_y+19}" font-size="12" font-family="sans-serif">{label1}</text>')
    svg.append(f'<line x1="{legend_x+10}" y1="{legend_y+32}" x2="{legend_x+40}" y2="{legend_y+32}" stroke="#ff7f0e" stroke-width="2.5"/>')
    svg.append(f'<text x="{legend_x+48}" y="{legend_y+36}" font-size="12" font-family="sans-serif">{label2}</text>')

    svg.append(f'<text x="{width/2}" y="{height-15}" text-anchor="middle" font-size="14" font-family="sans-serif">L</text>')
    svg.append(f'<text x="18" y="{height/2}" text-anchor="middle" transform="rotate(-90,18,{height/2})" font-size="14" font-family="sans-serif">{y_label}</text>')
    svg.append('</svg>')
    path.write_text("\n".join(svg))


def main():
    b = parse("baseline.txt")
    o = parse("oap.txt")
    Ls = sorted(set(b) & set(o))

    print("L,baseline_recall,oap_recall,recall_diff,oap_cmps_reduction_pct,baseline_lat_us,oap_lat_us")
    for L in Ls:
        recall_diff = o[L]["recall"] - b[L]["recall"]
        cmps_reduction = 100.0 * (b[L]["cmps"] - o[L]["cmps"]) / b[L]["cmps"] if b[L]["cmps"] else 0.0
        print(f"{L},{b[L]['recall']:.4f},{o[L]['recall']:.4f},{recall_diff:+.4f},{cmps_reduction:.2f},{b[L]['lat_us']:.2f},{o[L]['lat_us']:.2f}")

    outdir = Path("plots")
    outdir.mkdir(exist_ok=True)
    write_simple_line_svg(
        outdir / "recall_vs_L.svg",
        Ls,
        [b[L]["recall"] for L in Ls],
        [o[L]["recall"] for L in Ls],
        "Baseline",
        "OAP",
        "Recall vs L",
        "Recall@10",
    )
    write_simple_line_svg(
        outdir / "cmps_vs_L.svg",
        Ls,
        [b[L]["cmps"] for L in Ls],
        [o[L]["cmps"] for L in Ls],
        "Baseline",
        "OAP",
        "Distance Computations vs L",
        "Avg Distance Computations",
    )

    print("Saved plots:")
    print("- plots/recall_vs_L.svg")
    print("- plots/cmps_vs_L.svg")


if __name__ == "__main__":
    main()
