#!/usr/bin/env python3
"""Regenerate the README charts from bench-results (stdlib only).

  python3 tools/make_readme_charts.py

Writes docs/decode-steps-light.svg and docs/decode-steps-dark.svg. Every value is read
from bench-results/<run>/result.json, so the chart cannot drift from the measurements.
Colors: dataviz reference palette, blue validated against GitHub's light (#ffffff) and
dark (#0d1117) surfaces.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STEPS = [  # (label, run, note)
    ("Phase-2 engine, 1.5 GB cache", "p3-base-c1536", ""),
    ("+ all experts of a layer in 2 dispatches", "p3-mvg-c1536", ""),
    ("+ expert cache sized from free memory", "p3-auto256", "256 tokens"),
    ("+ attention parallel over keys", "p3-ab-c4", ""),
    ("+ token tile fixed at compile time", "p3-nospec-mvgn", ""),
]

THEMES = {
    "light": dict(bar="#257de0", text="#191919", text2="#666666", grid="#e7e7e7", axis="#c2c2c2"),
    "dark": dict(bar="#338ced", text="#efefef", text2="#9c9c9c", grid="#30363d", axis="#484f58"),
}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


def tok_s(run):
    with open(os.path.join(ROOT, "bench-results", run, "result.json")) as f:
        return json.load(f)["decode_tok_s"]


def svg(theme):
    c = THEMES[theme]
    W, left, right, top, row, bar_h = 820, 300, 70, 78, 40, 22
    xmax = 15.0
    plot_w = W - left - right
    H = top + row * len(STEPS) + 46
    x = lambda v: left + plot_w * v / xmax  # noqa: E731
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="{FONT}" role="img" aria-labelledby="t d">',
           '<title id="t">Decode speed on an 8 GB iPad Pro M4, by optimization step</title>',
           '<desc id="d">' + "; ".join(f"{lab}: {tok_s(run):.2f} tok/s" for lab, run, _ in STEPS) + "</desc>",
           f'<text x="0" y="24" font-size="18" font-weight="600" fill="{c["text"]}">'
           'Decode speed on an 8 GB iPad Pro M4</text>',
           f'<text x="0" y="48" font-size="13" fill="{c["text2"]}">tokens per second, UD-IQ1_S, greedy. '
           'Each step decodes the same tokens as the one before it.</text>']
    base_y = top + row * len(STEPS)
    for v in range(0, int(xmax) + 1, 5):
        gx = x(v)
        out.append(f'<line x1="{gx:.1f}" y1="{top - 8}" x2="{gx:.1f}" y2="{base_y}" '
                   f'stroke="{c["grid"] if v else c["axis"]}" stroke-width="1"/>')
        out.append(f'<text x="{gx:.1f}" y="{base_y + 18}" font-size="12" fill="{c["text2"]}" '
                   f'text-anchor="middle">{v}</text>')
    for i, (lab, run, note) in enumerate(STEPS):
        v = tok_s(run)
        y = top + i * row + (row - bar_h) / 2 - 6
        x0, x1, r = x(0), x(v), 4
        # bar anchored square at the baseline, 4 px rounded data end
        out.append(f'<path d="M{x0:.1f},{y:.1f} H{x1 - r:.1f} A{r},{r} 0 0 1 {x1:.1f},{y + r:.1f} '
                   f'V{y + bar_h - r:.1f} A{r},{r} 0 0 1 {x1 - r:.1f},{y + bar_h:.1f} H{x0:.1f} Z" '
                   f'fill="{c["bar"]}"><title>{lab}: {v:.2f} tok/s ({run})</title></path>')
        weight = ' font-weight="600"' if i == len(STEPS) - 1 else ""
        out.append(f'<text x="{left - 12}" y="{y + bar_h / 2 + 4.5:.1f}" font-size="13" fill="{c["text"]}" '
                   f'text-anchor="end"{weight}>{lab}</text>')
        val = f"{v:.2f}" + (f" ({note})" if note else "")
        out.append(f'<text x="{x1 + 8:.1f}" y="{y + bar_h / 2 + 4.5:.1f}" font-size="13" fill="{c["text"]}"'
                   f'{weight}>{val}</text>')
    out.append(f'<text x="{x(xmax):.1f}" y="{base_y + 38}" font-size="12" fill="{c["text2"]}" text-anchor="end">'
               'source: bench-results/p3-*/result.json</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main():
    for theme in THEMES:
        path = os.path.join(ROOT, "docs", f"decode-steps-{theme}.svg")
        with open(path, "w") as f:
            f.write(svg(theme))
        print("wrote", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
