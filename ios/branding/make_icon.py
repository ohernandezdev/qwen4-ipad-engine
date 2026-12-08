#!/usr/bin/env python3
"""Turbina app icon: a turbine drawn in ASCII, phosphor green on black (writes turbina-icon.svg).

Spec: opaque 1024x1024; radial background #0B140B -> #000000; turbine made only of monospace
characters in #5CFF00 with a blurred green glow; dense hub, 7 wide swept blades, outer ring;
character density follows the position inside each blade so the turbine reads as 3-D.
"""
import math
import os
import xml.sax.saxutils as sx

COLS, ROWS = 46, 27          # grid; monospace cells are ~0.6 wide per 1.0 tall
FS = 30                       # font size (px)
CW, LH = 0.6 * FS, 1.0 * FS   # cell width / line height
RAMP = " .:-=+*%#@"


def cell(x, y):
    r = math.hypot(x, y)
    th = math.atan2(y, x)
    if r > 1.0:
        return " "
    if r < 0.15:
        return "@"
    if r < 0.21:
        return "#" if r < 0.18 else "O"
    if r > 0.90:
        return "=" if r > 0.95 else ":"
    n = 7
    u = ((th + 1.1 * r) * n / (2 * math.pi)) % 1.0     # position across the blade cycle
    w = 0.62 - 0.14 * r                                # blade width (fraction of the pitch)
    if u < w:
        t = u / w                                      # 0 = leading edge, 1 = trailing edge
        level = 9 - int(t * 4.5) - int(r * 1.5)
        return RAMP[max(4, min(9, level))]
    return "." if (u - w) < 0.06 else " "


def main():
    W = H = 1024
    gw, gh = COLS * CW, ROWS * LH
    x0, y0 = (W - gw) / 2, (H - gh) / 2 + 0.78 * FS
    rows = []
    for j in range(ROWS):
        line = "".join(cell((i + 0.5 - COLS / 2) / (COLS / 2), (j + 0.5 - ROWS / 2) / (ROWS / 2)) for i in range(COLS))
        rows.append(line)
    text = "\n".join(
        f'<text x="{x0:.1f}" y="{y0 + k * LH:.1f}" xml:space="preserve">{sx.escape(r)}</text>' for k, r in enumerate(rows))
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <radialGradient id="bg" cx="50%" cy="50%" r="72%"><stop offset="0" stop-color="#0B140B"/><stop offset="1" stop-color="#000000"/></radialGradient>
    <filter id="glow" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="9"/></filter>
  </defs>
  <rect width="{W}" height="{H}" fill="url(#bg)"/>
  <g font-family="DejaVu Sans Mono, Menlo, monospace" font-size="{FS}" font-weight="700" fill="#5CFF00">
    <g filter="url(#glow)" opacity="0.85">{text}</g>
    <g>{text}</g>
  </g>
</svg>
'''
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "turbina-icon.svg")
    open(out, "w").write(svg)
    print("\n".join(rows))


if __name__ == "__main__":
    main()
