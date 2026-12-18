"""Draw the four nylon-fibre illustrations as SVG and convert them to PDF for Beamer.

    1. extrusion   2. twisting into yarn   3. tensile test (stretching)   4. break

Run from anywhere:  python3 make_fibre_svgs.py   (needs Inkscape for the PDF step)
Output: figs/fibre_{1..4}_*.svg and .pdf
"""

import math
import shutil
import subprocess
from pathlib import Path

FIGS = Path(__file__).resolve().parent / "figs"
W, H = 600, 260

# ---- maroon palette of the slides (main.tex) ----
BG, TEXT, PRIMARY, ACCENT, GRAY = "#F2EFEA", "#1A1A1A", "#7B1E3C", "#C44949", "#9A9A9A"


def mix(c1, c2, t):
    """t*c1 + (1-t)*c2, like xcolor's c1!t!c2 with t in [0,1]."""
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(t * x + (1 - t) * y):02X}" for x, y in zip(a, b))


MELT = mix(ACCENT, "#FFFFFF", 0.35)
PALE = mix(PRIMARY, BG, 0.4)
FONT = "font-family='Fira Sans, Helvetica, Arial, sans-serif'"


def svg(body):
    return (f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' viewBox='0 0 {W} {H}'>\n"
            "<defs>\n"
            f"<marker id='ar' viewBox='0 0 10 10' refX='8' refY='5' markerWidth='6' markerHeight='6' orient='auto-start-reverse'>"
            f"<path d='M0,0 L10,5 L0,10 z' fill='context-stroke'/></marker>\n"
            f"<marker id='arT' viewBox='0 0 10 10' refX='8' refY='5' markerWidth='6' markerHeight='6' orient='auto-start-reverse'>"
            f"<path d='M0,0 L10,5 L0,10 z' fill='{TEXT}'/></marker>\n"
            f"<marker id='arA' viewBox='0 0 10 10' refX='8' refY='5' markerWidth='5' markerHeight='5' orient='auto-start-reverse'>"
            f"<path d='M0,0 L10,5 L0,10 z' fill='{ACCENT}'/></marker>\n"
            f"<marker id='arG' viewBox='0 0 10 10' refX='8' refY='5' markerWidth='6' markerHeight='6' orient='auto-start-reverse'>"
            f"<path d='M0,0 L10,5 L0,10 z' fill='{GRAY}'/></marker>\n"
            "</defs>\n" + body + "\n</svg>\n")


def text(x, y, s, size=22, anchor="middle", color=TEXT, weight="normal", italic=False):
    style = " font-style='italic'" if italic else ""
    return (f"<text x='{x}' y='{y}' {FONT} font-size='{size}' text-anchor='{anchor}' "
            f"fill='{color}' font-weight='{weight}'{style}>{s}</text>")


def polyline(pts, color, width, extra=""):
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return (f"<polyline points='{d}' fill='none' stroke='{color}' stroke-width='{width}' "
            f"stroke-linecap='round' stroke-linejoin='round' {extra}/>")


# ------------------------------------------------------------------ 1. extrusion
def extrusion():
    holes = [62, 96, 130, 164, 198]
    b = []
    b.append(f"<rect x='18' y='48' width='20' height='164' fill='{GRAY}' rx='3'/>")          # piston
    b.append(f"<line x1='8' y1='30' x2='82' y2='30' stroke='{TEXT}' stroke-width='3' marker-end='url(#arT)'/>")
    b.append(text(102, 37, "pressure", anchor="start"))
    b.append(f"<rect x='38' y='45' width='125' height='170' rx='12' fill='{MELT}' stroke='{PRIMARY}' stroke-width='3'/>")
    b.append(text(100, 125, "molten"))
    b.append(text(100, 151, "nylon"))
    b.append(f"<rect x='163' y='38' width='24' height='184' fill='{GRAY}'/>")                # spinneret
    for y in holes:
        b.append(f"<rect x='163' y='{y - 4}' width='24' height='8' fill='{MELT}'/>")
    b.append(text(175, 248, "spinneret"))
    for y in holes:                                                                        # filaments
        ye = 130 + (y - 130) * 0.35
        b.append(f"<path d='M187,{y} C330,{y} 440,{ye} 590,{ye}' fill='none' stroke='{PRIMARY}' stroke-width='3.5'/>")
    for x in (300, 360, 420):                                                              # cooling air
        b.append(f"<line x1='{x}' y1='255' x2='{x}' y2='212' stroke='{GRAY}' stroke-width='2.5' "
                 f"stroke-dasharray='6,4' marker-end='url(#arG)'/>")
    b.append(text(440, 248, "cooling air", anchor="start"))
    b.append(text(440, 60, "filaments"))
    return svg("\n".join(b))


# ------------------------------------------------------------------ 2. twisting
def twisting():
    x0, x1, yc = 120, 478, 130
    rate = 4.6                                   # degrees of twist per pixel
    phases = [(0, PRIMARY), (120, ACCENT), (240, mix(PRIMARY, BG, 0.55))]

    def amp(x):
        return 40 - 16 * (x - x0) / (x1 - x0)

    def y(x, ph):
        return yc - amp(x) * math.sin(math.radians((x - x0) * rate + ph))

    b = []
    # incoming filaments, converging on the start of the twist
    for ph, col in phases:
        ys = y(x0, ph)
        yin = yc + (ys - yc) * 2.4
        b.append(f"<path d='M8,{yin:.1f} C70,{yin:.1f} 80,{ys:.1f} {x0},{ys:.1f}' fill='none' "
                 f"stroke='{col}' stroke-width='4.5' stroke-linecap='round'/>")

    # cut each strand in half turns: back halves (cos<0) first, pale; front halves on top with a halo
    def chunks(ph, front):
        out = []
        for m in range(-2, 40):
            if (m % 2 == 0) != front:
                continue
            xa = max(x0, x0 + (-90 + 180 * m - ph) / rate)
            xb = min(x1, x0 + (90 + 180 * m - ph) / rate)
            if xa < xb:
                n = max(4, int((xb - xa) / 3))
                out.append([(xa + (xb - xa) * i / n, y(xa + (xb - xa) * i / n, ph)) for i in range(n + 1)])
        return out

    for ph, col in phases:
        for pts in chunks(ph, front=False):
            b.append(polyline(pts, mix(col, BG, 0.5), 3.5))
    for ph, col in phases:
        for pts in chunks(ph, front=True):
            b.append(polyline(pts, BG, 9))
            b.append(polyline(pts, col, 4.8))

    # rotation arrow and label
    b.append(f"<path d='M150,62 A30,12 0 1,1 205,62' fill='none' stroke='{TEXT}' stroke-width='2.5' marker-end='url(#arT)'/>")
    b.append(text(222, 62, "twisted together into yarn", anchor="start"))

    # bobbin with wound yarn
    b.append(f"<rect x='492' y='78' width='88' height='104' fill='{mix(PRIMARY, '#FFFFFF', 0.25)}'/>")
    for i in range(18):
        xx = 495 + i * 4.8
        b.append(f"<line x1='{xx:.1f}' y1='78' x2='{xx + 5:.1f}' y2='182' stroke='{mix(PRIMARY, BG, 0.75)}' stroke-width='2'/>")
    b.append(f"<rect x='478' y='58' width='14' height='144' rx='3' fill='{GRAY}'/>")
    b.append(f"<rect x='580' y='58' width='14' height='144' rx='3' fill='{GRAY}'/>")
    b.append(text(536, 236, "bobbin"))
    return svg("\n".join(b))


# ------------------------------------------------------------------ 3 & 4. tensile test
def tensile(broken):
    b = []
    yf = 150                                     # fibre height between the grips
    # the long fibre and the short test piece
    b.append(f"<line x1='20' y1='40' x2='380' y2='40' stroke='{PALE}' stroke-width='4' stroke-linecap='round'/>")
    b.append(f"<line x1='150' y1='40' x2='250' y2='40' stroke='{PRIMARY}' stroke-width='6' stroke-linecap='round'/>")
    b.append(text(200, 26, "short piece", size=20))
    b.append(f"<line x1='150' y1='46' x2='85' y2='108' stroke='{GRAY}' stroke-width='1.5' stroke-dasharray='5,4'/>")
    b.append(f"<line x1='250' y1='46' x2='{315 + (14 if broken else 0)}' y2='108' stroke='{GRAY}' "
             f"stroke-width='1.5' stroke-dasharray='5,4'/>")
    # grips (the right one moves away when the fibre breaks)
    dx = 14 if broken else 0
    b.append(f"<rect x='25' y='112' width='60' height='76' rx='4' fill='{GRAY}'/>")
    b.append(f"<rect x='{315 + dx}' y='112' width='60' height='76' rx='4' fill='{GRAY}'/>")
    if not broken:
        # stretched fibre, slightly necked in the middle
        b.append(f"<path d='M85,{yf - 3} C170,{yf - 1.5} 230,{yf - 1.5} 315,{yf - 3} L315,{yf + 3} "
                 f"C230,{yf + 1.5} 170,{yf + 1.5} 85,{yf + 3} z' fill='{PRIMARY}'/>")
        b.append(text(200, 128, "stretching…", italic=True))
    else:
        b.append(polyline([(85, yf), (194, yf), (199, yf - 6), (203, yf + 5)], PRIMARY, 5.5))
        b.append(polyline([(315 + dx, yf), (222, yf), (217, yf + 6), (213, yf - 5)], PRIMARY, 5.5))
        cx = 208
        for a in range(0, 360, 45):
            r1, r2 = 13, 26
            b.append(f"<line x1='{cx + r1 * math.cos(math.radians(a)):.1f}' y1='{yf + r1 * math.sin(math.radians(a)):.1f}' "
                     f"x2='{cx + r2 * math.cos(math.radians(a)):.1f}' y2='{yf + r2 * math.sin(math.radians(a)):.1f}' "
                     f"stroke='{ACCENT}' stroke-width='3' stroke-linecap='round'/>")
        b.append(text(208, 115, "BREAK", color=ACCENT, weight="bold"))
    # pulling arrows
    b.append(f"<line x1='60' y1='218' x2='8' y2='218' stroke='{ACCENT}' stroke-width='4' marker-end='url(#arA)'/>")
    b.append(f"<line x1='{340 + dx}' y1='218' x2='{392 + dx}' y2='218' stroke='{ACCENT}' stroke-width='4' marker-end='url(#arA)'/>")
    b.append(text(200, 226, "increasing load", size=20))

    # load against time
    ox, oy, top, right = 430, 232, 28, 592
    yu = 178
    b.append(f"<line x1='{ox}' y1='{oy}' x2='{right}' y2='{oy}' stroke='{TEXT}' stroke-width='2' marker-end='url(#arT)'/>")
    b.append(f"<line x1='{ox}' y1='{oy}' x2='{ox}' y2='{top}' stroke='{TEXT}' stroke-width='2' marker-end='url(#arT)'/>")
    b.append(text(right, oy + 24, "time", size=18, anchor="end"))
    b.append(text(ox + 8, top + 8, "load", size=18, anchor="start"))
    b.append(f"<line x1='{ox}' y1='{yu}' x2='{right - 4}' y2='{yu}' stroke='{GRAY}' stroke-width='2' stroke-dasharray='6,4'/>")
    b.append(text(ox + 8, yu + 20, "threshold u", size=18, anchor="start", italic=True))
    if not broken:
        b.append(f"<path d='M{ox},{yu} C470,{yu - 25} 495,{yu - 48} 512,{yu - 58}' fill='none' stroke='{PRIMARY}' stroke-width='3.5'/>")
        b.append(f"<circle cx='512' cy='{yu - 58}' r='5' fill='{PRIMARY}'/>")
    else:
        peak = 72
        b.append(f"<path d='M{ox},{yu} C480,{yu - 40} 520,{peak + 25} 545,{peak} L545,{oy}' fill='none' "
                 f"stroke='{PRIMARY}' stroke-width='3.5'/>")
        b.append(f"<circle cx='545' cy='{peak}' r='6.5' fill='{ACCENT}'/>")
        b.append(f"<line x1='568' y1='{yu - 3}' x2='568' y2='{peak + 3}' stroke='{ACCENT}' stroke-width='2.5' "
                 f"marker-start='url(#arA)' marker-end='url(#arA)'/>")
        b.append(text(576, (yu + peak) / 2 + 8, "X", color=ACCENT, weight="bold", anchor="start", italic=True))
    return svg("\n".join(b))


def main():
    FIGS.mkdir(exist_ok=True)
    figures = {"fibre_1_extrusion": extrusion(), "fibre_2_twisting": twisting(),
               "fibre_3_stretch": tensile(False), "fibre_4_break": tensile(True)}
    inkscape = shutil.which("inkscape")
    for name, content in figures.items():
        path = FIGS / f"{name}.svg"
        path.write_text(content, encoding="utf-8")
        if inkscape:
            subprocess.run([inkscape, str(path), "--export-type=pdf",
                            f"--export-filename={FIGS / (name + '.pdf')}"], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("wrote", path.name, "+ pdf" if inkscape else "(no inkscape: pdf skipped)")


if __name__ == "__main__":
    main()
