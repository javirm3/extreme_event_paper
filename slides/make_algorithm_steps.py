"""Step-by-step figures of Grimshaw's algorithm (Section 3) for the backup slides.

Two worked cases:
    Case A, h''(0) > 0 : simulated heavy-tailed sample (n = 10)  -> one zero on each side, Newton only
    Case B, h''(0) < 0 : nylon fibre data of the paper (n = 15)   -> Newton, no-zero detection, bisection

Run from anywhere:  python3 make_algorithm_steps.py
Output: figs/steps_*.pdf (figures) and figs/steps_tab_*.tex (iteration tables)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

FIGS = Path(__file__).resolve().parent / "figs"
C1, C2, C3 = "#9E2A4F", "#2F78B8", "#D08C24"
INK, MUTED, GREEN = "#1A1A1A", "#8a8a8a", "#3C8D5A"
W = 6.4  # inches, ~ \textwidth of a 16:9 frame
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "mathtext.fontset": "cm"})

# ------------------------------------------------------------------ data
XA = np.array([5.387, 0.876, 5.839, 1.474, 1.395, 0.251, 6.192, 0.006, 0.303, 0.613])  # GPD k=-0.25, seed 4
XB = np.array([0.051, 0.140, 0.365, 0.561, 0.030, 0.268, 0.184, 0.100, 0.876, 0.092,
               0.011, 0.200, 0.518, 0.338, 0.056])                                      # Table 1 of the paper


# ------------------------------------------------------------------ paper's functions
def h(t, x):
    u = 1 - t * x
    return (1 + np.mean(np.log(u))) * np.mean(1 / u) - 1


def hp(t, x):
    u = 1 - t * x
    m1, m2, ml = np.mean(1 / u), np.mean(u ** -2.0), np.mean(np.log(u))
    return (m2 - m1 ** 2 - ml * (m1 - m2)) / t


def k_hat(t, x):
    return -np.mean(np.log(1 - t * x))


def profile(t, x):
    n, s = len(x), np.log(1 - t * x).sum()
    return -n - s - n * np.log(-s / (n * t))


def newton(x, start, a, b, maxit=300):
    tol = 1e-3 * min(abs(a), abs(b))  # 1e-3 * eps: the inner end of the interval
    """Step-limited Newton-Raphson: a step leaving [a, b] is replaced by the midpoint towards that end."""
    th, tr = start, [dict(t=start, h=h(start, x), kind="start")]
    for _ in range(maxit):
        new, kind = th - h(th, x) / hp(th, x), "Newton"
        if not (a <= new <= b):
            new, kind = (th + (a if new < a else b)) / 2, "cut"
        tr.append(dict(t=new, h=h(new, x), kind=kind))
        if abs(new - th) < max(tol, 1e-10 * abs(th)):
            break
        th = new
    return tr


def bisection(x, lo, hi, tol):
    """h(lo) and h(hi) have opposite signs; keep the half that still brackets the zero."""
    s_lo, br = np.sign(h(lo + tol, x)), []
    while hi - lo > tol:
        br.append((lo, hi))
        m = (lo + hi) / 2
        lo, hi = (m, hi) if np.sign(h(m, x)) == s_lo else (lo, m)
    br.append((lo, hi))
    return br


def setup(x):
    xbar = x.mean()
    eps = 1e-6 / xbar
    return dict(eps=eps, thL=2 * (x.min() - xbar) / x.min() ** 2, top=1 / x.max(),
                thU=1 / x.max() - eps, h2=np.mean(x ** 2) - 2 * xbar ** 2, Lb=-len(x) * np.log(x.max()))


def candidate(t, x):
    k = k_hat(t, x)
    return dict(t=t, k=k, a=k / t, L=profile(t, x), hp=hp(t, x))


# ------------------------------------------------------------------ run both cases
SA, SB = setup(XA), setup(XB)
A_left = newton(XA, SA["thL"], SA["thL"], -SA["eps"])
A_right = newton(XA, SA["thU"], SA["eps"], SA["thU"])
B_left = newton(XB, SB["thL"], SB["thL"], -SB["eps"])
B_right = newton(XB, SB["thU"], SB["eps"], SB["thU"])
th3 = B_right[-1]["t"]
B_bis = bisection(XB, SB["eps"], th3, SB["eps"])
th4 = sum(B_bis[-1]) / 2
candA = [candidate(A_left[-1]["t"], XA), candidate(A_right[-1]["t"], XA)]
candB = [candidate(th3, XB), candidate(th4, XB)]


# ------------------------------------------------------------------ axes helpers
# Both sides span many orders of magnitude, so x is the log-distance to the end where the action is:
#   negative side: -theta (from |theta_L| down to eps)      positive side: 1/X(n) - theta
# Both axes are inverted so that theta always grows to the right.
def neg_axis(ax, s):
    ax.set_xscale("log")
    ax.set_xlim(-s["thL"] * 2, s["eps"] / 2)
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: rf"$-10^{{{int(round(np.log10(v)))}}}$"))
    ax.set_xlabel(r"$\theta$  (log scale of $|\theta|$)")


def pos_axis(ax, s, x):
    ax.set_xscale("log")
    ax.set_xlim(s["top"] * 1.05, s["eps"] / 3)
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: rf"$10^{{{int(round(np.log10(v)))}}}$"))
    ax.set_xlabel(r"distance $1/X_{(n)}-\theta$ (log scale)")


def ylog(ax, lin, lim):
    ax.set_yscale("symlog", linthresh=lin, linscale=1.5)
    ax.set_ylim(*lim)
    ax.yaxis.set_major_locator(FuncLocator(lin, lim))
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylabel(r"$h(\theta)$")


def FuncLocator(lin, lim):
    """Ticks at 0 and at signed powers of ten, sparse enough to read."""
    from matplotlib.ticker import FixedLocator
    lo, hi = lim
    t = [0.0]
    p = lin
    while p <= max(-lo, hi) * 1.0001:
        if p <= -lo:
            t.append(-p)
        if p <= hi:
            t.append(p)
        p *= 100
    return FixedLocator(sorted(t))


def label_ends(a1, a2, s):
    tr1, tr2 = a1.get_xaxis_transform(), a2.get_xaxis_transform()
    a1.text(-s["thL"], 1.0, r"$\theta_L$", color=C1, transform=tr1, ha="center", va="bottom", fontsize=8)
    a1.text(s["eps"], 1.0, r"$-\varepsilon$", color=MUTED, transform=tr1, ha="center", va="bottom", fontsize=8)
    a2.text(s["eps"], 1.0, r"$\theta_U$", color=C1, transform=tr2, ha="center", va="bottom", fontsize=8)
    a2.text(s["top"] - s["eps"], 1.0, r"$\varepsilon$", color=MUTED, transform=tr2, ha="center",
            va="bottom", fontsize=8)


def curve(ax, s, x, side):
    if side == "neg":
        d = np.geomspace(-s["thL"], s["eps"], 1500)
        ax.plot(d, [h(-v, x) for v in d], color=C2, lw=1.6, zorder=2)
        ax.axvline(-s["thL"], color=C1, ls="--", lw=1)
        ax.axvline(s["eps"], color=MUTED, ls=":", lw=1)
    else:
        d = np.geomspace(s["top"] - s["eps"], s["eps"], 1500)
        ax.plot(d, [h(s["top"] - v, x) for v in d], color=C2, lw=1.6, zorder=2)
        ax.axvline(s["top"] - s["eps"], color=MUTED, ls=":", lw=1)
        ax.axvline(s["eps"], color=C1, ls="--", lw=1)


def X(t, s, side):
    return -t if side == "neg" else s["top"] - t


def draw_newton(ax, tr, s, side, upto=None):
    pts = tr if upto is None else tr[:upto]
    for i in range(len(pts) - 1):
        p, q = pts[i], pts[i + 1]
        if q["kind"] == "Newton":   # tangent line down to the axis, then up to the curve
            ax.plot([X(p["t"], s, side), X(q["t"], s, side)], [p["h"], 0], color=C1, lw=0.9, ls="--")
        else:                       # step cut: midpoint towards the boundary
            ax.annotate("", (X(q["t"], s, side), 0), (X(p["t"], s, side), 0),
                        arrowprops=dict(arrowstyle="->", color=C3, lw=1.1))
        ax.plot([X(q["t"], s, side)] * 2, [0, q["h"]], color=MUTED, lw=0.6, ls=":")
    xs = [X(p["t"], s, side) for p in pts]
    ax.plot(xs, [p["h"] for p in pts], "o", color=C1, ms=3.2, zorder=3)
    ax.plot(xs[-1], pts[-1]["h"], "o", color=C1, ms=7, mec="white", mew=1.3, zorder=4)
    for i in (0,):
        if i < len(pts):
            ax.annotate(str(i), (xs[i], pts[i]["h"]), textcoords="offset points", xytext=(3, -9),
                        fontsize=7, color=C1)


def legend_steps(ax):
    ax.plot([], [], color=C1, ls="--", lw=0.9, label="Newton step (tangent)")
    ax.plot([], [], color=C3, lw=1.1, label="cut step (midpoint to border)")
    ax.legend(fontsize=7, loc="upper left", frameon=False)


def save(fig, name):
    fig.savefig(FIGS / f"{name}.pdf", transparent=True, bbox_inches="tight")
    plt.close(fig)


def two_panels():
    return plt.subplots(1, 2, figsize=(W, 2.6))


# ------------------------------------------------------------------ 0. why the sign of h''(0) matters
def parity():
    f, axs = plt.subplots(1, 2, figsize=(W, 2.3))
    t = np.linspace(-1, 1, 800)
    wall = 25 * np.maximum(np.abs(t) - 0.75, 0) ** 2          # h -> -inf at both outer ends
    cases = [(r"$h''(0)>0$: one zero on each side", [1.2 * t**2 - 1.6 * t**4 - wall], ["-"]),
             (r"$h''(0)<0$: two zeros (solid) or none (dashed)",
              [-1.5 * t**2 + 14 * t**4 - 20 * t**6 - wall, -0.8 * t**2 - 0.6 * t**4 - wall], ["-", "--"])]
    for ax, (title, ys, lss) in zip(axs, cases):
        for y, ls in zip(ys, lss):
            ax.plot(t, y, color=C2, lw=1.8, ls=ls)
            sc = [i for i in np.where(np.diff(np.sign(y)) != 0)[0] if abs(t[i]) > 0.03]
            ax.plot(t[sc], np.zeros(len(sc)), "o", color=C1, ms=6, mec="white", mew=1.2, zorder=3)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(0, color=MUTED, lw=0.6, ls=":")
        ax.text(-1, -1.75, r"$\theta_L$", color=C1, ha="center")
        ax.text(1, -1.75, r"$1/X_{(n)}$", color=C1, ha="center")
        ax.set_ylim(-1.6, 0.5)
        ax.set_xticks([])
        ax.set_yticks([0])
        ax.set_title(title, fontsize=9)
    axs[0].annotate(r"$h\approx\frac{h''(0)}{2}\theta^2>0$", (0.1, 0.012), (0.05, 0.3), fontsize=8,
                    arrowprops=dict(arrowstyle="->", color=INK, lw=0.7))
    axs[1].annotate(r"$h\approx\frac{h''(0)}{2}\theta^2<0$", (0.1, -0.02), (0.05, -0.75), fontsize=8,
                    arrowprops=dict(arrowstyle="->", color=INK, lw=0.7))
    f.tight_layout()
    save(f, "steps_parity")


# ------------------------------------------------------------------ case A frames
def case_A():
    for stage in range(3):
        f, (a1, a2) = two_panels()
        curve(a1, SA, XA, "neg")
        curve(a2, SA, XA, "pos")
        neg_axis(a1, SA)
        pos_axis(a2, SA, XA)
        ylog(a1, 1e-4, (-1.5, 0.01))
        ylog(a2, 1e-3, (-5e4, 0.3))
        a1.set_title("negative side $(\\theta_L,-\\varepsilon)$", fontsize=9, pad=12)
        a2.set_title("positive side $(\\varepsilon,\\theta_U)$", fontsize=9, pad=12)
        label_ends(a1, a2, SA)
        if stage >= 1:
            draw_newton(a1, A_left, SA, "neg")
            legend_steps(a1)
            c = candA[0]
            a1.text(0.97, 0.06, rf"$\theta_1={c['t']:.4f}$, $h'>0$", transform=a1.transAxes, fontsize=8, ha="right")
        if stage >= 2:
            draw_newton(a2, A_right, SA, "pos")
            c = candA[1]
            a2.text(0.97, 0.9, rf"$\theta_2={c['t']:.4f}$, $h'<0$", transform=a2.transAxes, fontsize=8, ha="right")
        f.tight_layout()
        save(f, f"steps_A_{stage}")


# ------------------------------------------------------------------ case B frames
def case_B():
    for stage in range(3):
        f, (a1, a2) = two_panels()
        curve(a1, SB, XB, "neg")
        curve(a2, SB, XB, "pos")
        neg_axis(a1, SB)
        pos_axis(a2, SB, XB)
        ylog(a1, 1e-3, (-1.5, 0.01))
        ylog(a2, 1e-2, (-5e3, 300))
        a1.set_title("negative side $(\\theta_L,-\\varepsilon)$", fontsize=9, pad=12)
        a2.set_title("positive side $(\\varepsilon,\\theta_U)$", fontsize=9, pad=12)
        label_ends(a1, a2, SB)
        if stage >= 1:
            draw_newton(a1, B_left, SB, "neg")
            legend_steps(a1)
            a1.text(0.97, 0.06, r"reaches $-\varepsilon$: no zero, stop", transform=a1.transAxes, fontsize=8, ha="right")
        if stage >= 2:
            draw_newton(a2, B_right, SB, "pos")
            a2.text(0.97, 0.9, rf"$\theta_3={th3:.6f}$, $h'(\theta_3)<0$", transform=a2.transAxes, fontsize=8, ha="right")
            a2.annotate("2nd zero is\nleft of $\\theta_3$", (X(th4, SB, "pos"), 0.004), (2e-2, 0.04),
                        fontsize=7, color=GREEN, arrowprops=dict(arrowstyle="->", color=GREEN))
        f.tight_layout()
        save(f, f"steps_B_{stage}")

    # bisection: one bar per iteration on a linear theta axis
    f, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw=dict(width_ratios=[1.1, 1]))
    t = np.linspace(SB["eps"], th3, 1200)
    a1.plot(t, [h(v, XB) for v in t], color=C2, lw=1.6)
    a1.axhline(0, color=MUTED, lw=0.8)
    a1.set_yscale("symlog", linthresh=1e-3, linscale=1)
    a1.set_ylim(-0.01, 100)
    a1.set_xlim(-0.02, 1.2)
    a1.set_xlabel(r"$\theta$")
    a1.set_ylabel(r"$h(\theta)$")
    a1.plot([SB["eps"], th3], [0, 0], "|", color=C1, ms=12, mew=2)
    a1.text(SB["eps"], -0.0035, r"$\varepsilon$" "\n" r"$h<0$", ha="center", fontsize=8, color=C1)
    a1.text(th3, -0.0035, r"$\theta_3$" "\n" r"$h'<0$", ha="center", fontsize=8, color=C1)
    a1.plot(th4, 0, "*", color=INK, ms=12)
    a1.text(th4, 0.0012, r"$\theta_4$", ha="center")
    a1.set_title(r"$h$ on $(\varepsilon,\theta_3)$: signs differ at the ends", fontsize=9)
    m = 8
    for i, (lo, hi) in enumerate(B_bis[:m]):
        a2.plot([lo, hi], [i, i], color=C3, lw=5, solid_capstyle="butt")
        a2.plot((lo + hi) / 2, i, "|", color=INK, ms=7)
    a2.axvline(th4, color=INK, lw=0.8, ls=":")
    a2.set_ylim(m - 0.5, -0.7)
    a2.set_yticks(range(m))
    a2.set_ylabel("iteration")
    a2.set_xlabel(r"$\theta$")
    a2.set_title(rf"bracket halves: {len(B_bis) - 1} steps to width $\varepsilon$", fontsize=9)
    f.tight_layout()
    save(f, "steps_B_bisect")


# ------------------------------------------------------------------ steps 6-8: candidates on the profile
def profile_fig(x, s, cands, names, name, mle):
    f, ax = plt.subplots(figsize=(W * 0.62, 2.45))
    hi = s["top"] - 1e-7 * s["top"]
    t = np.concatenate([np.linspace(-1, -1e-4, 600), np.linspace(1e-4, hi - 1e-3 * s["top"], 1500),
                        s["top"] - np.geomspace(1e-3 * s["top"], 1e-7 * s["top"], 800)])
    L = np.array([profile(v, x) for v in t])
    ax.plot(t, L, color=C2, lw=1.6)
    ax.axhline(s["Lb"], color=C3, ls="--", lw=1)
    ax.text(0.02, s["Lb"], r"$L_b=-n\ln X_{(n)}$  (boundary $k=1$)", color=C3, fontsize=8,
            ha="left", va="bottom", transform=ax.get_yaxis_transform())
    ax.axvline(0, color=MUTED, lw=0.6, ls=":")
    ax.set_xlim(-1, s["top"] * 1.03)
    for c, nm in zip(cands, names):
        ok = c["hp"] > 0 and c["k"] <= 1
        ax.plot(c["t"], c["L"], "*" if ok else "o", color=INK if ok else C1, ms=12 if ok else 6)
        ax.annotate(rf"{nm}: $k={c['k']:.3f}$" + ("" if ok else " (min)"), (c["t"], c["L"]),
                    textcoords="offset points", xytext=(-10, 8 if ok else -14), fontsize=7.5,
                    ha="right" if c["t"] > 0 else "left")
    ax.set_ylim(*mle)
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"profile $L(\theta)$")
    f.tight_layout()
    save(f, name)


# ------------------------------------------------------------------ iteration tables (LaTeX)
def fmt_t(v):
    if abs(v) < 1e-3:
        m, e = f"{v:.6e}".split("e")
        return rf"{m}\cdot10^{{{int(e)}}}"
    return f"{v:.9g}"


def sci(v):
    if v == 0:
        return "0"
    if 1e-2 <= abs(v) < 1e3:
        return f"{v:.3g}"
    m, e = f"{v:.2e}".split("e")
    return rf"{m}\cdot10^{{{int(e)}}}"


def table(tr, name, keep_head=4, keep_tail=3):
    rows = list(enumerate(tr))
    if len(rows) > keep_head + keep_tail + 1:
        rows = rows[:keep_head] + [None] + rows[-keep_tail:]
    lines = [r"\begin{tabular}{rrrl}\toprule $m$ & $\theta_m$ & $h(\theta_m)$ & step\\\midrule"]
    for r in rows:
        if r is None:
            lines.append(r"$\vdots$ & $\vdots$ & $\vdots$ & \\")
            continue
        i, p = r
        kind = {"start": "start", "Newton": "Newton", "cut": r"\textcolor{orange!80!black}{cut}"}[p["kind"]]
        lines.append(rf"{i} & ${fmt_t(p['t'])}$ & ${sci(p['h'])}$ & {kind}\\")
    lines.append(r"\bottomrule\end{tabular}")
    (FIGS / f"steps_tab_{name}.tex").write_text("\n".join(lines) + "\n")


def numbers():
    """LaTeX macros with every number quoted on the slides."""
    d = {"AthL": f"{SA['thL']:.1f}", "AthU": f"{SA['thU']:.6f}", "Atwo": f"{SA['h2']:.4f}",
         "Athone": f"{candA[0]['t']:.4f}", "Athtwo": f"{candA[1]['t']:.4f}",
         "Akone": f"{candA[0]['k']:.4f}", "Aaone": f"{candA[0]['a']:.4f}", "ALone": f"{candA[0]['L']:.3f}",
         "Aktwo": f"{candA[1]['k']:.3f}", "ALb": f"{SA['Lb']:.3f}",
         "Anleft": str(len(A_left) - 1), "Anright": str(len(A_right) - 1),
         "BthL": f"{SB['thL']:.1f}", "BthU": f"{SB['thU']:.6f}", "Btwo": f"{SB['h2']:.6f}",
         "Bththree": f"{th3:.6f}", "Bthfour": f"{th4:.6f}", "Bkthree": f"{candB[0]['k']:.3f}",
         "Bkfour": f"{candB[1]['k']:.6f}", "Bafour": f"{candB[1]['a']:.6f}", "BLfour": f"{candB[1]['L']:.3f}",
         "BLb": f"{SB['Lb']:.3f}", "Bnleft": str(len(B_left) - 1), "Bnright": str(len(B_right) - 1),
         "Bnbis": str(len(B_bis) - 1), "Beps": f"{SB['eps']:.2e}".replace("e-06", r"\times10^{-6}")}
    (FIGS / "steps_numbers.tex").write_text("".join(rf"\newcommand{{\s{k}}}{{{v}}}" + "\n" for k, v in d.items()))
    return d


if __name__ == "__main__":
    FIGS.mkdir(exist_ok=True)
    parity()
    case_A()
    case_B()
    profile_fig(XA, SA, candA, [r"$\theta_1$", r"$\theta_2$"], "steps_A_profile", (-19.3, -17.5))
    profile_fig(XB, SB, candB, [r"$\theta_3$", r"$\theta_4$"], "steps_B_profile", (0.5, 7))
    table(A_left, "A_left")
    table(A_right, "A_right")
    table(B_left, "B_left")
    table(B_right, "B_right")
    for k, v in numbers().items():
        print(f"{k:10s} {v}")
