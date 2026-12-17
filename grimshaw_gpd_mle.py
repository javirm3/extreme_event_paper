# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "altair==6.4.0",
#     "marimo",
#     "matplotlib",
#     "numpy",
#     "pandas",
#     "scipy",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    layout_file="layouts/grimshaw_gpd_mle.slides.json",
)


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from scipy.optimize import brentq
    from scipy.stats import genpareto, norm

    from matplotlib.colors import LinearSegmentedColormap

    # Palette matched to the beamer template (granate), validated for colour-blind separation
    C1, C2, C3 = "#9E2A4F", "#2F78B8", "#D08C24"
    INK, MUTED = "#1A1A1A", "#8a8a8a"
    CMAP = LinearSegmentedColormap.from_list("granate", ["#F8F2EE", "#C98A9C", "#7B1E3C"])
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": MUTED,
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.8,
            "lines.linewidth": 2,
            "font.size": 10,
            "legend.frameon": False,
        }
    )
    return C1, C2, C3, CMAP, INK, MUTED, genpareto, mo, norm, np, pd, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Computing Maximum Likelihood Estimates for the Generalized Pareto Distribution

    **Scott D. Grimshaw** (1993), *Technometrics* 35(2), 185–191.

    The **generalized Pareto distribution (GPD)** is the standard model for *exceedances over a high threshold*
    (peaks-over-threshold). The maximum likelihood estimator of its two parameters $(k,\alpha)$ is the
    preferred one, but it has no closed form, and a naive 2-D numerical search is fragile:
    the likelihood can be unbounded, the parameter space is constrained by the data, and the MLE may not even exist.

    **Contribution of the paper.** Using a reparameterization due to Davison (1984), the
    2-D search for the zeros of the gradient is reduced to a **1-D root search** of a function $h(\theta)$,
    for which the paper proves **explicit bounds** on where the roots can be. From that it builds a
    **safe algorithm** (bounded Newton–Raphson + bisection) that returns the MLE or says that it does not exist.

    This notebook:

    1. refreshes the GPD and peaks-over-threshold;
    2. reproduces every number of the paper's nylon-fibre example (Table 1, Section 4, Figures 1–2);
    3. shows *geometrically* why the dimension reduction works;
    4. checks the algorithm in a **simulation study** (when does the MLE exist? are the asymptotic CIs any good?);
    5. applies it to a dataset other than the paper's: **River Nidd peak flows** (Yorkshire, 1934–1969).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Refresher: exceedances and the GPD

    Let $Y$ be a variable (a river flow, a rainfall, a fibre strength…) and $u$ a high threshold.
    The **exceedances** $X = Y-u \mid Y>u$ are, for $u$ large enough and under very general conditions
    (Pickands 1975, Balkema–de Haan), approximately GPD distributed. This is the
    peaks-over-threshold counterpart of the GEV limit for block maxima.

    Grimshaw's parameterization (shape $k$, scale $\alpha>0$):

    $$
    F(x;k,\alpha)=1-\Big(1-\frac{kx}{\alpha}\Big)^{1/k}\quad (k\neq 0),\qquad F(x;0,\alpha)=1-e^{-x/\alpha},
    $$

    with support $x>0$ if $k\le 0$ and $0<x<\alpha/k$ if $k>0$. The quantile function is
    $Q(u)=-\alpha\, g(1-u;k)$ with the Box–Cox transform $g(z;\lambda)=(z^\lambda-1)/\lambda$.

    | Grimshaw / Hosking–Wallis | Coles / scipy `genpareto` | tail |
    |---|---|---|
    | $k<0$ | $\xi=-k>0$ | heavy (Pareto); moments of order $\ge 1/\xi$ are infinite |
    | $k=0$ | $\xi=0$ | exponential |
    | $0<k$ | $\xi<0$ | bounded, upper endpoint $Q(1)=\alpha/k$ |
    | $k=1$ | $\xi=-1$ | uniform $(0,\alpha)$ |

    > ⚠️ **Sign convention:** $k = -\xi$. In scipy, `genpareto(c=-k, scale=alpha)`.

    Move the sliders to see the three regimes.
    """)


@app.cell
def _(mo):
    k_demo = mo.ui.slider(-0.8, 1.0, step=0.05, value=0.3, label="shape $k$", show_value=True)
    alpha_demo = mo.ui.slider(0.2, 3.0, step=0.1, value=1.0, label=r"scale $\alpha$", show_value=True)
    mo.hstack([k_demo, alpha_demo], justify="start")
    return alpha_demo, k_demo


@app.cell
def _(C1, C2, MUTED, alpha_demo, k_demo, np, plt):
    def gpd_pdf(x, k, alpha):
        """f(x) = (1/alpha) (1 - k x/alpha)^(1/k - 1) on the support (0 if outside)."""
        x = np.asarray(x, float)
        if abs(k) < 1e-12:
            return np.exp(-x / alpha) / alpha * (x > 0)
        t = 1 - k * x / alpha
        out = np.zeros_like(x)
        ok = (x > 0) & (t > 0)
        out[ok] = t[ok] ** (1 / k - 1) / alpha
        return out

    _x = np.linspace(1e-4, 6, 800)
    fig_demo, ax_demo = plt.subplots(figsize=(7, 3))
    ax_demo.plot(_x, np.exp(-_x), color=MUTED, lw=1.5, ls="--", label=r"exponential $k=0,\ \alpha=1$")
    ax_demo.plot(_x, gpd_pdf(_x, k_demo.value, alpha_demo.value), color=C1,
                 label=fr"GPD $k={k_demo.value:.2f},\ \alpha={alpha_demo.value:.1f}$")
    if k_demo.value > 0:
        ax_demo.axvline(alpha_demo.value / k_demo.value, color=C2, lw=1.2, ls=":")
        ax_demo.text(alpha_demo.value / k_demo.value, ax_demo.get_ylim()[1] * 0.9, r"  endpoint $\alpha/k$",
                     color=MUTED)
    ax_demo.set_ylim(0, 2.2)
    ax_demo.set_xlabel("x")
    ax_demo.set_ylabel("density")
    ax_demo.legend()
    fig_demo
    return (gpd_pdf,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The motivating data: nylon carpet fibres (Table 1)

    Tensile strength of $n=15$ fibres **minus the (secret) testing threshold**, in kg/mm². Only fibres stronger
    than the threshold are observed, so these are exceedances. Figure 1 of the paper shows an Epanechnikov
    kernel estimate with bandwidth 0.18 and a boundary correction (here: reflection at 0, which is a simpler
    correction than Gasser–Müller's boundary kernels).
    """)


@app.cell
def _(np):
    # Table 1 of the paper
    X = np.array([0.051, 0.140, 0.365, 0.561, 0.030,
                  0.268, 0.184, 0.100, 0.876, 0.092,
                  0.011, 0.200, 0.518, 0.338, 0.056])
    n = len(X)

    def kde_epanechnikov(grid, data, bw):
        """Epanechnikov KDE with reflection at 0 (data are > 0)."""
        def K(u):
            return 0.75 * (1 - u**2) * (np.abs(u) <= 1)
        u1 = (grid[:, None] - data[None, :]) / bw
        u2 = (grid[:, None] + data[None, :]) / bw
        return (K(u1) + K(u2)).sum(axis=1) / (len(data) * bw)

    return X, kde_epanechnikov, n


@app.cell
def _(C1, INK, X, kde_epanechnikov, mo, np, plt):
    grid_kde = np.linspace(0, 1, 400)
    fig1, ax1 = plt.subplots(figsize=(6, 3))
    ax1.plot(grid_kde, kde_epanechnikov(grid_kde, X, 0.18), color=C1, label="Epanechnikov KDE, h = 0.18")
    ax1.plot(X, np.zeros_like(X), "o", mfc="none", mec=INK, ms=8, label="15 observations")
    ax1.set_xlabel("exceedance x (kg/mm²)")
    ax1.set_ylabel("estimated f(x)")
    ax1.set_title("Figure 1 (reproduced)")
    ax1.legend()
    mo.hstack(
        [fig1, mo.md(
            f"""
    | statistic | value | paper |
    |---|---|---|
    | mean | {X.mean():.5f} | .25207 |
    | median | {np.median(X):.5f} | .16200 |
    | sd | {X.std(ddof=1):.5f} | .24360 |
    | IQR | {np.subtract(*np.percentile(X, [75, 25], method="hazen")):.5f} | .29000 |
    """)],
        align="center",
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The 2-D problem

    For a sample $\mathbf X=(X_1,\dots,X_n)$ with largest value $X_{(n)}$ the log-likelihood is

    $$
    L(k,\alpha;\mathbf X) = -n\ln\alpha + \Big(\frac1k-1\Big)\sum_{i=1}^n \ln\Big(1-\frac{kX_i}{\alpha}\Big)\quad(k\ne 0),
    \qquad L(0,\alpha;\mathbf X)=-n\ln\alpha-\frac1\alpha\sum X_i .
    $$

    Three difficulties:

    * **Data-dependent support:** for $k>0$ we need $\alpha > kX_{(n)}$.
    * **Unbounded likelihood:** if $k>1$, $L\to+\infty$ as $\alpha/k\downarrow X_{(n)}$ — so the constraint $k\le 1$ is imposed.
      At $k=1$ (uniform) the best is $\alpha = X_{(n)}$, giving the *boundary value* $L_b=-n\ln X_{(n)}$.
    * **$k=0$ is a stationary point only if** $\frac1n\sum X_i^2 = 2\bar X^2$ — generically it is not, so it is excluded.

    So the MLE is searched on $\mathcal A=\{k<0,\alpha>0\}\cup\{0<k\le1,\ \alpha/k>X_{(n)}\}$.
    The figure below shows the surface for Table 1. White area: outside the support.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. The dimension reduction: profile likelihood in $\theta = k/\alpha$

    Setting $\partial L/\partial k = \partial L/\partial\alpha = 0$ and combining the equations gives (Davison 1984)

    $$
    \hat k = -\frac1n\sum_{i=1}^n\ln\big(1-\hat\theta X_i\big),\qquad \hat\theta=\hat k/\hat\alpha .
    $$

    So **for a fixed ratio $\theta=k/\alpha$ the best $k$ is explicit**. Geometrically, a fixed $\theta$ is a straight
    line $\alpha = k/\theta$ through the origin of the $(k,\alpha)$ plane; maximizing along each line traces a
    *ridge*, and the MLE is the highest point of the ridge. Plugging $\hat k(\theta)$ in gives the
    **profile log-likelihood** (eq. 2.1):

    $$
    L(\theta;\mathbf X) = -n-\sum_{i=1}^n\ln(1-\theta X_i)-n\ln\Big[-\frac1{n\theta}\sum_{i=1}^n\ln(1-\theta X_i)\Big],
    \qquad \theta\in\mathcal B=\{\theta<1/X_{(n)},\ \theta\ne0\}.
    $$

    Drag the slider: the dashed line is the set $\{k/\alpha=\theta\}$, the dot is its best point $(\hat k(\theta),\hat\alpha(\theta))$,
    and on the right its height is the profile $L(\theta)$.
    """)


@app.cell
def _(mo):
    theta_slider = mo.ui.slider(-4.995, 1.135, step=0.01, value=0.415, label=r"$\theta = k/\alpha$",
                                show_value=True, full_width=True)
    theta_slider
    return (theta_slider,)


@app.cell
def _(np):
    # ---------- core functions of the paper ----------
    def gpd_loglik(k, alpha, x):
        """GPD log-likelihood L(k, alpha; X), Section 2 (vectorised in k, alpha)."""
        x = np.asarray(x, float)
        k, alpha = np.broadcast_arrays(np.asarray(k, float), np.asarray(alpha, float))
        kk, aa = k[..., None], alpha[..., None]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = 1 - kk * x / aa
            ll = -len(x) * np.log(alpha) + (1 / k - 1) * np.log(t).sum(-1)
            ll_exp = -len(x) * np.log(alpha) - x.sum() / alpha
        ll = np.where(np.abs(k) < 1e-12, ll_exp, ll)
        bad = (alpha <= 0) | np.any(t <= 0, axis=-1)
        out = np.where(bad, -np.inf, ll)
        return out.item() if out.ndim == 0 else out

    def k_hat(theta, x):
        """k as an explicit function of theta (Section 2.1)."""
        return -np.mean(np.log(1 - theta * x))

    def profile_loglik(theta, x):
        """Profile log-likelihood L(theta; X), eq. (2.1)."""
        n_ = len(x)
        s = np.log(1 - theta * x).sum()
        return -n_ - s - n_ * np.log(-s / (n_ * theta))

    def h(theta, x):
        """h(theta), eq. (2.2): dL/dtheta = 0  <=>  h(theta) = 0."""
        t = 1 - theta * x
        return (1 + np.mean(np.log(t))) * np.mean(1 / t) - 1

    def h_prime(theta, x):
        """h'(theta), eq. (2.3)."""
        t = 1 - theta * x
        m1, m2, ml = np.mean(1 / t), np.mean(t**-2.0), np.mean(np.log(t))
        return (m2 - m1**2 - ml * (m1 - m2)) / theta

    return gpd_loglik, h, h_prime, k_hat, profile_loglik


@app.cell
def _(
    C2,
    C3,
    CMAP,
    INK,
    MUTED,
    X,
    gpd_loglik,
    k_hat,
    np,
    plt,
    profile_loglik,
    theta_slider,
):
    kg = np.linspace(-1.2, 1.15, 400)
    ag = np.linspace(0.02, 1.6, 400)
    KK, AA = np.meshgrid(kg, ag)
    LL = gpd_loglik(KK, AA, X)
    L_top = 5.697968

    th = theta_slider.value
    k_th = k_hat(th, X)
    a_th = k_th / th

    fig_ridge, (axc, axp) = plt.subplots(1, 2, figsize=(11, 4.2))
    cs = axc.contourf(KK, AA, np.where(np.isfinite(LL), LL, np.nan),
                      levels=L_top + 0.01 - np.array([40, 20, 10, 6, 4, 2, 1, 0.5, 0]),
                      cmap=CMAP, alpha=0.9)
    fig_ridge.colorbar(cs, ax=axc, label="L(k, α)")
    axc.fill_betweenx(ag, 1, kg.max(), color="#f0f0f0", zorder=0.5)
    axc.text(1.01, 1.5, "k>1", color=MUTED, fontsize=8)
    kpos = np.linspace(0, 1.15, 50)
    axc.plot(kpos, kpos * X.max(), color=MUTED, lw=1.2)
    axc.text(0.55, 0.38, r"$\alpha = kX_{(n)}$", color=MUTED, rotation=30)

    # ridge of profile maxima
    th_ridge = np.concatenate([-np.geomspace(60, 1e-3, 200), np.geomspace(1e-3, 1 / X.max() - 1e-4, 300)])
    k_ridge = np.array([k_hat(t, X) for t in th_ridge])
    axc.plot(k_ridge, k_ridge / th_ridge, color=C3, lw=1.5, label=r"ridge $(\hat k(\theta),\hat k(\theta)/\theta)$")
    # current line alpha = k/theta
    axc.plot(kg, kg / th, color=C2, ls="--", lw=1.5, label=fr"line $k/\alpha={th:.2f}$")
    axc.plot(k_th, a_th, "o", color=C2, ms=9, mec="white", mew=2)
    axc.plot(0.117698, 0.283040, "*", color=INK, ms=13, label="MLE (paper)")
    axc.set_xlim(kg.min(), kg.max())
    axc.set_ylim(ag.min(), ag.max())
    axc.set_xlabel("k")
    axc.set_ylabel("α")
    axc.legend(loc="upper left", fontsize=8)
    axc.set_title("2-D log-likelihood and the ridge")

    th_grid = np.concatenate([np.linspace(-5, -1e-3, 400), np.linspace(1e-3, 1 / X.max() - 1e-6, 400)])
    prof = np.array([profile_loglik(t, X) for t in th_grid])
    axp.plot(th_grid[th_grid < 0], prof[th_grid < 0], color=C3)
    axp.plot(th_grid[th_grid > 0], prof[th_grid > 0], color=C3)
    axp.plot(th, profile_loglik(th, X), "o", color=C2, ms=9, mec="white", mew=2)
    axp.axvline(1 / X.max(), color=MUTED, lw=1, ls=":")
    axp.text(1 / X.max(), 1.3, r" $1/X_{(n)}$", color=MUTED)
    axp.axhline(-len(X) * np.log(X.max()), color=MUTED, lw=1, ls="--")
    axp.text(-4.9, -len(X) * np.log(X.max()) + 0.2, r"boundary value $L_b=-n\ln X_{(n)}$", color=MUTED, fontsize=8)
    axp.set_ylim(1, 7)
    axp.set_xlabel("θ")
    axp.set_ylabel("profile L(θ)")
    axp.set_title(fr"profile: L({th:.2f}) = {profile_loglik(th, X):.3f},  k̂={k_th:.3f}, α̂={a_th:.3f}")
    fig_ridge.tight_layout()
    fig_ridge


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Note the two traps of the profile likelihood:

    * $L(\theta)\to+\infty$ as $\theta\to 1/X_{(n)}$, even though $L(k,\alpha)\to-\infty$ there — the profile
      must **not** be maximized blindly (it would run to the singularity). The blow-up only happens extremely close
      to $1/X_{(n)}$ (roughly when $1-\theta X_{(n)} < e^{-n}$), which is why it is invisible on the plot and why the
      paper stops the search at $\theta_U = 1/X_{(n)}-\varepsilon$;
    * every local maximum of $L(\theta)$ comes with a local minimum, so the derivative has **several roots**.

    ### The function $h(\theta)$ and the theorem

    $dL/d\theta=0 \iff h(\theta)=0$, with (eq. 2.2)

    $$
    h(\theta)=\Big[1+\frac1n\sum\ln(1-\theta X_i)\Big]\Big[\frac1n\sum(1-\theta X_i)^{-1}\Big]-1 .
    $$

    In fact $dL/d\theta = -c(\theta)\,h(\theta)$ with $c(\theta)>0$, so a **local maximum of $L$ is a root where $h$ goes
    from $-$ to $+$** ($h'>0$), and a local minimum a root with $h'<0$.

    **Theorem.**
    1. $\lim_{\theta\to1/X_{(n)}}h(\theta)=-\infty$;
    2. $h(\theta)<0$ for all $\theta<\theta_L=2(X_{(1)}-\bar X)/X_{(1)}^2$  *(lower bound on the roots)*;
    3. $h'(\theta)$ is given by eq. (2.3) *(needed for Newton–Raphson)*;
    4. $\lim_{\theta\to0}h'(\theta)=0$ and $h(0)=0$  *(0 is a trivial, inadmissible root)*;
    5. $\lim_{\theta\to0}h''(\theta)=\frac1n\sum X_i^2-2\bar X^2$  *(sign of $h$ next to 0)*.

    Consequences: all roots lie in $(\theta_L,0)\cup(0,\theta_U)$ with $\theta_U = 1/X_{(n)}-\varepsilon$; next to 0, $h$ has the
    sign of $h''(0)$. If $h''(0)>0$ there is an **odd** number of roots on each side (in practice 1 + 1);
    if $h''(0)<0$ an **even** number (0 or 2) on each side.
    """)


@app.cell
def _(C1, C2, C3, MUTED, X, h, h_prime, np, plt):
    eps_ex = 1e-6 / X.mean()
    thL_ex = 2 * (X.min() - X.mean()) / X.min() ** 2
    thU_ex = 1 / X.max() - eps_ex

    fig_h, (axh1, axh2) = plt.subplots(1, 2, figsize=(11, 3.8))
    tneg = -np.geomspace(-thL_ex * 1.5, 1e-4, 600)
    tpos = np.linspace(1e-4, thU_ex - 2e-6, 2000)
    axh1.plot(tneg, [h(t, X) for t in tneg], color=C1)
    axh1.plot(tpos, [h(t, X) for t in tpos], color=C1)
    axh1.set_xscale("symlog", linthresh=1)
    axh1.axvline(thL_ex, color=C2, ls="--", lw=1.2)
    axh1.text(thL_ex, 0.25, r" $\theta_L$", color=C2)
    axh1.axhline(0, color=MUTED, lw=1)
    axh1.set_ylim(-1.2, 0.6)
    axh1.set_xlabel("θ (symlog scale)")
    axh1.set_ylabel("h(θ)")
    axh1.set_title(r"whole domain $\mathcal{B}$: $h<0$ left of $\theta_L$")

    tz = np.linspace(-1, thU_ex - 2e-6, 2000)
    tz = tz[np.abs(tz) > 1e-6]
    axh2.plot(tz, [h(t, X) for t in tz], color=C1)
    axh2.axhline(0, color=MUTED, lw=1)
    axh2.axvline(1 / X.max(), color=MUTED, lw=1, ls=":")
    axh2.set_ylim(-0.03, 0.12)
    axh2.set_xlabel("θ")
    axh2.set_title(fr"zoom; $h''(0)$ = {np.mean(X**2) - 2 * X.mean()**2:.6f} < 0 → 0 or 2 roots per side")
    for r_, lab in [(0.4158348, "local max of L"), (1.1415459, "local min of L")]:
        axh2.plot(r_, 0, "o", color=C3 if h_prime(r_, X) > 0 else C2, ms=9, mec="white", mew=2)
        axh2.annotate(lab, (r_, 0), (r_ - 0.55, 0.06), color=MUTED, fontsize=8,
                      arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    fig_h.tight_layout()
    fig_h
    return (fig_h,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. The algorithm (Section 3)

    1. $\varepsilon = 10^{-6}/\bar X$ (θ has units 1/x, so ε must scale with the data).
    2. Bounds $\theta_L = 2(X_{(1)}-\bar X)/X_{(1)}^2$, $\theta_U=1/X_{(n)}-\varepsilon$.
    3. Compute $h''(0)=\frac1n\sum X_i^2-2\bar X^2$.
    4. **If $h''(0)>0$:** one root on each side. Search $(\theta_L,-\varepsilon)$ from $\theta_L$ and $(\varepsilon,\theta_U)$ from $\theta_U$
       with the *modified Newton–Raphson* of Numerical Recipes (`rtsafe`: Newton steps, replaced by a bisection
       step whenever Newton would leave the interval).
    5. **If $h''(0)<0$:** on each side, run Newton from the outer end. If it converges to $\pm\varepsilon$ there is no root on that side.
       Otherwise it finds one root $\theta^{(0)}$; the sign of $h'(\theta^{(0)})$ says on which side of it the second root lies, which is found by **bisection**.
    6. For each root, $k_i = -\frac1n\sum\ln(1-\theta_i X_i)$, $\alpha_i = k_i/\theta_i$ (eq. 2.4), evaluate $L(k_i,\alpha_i)$.
    7. $(k_m,\alpha_m)$ = the best local maximum in $\mathcal A$; if there is none, **the MLE does not exist**.
    8. If $L(k_m,\alpha_m) > -n\ln X_{(n)}$ the MLE is $(k_m,\alpha_m)$, else it is the boundary point $(1, X_{(n)})$.
    """)


@app.cell
def _(gpd_loglik, h, h_prime, k_hat, np):
    def newton_bounded(x, start, a, b, tol, maxit=300):
        """Newton-Raphson whose step is limited so that the iterate stays in [a, b].
        If there is no root it slides to the boundary (step 5A/5E of the paper)."""
        th = start
        for _ in range(maxit):
            new = th - h(th, x) / h_prime(th, x)
            if not (a <= new <= b):
                new = (th + (a if new < a else b)) / 2
            if abs(new - th) < tol:
                return new
            th = new
        return th

    def rtsafe(x, a, b, start, tol, maxit=300):
        """Numerical Recipes 'rtsafe': Newton + bisection on a bracketing interval (step 4)."""
        lo, hi = (a, b) if h(a, x) < 0 else (b, a)
        th, dx_old = start, abs(b - a)
        dx = dx_old
        for _ in range(maxit):
            f, df = h(th, x), h_prime(th, x)
            if ((th - hi) * df - f) * ((th - lo) * df - f) > 0 or abs(2 * f) > abs(dx_old * df):
                dx_old, dx = dx, 0.5 * (hi - lo)          # bisection step
                th = lo + dx
            else:
                dx_old, dx = dx, f / df                   # Newton step
                th = th - dx
            if abs(dx) < tol:
                return th
            if h(th, x) < 0:
                lo = th
            else:
                hi = th
        return th

    def bisect_known(x, a, sign_a, b, tol):
        """Bisection when the sign of h just inside a is known (h(a) itself may be ~0)."""
        while b - a > tol:
            m = (a + b) / 2
            if np.sign(h(m, x)) == sign_a:
                a = m
            else:
                b = m
        return (a + b) / 2

    def grimshaw_mle(x):
        """Section 3 algorithm. Returns the MLE (k, alpha), its status and a trace of all steps."""
        x = np.asarray(x, float)
        n_ = len(x)
        xbar = x.mean()
        eps = 1e-6 / xbar                                       # step 1
        thL = 2 * (x.min() - xbar) / x.min() ** 2               # step 2
        thU = 1 / x.max() - eps
        h2 = np.mean(x**2) - 2 * xbar**2                        # step 3
        s0 = np.sign(h2)                                        # sign of h next to 0
        roots, trace = [], []
        for side, outer, inner in (("negative", thL, -eps), ("positive", thU, eps)):
            if np.sign(h(outer, x)) != s0:                      # bracketed: step 4 (rtsafe)
                r = rtsafe(x, outer, inner, outer, eps)
                how = "Newton-Raphson (rtsafe, bracketed)"
            else:                                               # step 5 A/E
                r = newton_bounded(x, outer, min(outer, inner), max(outer, inner), eps)
                how = "step-limited Newton-Raphson"
            if abs(r - inner) < 100 * eps:
                trace.append((side, how, "converged to the boundary: no zero", np.nan))
                continue
            roots.append(r)
            trace.append((side, how, f"zero found, h'={h_prime(r, x):+.4g}", r))
            if h2 < 0:                                          # step 5 B-D / F-H
                right = 1.0 if h_prime(r, x) > 0 else -1.0     # sign of h just right of r
                if (inner > r) == (right != s0):                # 2nd zero between r and the inner end
                    a, b = sorted((r, inner))
                    sa = right if a == r else s0
                else:                                           # 2nd zero between the outer end and r
                    a, b = sorted((r, outer))
                    sa = np.sign(h(a, x)) if a == outer else right
                r2 = bisect_known(x, a, sa, b, eps)
                roots.append(r2)
                trace.append((side, "bisection", f"second zero on ({a:.6g}, {b:.6g})", r2))
        cands = []
        for t in roots:                                         # step 6, eq. (2.4)
            k_i = k_hat(t, x)
            a_i = k_i / t
            cands.append(dict(theta=t, k=k_i, alpha=a_i, L=gpd_loglik(k_i, a_i, x),
                              local_max=bool(h_prime(t, x) > 0), in_A=bool(k_i <= 1)))
        good = [c for c in cands if c["local_max"] and c["in_A"]]   # step 7
        Lb = -n_ * np.log(x.max())
        if not good:
            status, k_, a_ = "no MLE", np.nan, np.nan
        else:
            best = max(good, key=lambda c: c["L"])
            if best["L"] > Lb:                                   # step 8
                status, k_, a_ = "local max", best["k"], best["alpha"]
            else:
                status, k_, a_ = "boundary", 1.0, x.max()
        return dict(k=k_, alpha=a_, status=status, eps=eps, thL=thL, thU=thU, h2=h2,
                    cands=cands, Lb=Lb, trace=trace)

    return (grimshaw_mle,)


@app.cell
def _(X, genpareto, gpd_loglik, grimshaw_mle, mo, pd):
    fit_ex = grimshaw_mle(X)
    steps_tbl = pd.DataFrame(
        [("θ_L", fit_ex["thL"], -3994.490358), ("θ_U", fit_ex["thU"], 1.141552),
         ("h''(0)", fit_ex["h2"], -0.008455), ("L_b = −n ln X(n)", fit_ex["Lb"], 1.985838)],
        columns=["quantity", "ours", "paper"],
    )
    trace_tbl = pd.DataFrame(fit_ex["trace"], columns=["side", "method", "result", "θ"])
    cand_tbl = pd.DataFrame(fit_ex["cands"])
    c_sp, _, a_sp = genpareto.fit(X, floc=0)
    mo.vstack([
        mo.md("**Bounds** (steps 1–3)"), steps_tbl,
        mo.md("**Root search** (steps 4–5)"), trace_tbl,
        mo.md("**Candidates** (step 6). Paper: θ₃=1.141551 (k=1.111, α=.9736, L=2.0724) and θ₄=.415834 (k=.117698, α=.283040, L=5.697968)"),
        cand_tbl,
        mo.md(
            f"""**Result** (steps 7–8): status = `{fit_ex['status']}`,
    $\\hat k = {fit_ex['k']:.6f}$, $\\hat\\alpha = {fit_ex['alpha']:.6f}$ (paper: .117698, .283040),
    $L = {gpd_loglik(fit_ex['k'], fit_ex['alpha'], X):.6f}$ > $L_b$ = {fit_ex['Lb']:.6f}.

    Cross-check with a generic 2-D optimiser, `scipy.stats.genpareto.fit(X, floc=0)`:
    $k = {-c_sp:.6f}$, $\\alpha = {a_sp:.6f}$, $L = {gpd_loglik(-c_sp, a_sp, X):.6f}$.

    The root $\\theta_3$ sits within $10^{{-5}}$ of the singularity $1/X_{{(n)}}$, so its exact value depends on
    floating-point precision (the paper used the MATRIX language in 1990); it is a local *minimum* with $k>1$,
    i.e. outside $\\mathcal A$, so it never matters."""
        ),
    ])
    return (fit_ex,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Inference: asymptotic normality, CIs and the endpoint $Q(1)$

    For $k<1/2$ (R. L. Smith 1984) the MLE is asymptotically normal and efficient:

    $$
    \begin{bmatrix}\hat k\\ \hat\alpha\end{bmatrix}\ \text{is}\ AN\!\left(\begin{bmatrix}k\\ \alpha\end{bmatrix},\
    \frac1n\begin{bmatrix}(1-k)^2 & \alpha(1-k)\\ \alpha(1-k) & 2\alpha^2(1-k)\end{bmatrix}\right).
    $$

    By the delta method the quantile $\hat Q(u) = -\hat\alpha\,g(1-u;\hat k)$ is $AN$ with variance
    $\frac{\alpha^2(1-k)}{n}\{(1-k)[g'(1-u;k)]^2 + 2g(1-u;k)g'(1-u;k)+2[g(1-u;k)]^2\}$, where
    $g'(z;\lambda) = [-g(z;\lambda)+z^\lambda\ln z]/\lambda$; and for $k>0$ the upper endpoint
    $\hat Q(1)=\hat\alpha/\hat k$ has variance $\alpha^2(1-k)^2(1-2k)/(nk^4)$.
    Plug in the MLE and use $\hat\theta \pm z_{a/2}\sqrt{\widehat{\mathrm{var}}}$.

    In the application: the testing machine needs an **upper** threshold above every fibre's strength, so
    one wants an upper confidence bound for $Q(1)$.
    """)


@app.cell
def _(norm, np):
    def gpd_cov(k, alpha, n_):
        """Asymptotic covariance of (k_hat, alpha_hat), valid for k < 1/2."""
        return np.array([[(1 - k) ** 2, alpha * (1 - k)],
                         [alpha * (1 - k), 2 * alpha**2 * (1 - k)]]) / n_

    def g_boxcox(z, lam):
        return np.log(z) if abs(lam) < 1e-12 else (z**lam - 1) / lam

    def g_boxcox_prime(z, lam):
        """d g(z; lambda) / d lambda."""
        if abs(lam) < 1e-12:
            return 0.5 * np.log(z) ** 2
        return (-g_boxcox(z, lam) + z**lam * np.log(z)) / lam

    def gpd_quantile(u, k, alpha):
        """Q(u) = -alpha g(1-u; k)."""
        return -alpha * g_boxcox(1 - u, k)

    def quantile_se(u, k, alpha, n_):
        """Standard error of Q_hat(u) (Section 1)."""
        g, gp = g_boxcox(1 - u, k), g_boxcox_prime(1 - u, k)
        return np.sqrt(alpha**2 * (1 - k) / n_ * ((1 - k) * gp**2 + 2 * g * gp + 2 * g**2))

    def z(level):
        return norm.ppf(1 - (1 - level) / 2)

    return g_boxcox, gpd_cov, gpd_quantile, quantile_se, z


@app.cell
def _(mo):
    ci_level = mo.ui.slider(0.80, 0.99, step=0.01, value=0.95, label="confidence level", show_value=True)
    ci_level
    return (ci_level,)


@app.cell
def _(X, ci_level, fit_ex, gpd_cov, mo, n, norm, np, pd, z):
    kh, ah = fit_ex["k"], fit_ex["alpha"]
    V = gpd_cov(kh, ah, n)
    se_k, se_a = np.sqrt(np.diag(V))
    Q1 = ah / kh
    se_Q1 = np.sqrt(ah**2 * (1 - kh) ** 2 * (1 - 2 * kh) / (n * kh**4))
    zz = z(ci_level.value)
    upper_one_sided = Q1 + norm.ppf(ci_level.value) * se_Q1
    ci_tbl = pd.DataFrame(
        [("k", kh, se_k, kh - zz * se_k, kh + zz * se_k),
         ("α", ah, se_a, ah - zz * se_a, ah + zz * se_a),
         ("Q(1) = α/k", Q1, se_Q1, Q1 - zz * se_Q1, Q1 + zz * se_Q1)],
        columns=["parameter", "MLE", "s.e.", "lower", "upper"],
    ).round(4)
    mo.vstack([
        ci_tbl,
        mo.md(
            f"""Point estimate of the endpoint: $\\hat Q(1) = {Q1:.6f}$ (paper 2.404804);
    one-sided {ci_level.value:.0%} **upper** bound $= {upper_one_sided:.6f}$ (paper, 95%: 9.099524).
    Largest observation: {X.max()}.

    With $n=15$ the intervals are very wide: the interval for $k$ contains 0 (exponential tail) and the
    endpoint is very uncertain — a single sample of 15 fibres says little about the tail."""
        ),
    ])


@app.cell
def _(C1, C2, INK, X, fit_ex, gpd_pdf, kde_epanechnikov, np, plt):
    grid_f2 = np.linspace(0, 1, 400)
    fig2, ax2 = plt.subplots(figsize=(6, 3))
    ax2.plot(grid_f2, kde_epanechnikov(grid_f2, X, 0.18), color=C1, label="KDE (Figure 1)")
    ax2.plot(grid_f2, gpd_pdf(grid_f2, fit_ex["k"], fit_ex["alpha"]), color=C2,
             label=fr"GPD MLE $\hat k$={fit_ex['k']:.3f}, $\hat\alpha$={fit_ex['alpha']:.3f}")
    ax2.plot(X, np.zeros_like(X), "o", mfc="none", mec=INK, ms=8)
    ax2.set_xlabel("x")
    ax2.set_ylabel("estimated f(x)")
    ax2.set_title("Figure 2 (reproduced)")
    ax2.legend()
    fig2
    return (fig2,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Simulation study

    Since the method is easy to implement, the paper is illustrated here on simulated data. We draw
    $X_1,\dots,X_n$ i.i.d. GPD$(k,\alpha=1)$ (the estimator of $k$ is scale-invariant, so $\alpha=1$ loses nothing)
    using the quantile function $X = -\alpha\,g(U;k)$, $U\sim\mathcal U(0,1)$, and for each sample record:

    * the **status** returned by the algorithm (MLE found / boundary $k=1$ / **MLE does not exist**);
    * $\hat k$, and whether the asymptotic CI for $k$ covers the true value;
    * whether a generic optimiser (`scipy.stats.genpareto.fit`) reaches the same likelihood.

    Hosking & Wallis (1987) observed that for $k>0$ and $n<25$ the MLE often does not exist — let's check.
    """)


@app.cell
def _(mo):
    k_true = mo.ui.slider(-0.5, 0.6, step=0.05, value=0.2, label="true $k$", show_value=True)
    reps = mo.ui.slider(100, 1000, step=100, value=300, label="replications per n", show_value=True)
    sim_button = mo.ui.run_button(label="Run simulation")
    mo.hstack([k_true, reps, sim_button], justify="start")
    return k_true, reps, sim_button


@app.cell
def _(
    g_boxcox,
    genpareto,
    gpd_cov,
    gpd_loglik,
    grimshaw_mle,
    k_true,
    mo,
    np,
    pd,
    reps,
    sim_button,
    z,
):
    is_script = mo.app_meta().mode == "script"
    mo.stop(not (sim_button.value or is_script), mo.md("*Press **Run simulation**.*"))

    n_list = [10, 15, 25, 50, 100, 200]
    rng = np.random.default_rng(2026)
    rows = []
    for n_sim in n_list:
        for _ in mo.status.progress_bar(range(reps.value), title=f"n = {n_sim}"):
            xs = -1.0 * np.array([g_boxcox(u_, k_true.value) for u_ in rng.uniform(size=n_sim)])
            fit = grimshaw_mle(xs)
            c_s, _l, a_s = genpareto.fit(xs, floc=0)
            covered = np.nan
            if fit["status"] == "local max":
                se = np.sqrt(gpd_cov(fit["k"], fit["alpha"], n_sim)[0, 0])
                covered = abs(fit["k"] - k_true.value) <= z(0.95) * se
            rows.append(dict(n=n_sim, status=fit["status"], k_hat=fit["k"], covered=covered,
                             L_ours=gpd_loglik(fit["k"], fit["alpha"], xs) if fit["status"] != "no MLE" else np.nan,
                             L_scipy=gpd_loglik(-c_s, a_s, xs), k_scipy=-c_s))
    sim = pd.DataFrame(rows)
    return n_list, sim


@app.cell
def _(C1, C2, C3, MUTED, k_true, n_list, np, plt, sim):
    status_pct = (sim.groupby("n")["status"].value_counts(normalize=True).unstack(fill_value=0) * 100)
    ok = sim[sim.status == "local max"]
    stats = ok.groupby("n").agg(bias=("k_hat", lambda v: v.mean() - k_true.value),
                                rmse=("k_hat", lambda v: np.sqrt(np.mean((v - k_true.value) ** 2))),
                                coverage=("covered", "mean"))

    fig_sim, (s1, s2, s3) = plt.subplots(1, 3, figsize=(12, 3.5))
    for col, colr in [("local max", C1), ("boundary", C3), ("no MLE", C2)]:
        if col in status_pct:
            s1.plot(status_pct.index, status_pct[col], "o-", color=colr, label=col, ms=6)
    s1.set_xscale("log")
    s1.set_xticks(n_list, n_list)
    s1.set_ylabel("% of samples")
    s1.set_xlabel("n")
    s1.set_title(f"status of the MLE, k = {k_true.value:.2f}")
    s1.legend()

    s2.plot(stats.index, stats["rmse"], "o-", color=C1, label="RMSE of k̂")
    s2.plot(stats.index, stats["bias"], "o-", color=C2, label="bias of k̂")
    nn = np.array(n_list)
    if k_true.value < 0.5:
        s2.plot(nn, (1 - k_true.value) / np.sqrt(nn), color=MUTED, ls="--", lw=1.2, label="asympt. sd (1−k)/√n")
    s2.axhline(0, color=MUTED, lw=1)
    s2.set_xscale("log")
    s2.set_xticks(n_list, n_list)
    s2.set_xlabel("n")
    s2.set_title("accuracy (samples where the MLE exists)")
    s2.legend(fontsize=8)

    s3.plot(stats.index, stats["coverage"] * 100, "o-", color=C1)
    s3.axhline(95, color=MUTED, ls="--", lw=1.2)
    s3.set_xscale("log")
    s3.set_xticks(n_list, n_list)
    s3.set_ylim(50, 100)
    s3.set_xlabel("n")
    s3.set_ylabel("%")
    s3.set_title("coverage of the 95% asymptotic CI for k")
    fig_sim.tight_layout()
    fig_sim
    return fig_sim, status_pct


@app.cell
def _(mo, sim, status_pct):
    exists = sim[sim.status != "no MLE"]
    gap = (exists.L_scipy - exists.L_ours)
    no_mle = sim[sim.status == "no MLE"]
    mo.vstack([
        mo.md("**Status of the MLE (% of samples)**"),
        status_pct.round(1),
        mo.md(
            f"""**Agreement with a generic optimiser.** When our algorithm returns an MLE, scipy's likelihood
    is never higher by more than {gap.max():.1e} (it is lower in {(gap < -1e-4).mean():.1%} of the cases: the generic optimiser
    then got stuck). When our algorithm says the MLE does **not** exist ({len(no_mle)} samples), scipy still returns
    a number, with median $\\hat k$ = {no_mle.k_scipy.median() if len(no_mle) else float('nan'):.2f} — a silent failure that Grimshaw's
    algorithm detects."""
        ),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What to look for:** for $k>0$ and small $n$ the MLE frequently does not exist (the profile likelihood
    has no interior maximum: $h''(0)<0$ and no roots), exactly the Hosking–Wallis observation quoted in Section 2.
    For $k<0$ (heavy tails) it almost always exists. The RMSE follows the asymptotic $(1-k)/\sqrt n$ only from
    $n\approx 100$ on, $\hat k$ is biased upwards for small $n$, and the Wald interval under-covers badly
    (for $k=0.2$: ≈60–80% for $n\le 50$, still ≈89% at $n=200$; it reaches ≈93% only around $n=1000$).
    This matches Hosking & Wallis (1987): samples of several hundred are needed before the MLE shows its asymptotic efficiency.

    ## 8. Application: River Nidd peak flows

    `nidd.csv.d` contains the 154 flood peaks of the River Nidd (Yorkshire, UK) exceeding 65 m³/s over the
    35 years 1934–1969 (Davison & Smith 1990). These are already declustered peaks, so independence is a reasonable assumption.
    We now play the full peaks-over-threshold game with Grimshaw's estimator:

    1. choose a threshold $u \ge 65$ (mean residual life & parameter stability plots);
    2. fit the GPD to $Y-u$ with the Section 3 algorithm, with asymptotic CIs;
    3. check the fit (QQ plot, density);
    4. compute **return levels**: the flow exceeded on average once every $N$ years,
       $x_N = u + Q(1-1/(\lambda N))$ with $\lambda$ = mean number of exceedances per year.
    """)


@app.cell
def _(mo, np):
    nidd = np.loadtxt(mo.notebook_dir() / "nidd.csv.d")
    n_years = 35
    return n_years, nidd


@app.cell
def _(C1, INK, MUTED, gpd_cov, grimshaw_mle, nidd, np, plt, z):
    # Mean residual life plot: for a GPD, E[Y-u | Y>u] is linear in u with slope -k/(1+k)
    u_mrl = np.linspace(65, 200, 120)
    mrl = np.array([(nidd[nidd > u] - u).mean() for u in u_mrl])
    mrl_se = np.array([(nidd[nidd > u] - u).std(ddof=1) / np.sqrt((nidd > u).sum()) for u in u_mrl])

    # Parameter stability: k_hat(u) and modified scale alpha_u + k u should be constant above a good threshold
    u_stab = np.arange(65, 141, 2.5)
    stab = []
    for u in u_stab:
        y = nidd[nidd > u] - u
        f = grimshaw_mle(y)
        V_u = gpd_cov(f["k"], f["alpha"], len(y))
        grad = np.array([u, 1.0])                       # d(alpha + k u)/d(k, alpha)
        stab.append((f["k"], np.sqrt(V_u[0, 0]), f["alpha"] + f["k"] * u, np.sqrt(grad @ V_u @ grad), len(y)))
    stab = np.array(stab)

    fig_thr, (t1, t2, t3) = plt.subplots(1, 3, figsize=(13, 3.6))
    t1.plot(u_mrl, mrl, color=C1)
    t1.fill_between(u_mrl, mrl - z(0.95) * mrl_se, mrl + z(0.95) * mrl_se, color=C1, alpha=0.15, lw=0)
    t1.set_xlabel("threshold u (m³/s)")
    t1.set_ylabel("mean excess")
    t1.set_title("mean residual life plot")
    for _ax, _j, _lab in [(t2, 0, "k̂(u)"), (t3, 2, "modified scale α̂ᵤ + k̂u")]:
        _ax.errorbar(u_stab, stab[:, _j], yerr=z(0.95) * stab[:, _j + 1], fmt="o", color=INK, ms=4,
                     ecolor=MUTED, elinewidth=1)
        _ax.set_xlabel("threshold u (m³/s)")
        _ax.set_title(_lab + " with 95% CI")
    t2.axhline(0, color=MUTED, lw=1, ls="--")
    fig_thr.tight_layout()
    fig_thr
    return (fig_thr,)


@app.cell
def _(mo):
    u_slider = mo.ui.slider(65, 140, step=2.5, value=110, label="threshold $u$ (m³/s)", show_value=True)
    u_slider
    return (u_slider,)


@app.cell
def _(
    genpareto,
    gpd_cov,
    gpd_loglik,
    grimshaw_mle,
    mo,
    n_years,
    nidd,
    np,
    pd,
    u_slider,
    z,
):
    u0 = u_slider.value
    y_u = np.sort(nidd[nidd > u0] - u0)
    n_u = len(y_u)
    lam = n_u / n_years
    fit_n = grimshaw_mle(y_u)
    V_n = gpd_cov(fit_n["k"], fit_n["alpha"], n_u)
    se_kn, se_an = np.sqrt(np.diag(V_n))
    c_n, _, a_n = genpareto.fit(y_u, floc=0)
    nidd_tbl = pd.DataFrame(
        [("k", fit_n["k"], se_kn, fit_n["k"] - z(0.95) * se_kn, fit_n["k"] + z(0.95) * se_kn, -c_n),
         ("α", fit_n["alpha"], se_an, fit_n["alpha"] - z(0.95) * se_an, fit_n["alpha"] + z(0.95) * se_an, a_n)],
        columns=["parameter", "MLE (Grimshaw)", "s.e.", "95% lower", "95% upper", "scipy fit"],
    ).round(4)
    mo.vstack([
        mo.md(
            f"""**u = {u0} m³/s:** {n_u} exceedances, λ = {lam:.2f} per year; status `{fit_n['status']}`,
    roots of h found: {len(fit_n['cands'])}, $h''(0)$ = {fit_n['h2']:.1f};
    log-likelihood {gpd_loglik(fit_n['k'], fit_n['alpha'], y_u):.4f} (scipy: {gpd_loglik(-c_n, a_n, y_u):.4f})."""
        ),
        nidd_tbl,
        mo.md(
            ("$\\hat k<0$: a **heavy tail** (no upper bound for flood peaks)." if fit_n["k"] < 0 else
             f"$\\hat k>0$: a **bounded tail**, estimated upper endpoint $u+\\hat\\alpha/\\hat k$ = {u0 + fit_n['alpha'] / fit_n['k']:.0f} m³/s.")
            + r""" The answer depends on the threshold: the stability plot shows $\hat k(u)\approx-0.3$ to $-0.45$ for
    $u<90$ (heavy tail, driven by the many moderate peaks) but $\hat k(u)$ between 0 and 0.25 for $u\ge 100$, so the GPD
    approximation only seems to hold above $u\approx 100$. There the CI for $k$ includes 0: with 30–40 exceedances
    the tail shape is hard to pin down.
    This threshold sensitivity is a known feature of the Nidd data (Davison & Smith 1990)."""
        ),
    ])
    return fit_n, lam, n_u, u0, y_u


@app.cell
def _(
    C1,
    C2,
    INK,
    MUTED,
    fit_n,
    gpd_pdf,
    gpd_quantile,
    lam,
    n_u,
    np,
    plt,
    quantile_se,
    u0,
    y_u,
    z,
):
    kN, aN = fit_n["k"], fit_n["alpha"]
    fig_n, (q1, q2, q3) = plt.subplots(1, 3, figsize=(13, 3.8))

    # QQ plot
    pp = (np.arange(1, n_u + 1) - 0.5) / n_u
    model_q = u0 + gpd_quantile(pp, kN, aN)
    q1.plot(model_q, u0 + y_u, "o", color=INK, ms=4)
    lim = [u0, max(model_q.max(), y_u.max() + u0) * 1.05]
    q1.plot(lim, lim, color=MUTED, lw=1)
    q1.set_xlabel("GPD quantile (m³/s)")
    q1.set_ylabel("observed (m³/s)")
    q1.set_title("QQ plot")

    # density
    yy = np.linspace(1e-3, y_u.max() * 1.05, 400)
    q2.hist(u0 + y_u, bins=20, density=True, color=C1, alpha=0.35, edgecolor="white")
    q2.plot(u0 + yy, gpd_pdf(yy, kN, aN), color=C2)
    q2.set_xlabel("flow (m³/s)")
    q2.set_title("histogram of peaks > u and fitted GPD")

    # return levels x_N = u + Q(1 - 1/(lam N))
    N = np.geomspace(1, 1000, 200)
    N = N[1 / (lam * N) < 1]
    pN = 1 - 1 / (lam * N)
    xN = u0 + gpd_quantile(pN, kN, aN)
    seN = np.array([quantile_se(p, kN, aN, n_u) for p in pN])
    q3.plot(N, xN, color=C2, label="MLE")
    q3.fill_between(N, xN - z(0.95) * seN, xN + z(0.95) * seN, color=C2, alpha=0.15, lw=0, label="95% CI (delta method)")
    emp_N = 1 / (lam * (1 - pp))
    q3.plot(emp_N, u0 + y_u, "o", color=INK, ms=4, label="observed")
    q3.set_ylim(0, 2 * max(xN.max(), u0 + y_u.max()))
    q3.set_xscale("log")
    q3.set_xlabel("return period N (years)")
    q3.set_ylabel("return level (m³/s)")
    q3.set_title("return level plot")
    q3.legend(fontsize=8)
    fig_n.tight_layout()

    rl = {N_: (u0 + gpd_quantile(1 - 1 / (lam * N_), kN, aN), quantile_se(1 - 1 / (lam * N_), kN, aN, n_u))
          for N_ in (10, 50, 100)}
    fig_n
    return fig_n, rl


@app.cell
def _(mo, n_years, rl, z):
    mo.md(
        "| return period | return level (m³/s) | 95% CI |\n|---|---|---|\n"
        + "\n".join(f"| {N_} years | {v:.1f} | [{v - z(0.95) * s:.1f}, {v + z(0.95) * s:.1f}] |" for N_, (v, s) in rl.items())
        + f"\n\nThe 100-year level is an extrapolation far beyond the {n_years} years of record — the CI makes that visible. "
        "(The CI ignores the uncertainty in λ, which is small compared to the tail-shape uncertainty.)"
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Takeaways and limitations

    **What the paper achieves**

    * The 2-D likelihood maximization is reduced to a **1-D root search** of $h(\theta)$, with $\hat k$ explicit given $\theta=k/\alpha$.
    * The theorem gives a **bracket** $(\theta_L,0)\cup(0,\theta_U)$ for all roots and the **parity** of their number from $h''(0)$,
      so a safeguarded Newton/bisection search cannot run away to the singularity $1/X_{(n)}$ or to the trivial root 0.
    * The algorithm also **diagnoses** when the MLE is on the boundary $k=1$ or **does not exist**, which a generic optimiser hides.

    **Limitations**

    * The parity results ("in practice 1+1 or 0/2 roots") are empirical — the algorithm can miss roots if there are more.
      A cheap safeguard is a dense grid scan of $h$ on the known bracket.
    * Asymptotic theory requires $k<1/2$; for $1/2<k\le 1$ the MLE is non-regular (Smith 1985), and for $k>1$ it does not exist.
    * For small samples (typical $n<25$ with $k>0$) the MLE often does not exist and Wald CIs under-cover; alternatives are
      PWM / method-of-moments (Hosking–Wallis 1987), profile-likelihood intervals or Bayesian estimators.
    * Peaks-over-threshold modelling still requires choosing $u$ and independent exceedances (declustering); the paper is about the
      estimation step only. Today, packages (`scipy`, R `evd`, `ismev`, `extRemes`) do this fit routinely —
      the paper's contribution is a reliable and transparent way to do it.
    """)



@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Figures for the slides

    The Beamer slides (`slides/`) use the figures of this notebook. The cell below builds the extra,
    slide-only figures: the step-by-step frames that the slides reveal with `\only<n>{...}` overlays.
    The export button (or running the notebook as a script, `python grimshaw_gpd_mle.py`) writes
    every figure as PDF to `slides/figs/`.
    """)
    return


@app.cell
def _(
    C1,
    C2,
    C3,
    CMAP,
    INK,
    MUTED,
    X,
    fit_ex,
    gpd_loglik,
    gpd_pdf,
    h,
    h_prime,
    k_hat,
    np,
    plt,
    profile_loglik,
):
    SLIDE_W = 6.4  # inches, about \textwidth of a 16:9 beamer frame
    slide_figs = {}

    # --- context: three tail regimes -------------------------------------------------
    _x = np.linspace(1e-4, 5, 500)
    _f, _a = plt.subplots(figsize=(3.4, 2.6))
    for _k, _c, _lab, _ls in [(-0.4, C1, "$k=-0.4$ heavy tail", "-"), (0.0, MUTED, "$k=0$ exponential", "--"),
                              (0.4, C2, r"$k=0.4$ endpoint $\alpha/k$", "-")]:
        _a.plot(_x, gpd_pdf(_x, _k, 1.0), color=_c, ls=_ls, label=_lab)
    _a.set_ylim(0, 1.25)
    _a.set_xlabel("exceedance $x$")
    _a.set_title(r"GPD densities, $\alpha=1$", fontsize=10)
    _a.legend(fontsize=8)
    _f.tight_layout()
    slide_figs["context_gpd"] = _f

    # --- 2-D log-likelihood surface ------------------------------------------------------
    KLIM, ALIM = (-1.2, 1.15), (0.005, 1.6)
    _kg = np.linspace(*KLIM, 300)
    _ag = np.linspace(*ALIM, 300)
    _K, _A = np.meshgrid(_kg, _ag)
    _L = gpd_loglik(_K, _A, X)
    _L = np.where(np.isfinite(_L), _L, np.nan)
    _levels = 5.71 - np.array([40, 20, 10, 6, 4, 2, 1, 0.5, 0])

    def surface(ax):
        ax.contourf(_K, _A, _L, levels=_levels, cmap=CMAP)
        ax.fill_betweenx(_ag, 1, KLIM[1], color="#e9e4de", zorder=0.5)
        ax.plot([0, KLIM[1]], [0, KLIM[1] * X.max()], color=MUTED, lw=1.2)
        ax.set_xlim(KLIM)
        ax.set_ylim(ALIM)
        ax.set_xlabel("shape $k$")
        ax.set_ylabel(r"scale $\alpha$")
        ax.grid(False)

    _f, _a = plt.subplots(figsize=(3.4, 2.9))
    surface(_a)
    _a.text(0.3, 0.08, r"$\alpha = kX_{(n)}$", color=INK, fontsize=9)
    _a.text(1.0, 1.45, " $k>1$", color=MUTED, fontsize=8)
    _a.set_title("log-likelihood, fibre data", fontsize=10)
    _f.tight_layout()
    slide_figs["loglik_2d"] = _f

    # --- dimension reduction: one frame per theta --------------------------------------
    th_hat = fit_ex["k"] / fit_ex["alpha"]  # theta of the MLE
    _th_r = np.concatenate([-np.geomspace(60, 1e-3, 200), np.geomspace(1e-3, 1 / X.max() - 1e-4, 300)])
    _k_r = np.array([k_hat(t, X) for t in _th_r])
    _tg = np.concatenate([np.linspace(-4.2, -1e-3, 300), np.linspace(1e-3, 1 / X.max() - 1e-6, 300)])
    _pl = np.array([profile_loglik(t, X) for t in _tg])
    for _i, _th in enumerate([-2.0, -0.4, 0.15, th_hat], start=1):
        _f, (_a1, _a2) = plt.subplots(1, 2, figsize=(SLIDE_W, 2.3))
        surface(_a1)
        _a1.plot(_k_r, _k_r / _th_r, color=C2, lw=1.8, label=r"best point of each line")
        _a1.plot(_kg, _kg / _th, color=C3, ls="--", lw=1.8, label=fr"line $k/\alpha={_th:.2f}$")
        _kk = k_hat(_th, X)
        _a1.plot(_kk, _kk / _th, "o", color=C3, ms=8, mec="white", mew=1.5)
        if _i == 4:
            _a1.plot(_kk, _kk / _th, "*", color=INK, ms=13, label="MLE")
        _a1.legend(fontsize=7, loc="upper left")
        _mask = _tg <= _th
        for _side in (_tg < 0, _tg > 0):
            _a2.plot(_tg[_mask & _side], _pl[_mask & _side], color=C2)
        _a2.plot(_th, profile_loglik(_th, X), "o", color=C3, ms=8, mec="white", mew=1.5)
        if _i == 4:
            _a2.plot(_th, profile_loglik(_th, X), "*", color=INK, ms=13)
        _a2.axvline(1 / X.max(), color=MUTED, lw=1, ls=":")
        _a2.set_xlim(-4.3, 1.35)
        _a2.set_ylim(1, 7)
        _a2.set_xlabel(r"$\theta = k/\alpha$")
        _a2.set_ylabel(r"profile $L(\theta)$")
        _f.tight_layout()
        slide_figs[f"reduction_{_i}"] = _f

    # --- the algorithm in action: Newton (negative side), theta_3, bisection, theta_4 ----
    _eps, _thL, _thU = 1e-6 / X.mean(), fit_ex["thL"], fit_ex["thU"]

    def newton_path(start, a, b):
        th_, path = start, [start]
        for _ in range(300):
            new = th_ - h(th_, X) / h_prime(th_, X)
            if not (a <= new <= b):
                new = (th_ + (a if new < a else b)) / 2
            path.append(new)
            if abs(new - th_) < _eps:
                break
            th_ = new
        return path

    neg_path = newton_path(_thL, _thL, -_eps)
    th3 = newton_path(_thU, _eps, _thU)[-1]
    _lo, _hi, brackets = _eps, th3, []
    for _ in range(60):
        brackets.append((_lo, _hi))
        _m = (_lo + _hi) / 2
        _lo, _hi = (_m, _hi) if np.sign(h(_m, X)) == -1.0 else (_lo, _m)
    th4 = (_lo + _hi) / 2
    _tneg = -np.geomspace(6000, 1e-4, 400)
    _tpos = np.linspace(1e-4, _thU - 2e-6, 800)
    _tz = np.linspace(1e-3, _thU - 1e-6, 1500)

    def algo_frame(stage):
        f, (a1, a2) = plt.subplots(1, 2, figsize=(SLIDE_W, 2.6))
        a1.plot(_tneg, [h(t, X) for t in _tneg], color=C2)
        a1.plot(_tpos, [h(t, X) for t in _tpos], color=C2)
        a1.set_xscale("symlog", linthresh=1)
        a1.set_ylim(-1.1, 0.35)
        a1.axhline(0, color=MUTED, lw=1)
        a1.axvline(_thL, color=C1, ls="--", lw=1.2)
        a1.text(_thL, -0.6, r" $\theta_L$", color=C1, fontsize=9)
        a1.set_xlabel(r"$\theta$ (symlog)")
        a1.set_ylabel(r"$h(\theta)$")
        a1.set_title("negative side", fontsize=10)
        a2.plot(_tz, [h(t, X) for t in _tz], color=C2)
        a2.set_xlim(0, 1.18)
        a2.set_ylim(-0.02, 0.1)
        a2.axhline(0, color=MUTED, lw=1)
        a2.set_xlabel(r"$\theta$")
        a2.set_title(r"positive side: $(0, 1/X_{(n)})$", fontsize=10)
        pts = neg_path[:8] if stage == 1 else neg_path
        a1.plot(pts, [h(t, X) for t in pts], "o", color=C1, ms=3.5)
        a1.plot(pts[-1], h(pts[-1], X), "o", color=C1, ms=8, mec="white", mew=1.5)
        if stage >= 2:
            a1.text(-2500, 0.07, r"reaches $-\varepsilon$: no zero for $\theta<0$", fontsize=8, color=INK)
        if stage >= 3:
            a2.plot(th3, 0, "o", color=C1, ms=8, mec="white", mew=1.5)
            a2.text(0.03, 0.088, r"$\theta_3\approx 1/X_{(n)}$: $h'<0$, local min, $k>1$", fontsize=8)
        if stage in (4, 5):
            lo_, hi_ = brackets[0 if stage == 4 else 3]
            a2.axvspan(lo_, hi_, color=C3, alpha=0.25, lw=0)
            a2.axvline((lo_ + hi_) / 2, color=C3, lw=1.3)
            a2.text(0.03, 0.066, "bisection on $(\\varepsilon, \\theta_3)$, step "
                    + ("1" if stage == 4 else "4"), fontsize=8)
        if stage == 6:
            k4 = k_hat(th4, X)
            a2.plot(th4, 0, "*", color=INK, ms=13)
            a2.text(0.03, 0.06, fr"$\theta_4={th4:.4f}$: $\hat k={k4:.4f}$, $\hat\alpha={k4 / th4:.4f}$",
                    fontsize=8)
        f.tight_layout()
        return f

    for _s in range(1, 7):
        slide_figs[f"algorithm_{_s}"] = algo_frame(_s)
    slide_figs["reduction_4"]
    return SLIDE_W, slide_figs


@app.cell
def _(mo):
    export_button = mo.ui.run_button(label="Export figures to slides/figs")
    export_button
    return (export_button,)


@app.cell
def _(
    SLIDE_W,
    export_button,
    fig2,
    fig_h,
    fig_n,
    fig_sim,
    fig_thr,
    mo,
    slide_figs,
):
    mo.stop(not (export_button.value or mo.app_meta().mode == "script"),
            mo.md("*Press the button to (re)write `slides/figs/`.*"))
    import textwrap

    from matplotlib.backends.backend_agg import FigureCanvasAgg

    out_dir = mo.notebook_dir() / "slides" / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # notebook figures: resize to slide size with wrapped titles and small legends, save, restore.
    # (name, figure, width, height, index of a single panel to keep or None for the whole figure)
    notebook_figs = [("h_theta", fig_h, 7.0, 3.3, 1), ("fig2_density", fig2, 4.0, 2.9, None),
                     ("simulation", fig_sim, SLIDE_W, 2.6, None), ("nidd_threshold", fig_thr, SLIDE_W, 2.5, None),
                     ("nidd_fit", fig_n, SLIDE_W, 2.5, None)]
    written = []
    for _name, _fig, _w, _height, _panel in notebook_figs:
        _size = _fig.get_size_inches().copy()
        _titles = [_ax.get_title() for _ax in _fig.axes]
        for _ax in _fig.axes:
            _ax.set_title(textwrap.fill(_ax.get_title(), 26), fontsize=9)
            if _ax.get_legend() is not None:
                for _t in _ax.get_legend().get_texts():
                    _t.set_fontsize(7)
        _fig.set_size_inches(_w, _height)
        _fig.tight_layout()
        _bbox = "tight"
        if _panel is not None:  # save only one panel of a multi-panel figure
            _r = FigureCanvasAgg(_fig).get_renderer()  # works in script and app mode
            _bbox = _fig.axes[_panel].get_tightbbox(_r).transformed(_fig.dpi_scale_trans.inverted()).padded(0.05)
        _fig.savefig(out_dir / f"{_name}.pdf", transparent=True, bbox_inches=_bbox)
        for _ax, _t in zip(_fig.axes, _titles):
            _ax.set_title(_t)
        _fig.set_size_inches(*_size)
        _fig.tight_layout()
        written.append(f"{_name}.pdf")
    for _name, _fig in slide_figs.items():
        _fig.savefig(out_dir / f"{_name}.pdf", transparent=True, bbox_inches="tight")
        written.append(f"{_name}.pdf")
    mo.md(f"Wrote {len(written)} figures to `{out_dir}`: " + ", ".join(written))
    return

if __name__ == "__main__":
    app.run()
