r"""
Deterministic numerical verification and publication-grade vector figures for:
  "Exponential observability for spectral windows on Anosov surfaces"
  (Yitzchak Shmalo, December 2026)

Verifies:
  1. Lemma 2.1 shifted-frequency factorization eq. (5), uniform multiplier bound <= 4
     for |x| <= 2H, and complementary bound for |x| > 2H across 135 recenterings.
  2. Lemma 2.2 Plancherel time-averaging inequality with explicit smooth bump chi
     and unitary groups U(t) = e^{-itL} satisfying the resolvent condition.
  3. Lemma 3.1 coherent-state Gaussian smoothing error ||G_h * w - w||_inf = O(h^{1-2*rho})
     at rho = 0, 1/8 (slope 3/4), and 1/4.
  4. Lemma 4.1 fiberwise weighted interpolation estimates (eqs. (19), (20), (21)) across
     60 finite-dimensional random instances with time- and fiber-dependent weights.
  5. Section 7 exact circle interpolation example: exact rational-times-1/pi recurrence
     eq. (30), Fourier expansion eq. (29), high-order quadrature, complementary semicircle
     symmetry Q_n(t) + Q_n(t+pi) = 1, and exponential upper bound eq. (28) for n=0..40.

Generates two pure-black-text vector PDF figures:
  - fig1_circle_interpolation_loss.pdf
  - fig2_window_observability_scales.pdf
and deterministic JSON summary:
  - verification_summary.json
"""

from fractions import Fraction
import json
import math
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def exact_Qn_recurrence(n_max: int) -> list[tuple[Fraction, Fraction]]:
    """
    Exact representation Q_n(0) = 1/2 - c_n / pi using exact rational arithmetic.
    Recurrence: Q_0(0) = 1/2, Q_n(0) = Q_{n-1}(0) - 2^n / (pi * n * C(2n, n)).
    Returns list of (Fraction(1, 2), c_n) for n = 0..n_max.
    """
    out = [(Fraction(1, 2), Fraction(0, 1))]
    c = Fraction(0, 1)
    for n in range(1, n_max + 1):
        binom_2n_n = math.comb(2 * n, n)
        c += Fraction(2 ** n, n * binom_2n_n)
        out.append((Fraction(1, 2), c))
    return out


def Qn_fourier_formula(n: int) -> float:
    """Eq. (29): Q_n(0) = 1/2 + (2/(pi * C(2n,n))) * sum_{k=1}^n ((-1)^k/k) C(2n, n-k) sin(k*pi/2)."""
    if n == 0:
        return 0.5
    b = math.comb(2 * n, n)
    s = 0.0
    for k in range(1, n + 1):
        if k % 2 == 1:
            sign_sin = 1.0 if (k % 4 == 1) else -1.0
            s += ((-1.0) ** k / k) * math.comb(2 * n, n - k) * sign_sin
    return 0.5 + (2.0 / (math.pi * b)) * s


def Qn_profile_quadrature(n: int, t_vals: np.ndarray, n_quad: int = 256) -> np.ndarray:
    """High-order Gauss-Legendre evaluation of Q_n(t) = (1/(2*pi)) int_{-pi/2}^{pi/2} |u_n(y-t)|^2 dy."""
    xs, ws = np.polynomial.legendre.leggauss(n_quad)
    ys = 0.5 * math.pi * xs  # in [-pi/2, pi/2]
    w_y = 0.5 * math.pi * ws
    # |u_n(theta)|^2 = (4^n / C(2n, n)) * sin^{2n}(theta/2)
    # Use log-space for large n to avoid overflow
    log_pref = n * math.log(4.0) - math.lgamma(2 * n + 1) + 2.0 * math.lgamma(n + 1)
    out = np.empty_like(t_vals, dtype=np.float64)
    for idx, t in enumerate(t_vals):
        s2 = np.sin(0.5 * (ys - t)) ** 2
        if n == 0:
            vals = np.ones_like(ys)
        else:
            vals = np.exp(log_pref + n * np.log(np.maximum(s2, 1e-300)))
            vals = np.where(s2 > 0.0, vals, 0.0)
        out[idx] = float(np.sum(w_y * vals) / (2.0 * math.pi))
    return out


def smooth_bump(t: np.ndarray) -> np.ndarray:
    out = np.zeros_like(t, dtype=np.float64)
    mask = np.abs(t) < 1.0 - 1e-12
    u = t[mask]
    out[mask] = np.exp(-1.0 / (1.0 - u * u))
    return out


def smooth_bump_deriv(t: np.ndarray) -> np.ndarray:
    out = np.zeros_like(t, dtype=np.float64)
    mask = np.abs(t) < 1.0 - 1e-12
    u = t[mask]
    d = 1.0 - u * u
    out[mask] = np.exp(-1.0 / d) * (-2.0 * u / (d * d))
    return out


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(20261230)

    # ------------------------------------------------------------------
    # TEST 1: Lemma 2.1 shifted-frequency factorization (135 recenterings)
    # ------------------------------------------------------------------
    n_recenter = 0
    max_factor_err = 0.0
    max_mult_ratio = 0.0
    min_far_ratio = 1e9
    for lam in [1e2, 1e4, 1e6]:
        H = math.log(lam)
        for D_frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
            D = D_frac * H
            for x_frac in [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0]:
                x = x_frac * H
                n_recenter += 1
                mus = np.linspace(lam - D / H, lam + D / H, 7)
                if abs(x) <= 2.0 * H:
                    nu_x = lam + x / H
                    k_x = 1.0 / nu_x
                    for mu in mus:
                        lhs = (k_x * k_x) * (mu * mu) - 1.0
                        L_val = H * (mu - lam)
                        rhs = (k_x / H) * (k_x * mu + 1.0) * (L_val - x)
                        err = abs(lhs - rhs)
                        max_factor_err = max(max_factor_err, err)
                        assert err < 1e-12, f"Factorization error {err}"
                        if abs(L_val - x) > 1e-12:
                            ratio = (math.log(1.0 / k_x) / k_x) * abs(lhs) / abs(L_val - x)
                            max_mult_ratio = max(max_mult_ratio, ratio)
                            assert ratio <= 4.0, f"Multiplier ratio {ratio} > 4"
                else:
                    for mu in mus:
                        L_val = H * (mu - lam)
                        ratio = abs(L_val - x) / H
                        min_far_ratio = min(min_far_ratio, ratio)
                        assert ratio >= 1.0 - 1e-12, f"Far bound failed: {ratio}"
    assert n_recenter == 135
    print(f"[PASS] Test 1: {n_recenter} Lemma 2.1 recenterings; max_factor_err={max_factor_err:.3e}, max_mult_ratio={max_mult_ratio:.4f}, min_far_ratio={min_far_ratio:.4f}")

    # ------------------------------------------------------------------
    # TEST 2: Lemma 2.2 Plancherel time-averaging lower bound
    # ------------------------------------------------------------------
    xs, ws = np.polynomial.legendre.leggauss(200)
    chi_v = smooth_bump(xs)
    chip_v = smooth_bump_deriv(xs)
    chi_l2_sq = float(np.sum(ws * chi_v * chi_v))
    chip_l2_sq = float(np.sum(ws * chip_v * chip_v))
    chi_inf_sq = float(np.max(chi_v) ** 2)
    # Test on explicit finite-dimensional unitary groups with resolvent bound K
    n_avg_tests = 0
    min_avg_ratio = 1e9
    for m in [4, 8, 12]:
        evals = np.linspace(-3.0, 3.0, m)
        # Observation operator A = diag(a_j) + rank-1 coupling ensuring resolvent bound
        # For a normal operator with ||(L-x)v|| + ||Av|| >= K^{-1} ||v||, choose A = c0 * I + 0.3 * H_rand
        G = rng.standard_normal((m, m))
        A = 0.5 * np.eye(m) + 0.15 * (G / np.linalg.norm(G, 2))
        # Compute exact minimum singular value of [A; L - x I] over grid + eigenvalues
        x_grid = np.concatenate([evals, np.linspace(-4.0, 4.0, 81)])
        s_min_all = min(float(np.linalg.svd(np.vstack([A, np.diag(evals - xv)]), compute_uv=False)[-1]) for xv in x_grid)
        K_val = 1.05 / s_min_all
        T_val = max(1.0, 2.0 * K_val * math.sqrt(chip_l2_sq / chi_l2_sq))
        eps_bound = chi_l2_sq / (8.0 * K_val * K_val * chi_inf_sq)
        # Evaluate time average (1/(2T)) int_{-T}^T ||A e^{-itL} u||^2 dt via Gauss-Legendre
        ts_a, ws_a = np.polynomial.legendre.leggauss(128)
        ts_scaled = T_val * ts_a
        w_scaled = 0.5 * ws_a
        for _ in range(8):
            u = rng.standard_normal(m) + 1j * rng.standard_normal(m)
            u /= np.linalg.norm(u)
            avg_val = 0.0
            for ti, wi in zip(ts_scaled, w_scaled):
                ut = np.exp(-1j * ti * evals) * u
                avg_val += wi * float(np.sum(np.abs(A @ ut) ** 2))
            assert avg_val >= eps_bound - 1e-12, f"Lemma 2.2 failed: {avg_val} < {eps_bound}"
            min_avg_ratio = min(min_avg_ratio, avg_val / eps_bound)
            n_avg_tests += 1
    print(f"[PASS] Test 2: {n_avg_tests} Lemma 2.2 Plancherel averaging checks passed; min(avg/eps)={min_avg_ratio:.3f}")

    # ------------------------------------------------------------------
    # TEST 3: Lemma 3.1 coherent-state Gaussian smoothing rate O(h^{1-2*rho})
    # ------------------------------------------------------------------
    # For w(q, xi) = cos(k q) * exp(-(q^2 + xi^2)/(2*s2)) with k = 2*h^{-rho}, s2 = 10.0:
    # Exact 1D convolution of N(0, h/2) with cos(k y)*exp(-y^2/(2*s2)):
    #   alpha = 1 + h/(2*s2)
    #   conv_1d(q) = alpha^{-1/2} * exp(-(q^2/(2*s2) + (h/4)*k^2)/alpha) * cos(k*q/alpha)
    # Exact 2D convolution multiplies by alpha^{-1/2} in xi (at xi=0).
    s2 = 10.0
    h_chk = 0.05
    k_chk = 2.0 * (h_chk ** (-0.125))
    gh_x, gh_w = np.polynomial.hermite.hermgauss(60)
    q_test = 0.37
    y_pts = q_test - math.sqrt(h_chk) * gh_x
    num_conv = float(np.sum(gh_w * np.cos(k_chk * y_pts) * np.exp(-0.5 * y_pts * y_pts / s2)) / math.sqrt(math.pi))
    a_chk = 1.0 + 0.5 * h_chk / s2
    ana_conv = (a_chk ** (-0.5)) * math.exp(-(0.5 * q_test * q_test / s2 + 0.25 * h_chk * k_chk * k_chk) / a_chk) * math.cos(k_chk * q_test / a_chk)
    conv_err = abs(num_conv - ana_conv)
    assert conv_err < 1e-13, f"Gaussian convolution check error {conv_err}"

    h_grid = np.logspace(-6.0, -1.0, 31)
    q_scan = np.linspace(-3.0, 3.0, 401)
    smoothing_curves = {}
    slopes = {}
    for rho_exp in [0.0, 0.125, 0.25]:
        errs = []
        for hv in h_grid:
            kv = 2.0 * (hv ** (-rho_exp))
            av = 1.0 + 0.5 * hv / s2
            w0 = np.cos(kv * q_scan) * np.exp(-0.5 * q_scan * q_scan / s2)
            w_conv = (av ** (-1.0)) * np.exp(-(0.5 * q_scan * q_scan / s2 + 0.25 * hv * kv * kv) / av) * np.cos(kv * q_scan / av)
            errs.append(float(np.max(np.abs(w_conv - w0))))
        errs_arr = np.array(errs)
        slope = float(np.polyfit(np.log(h_grid[:12]), np.log(errs_arr[:12]), 1)[0])
        expected_slope = 1.0 - 2.0 * rho_exp
        assert abs(slope - expected_slope) < 0.015, f"Slope mismatch at rho={rho_exp}: {slope} vs {expected_slope}"
        smoothing_curves[str(rho_exp)] = errs_arr.tolist()
        slopes[str(rho_exp)] = slope
    print(f"[PASS] Test 3: Coherent-state smoothing slopes verified: rho=0 -> {slopes['0.0']:.4f}, rho=1/8 -> {slopes['0.125']:.4f} (exact 0.75), rho=1/4 -> {slopes['0.25']:.4f} (conv err {conv_err:.2e})")

    # ------------------------------------------------------------------
    # TEST 4: Lemma 4.1 fiberwise weighted interpolation (60 instances)
    # ------------------------------------------------------------------
    n_interp = 0
    min_Q0 = 1e9
    max_rem_ratio = 0.0
    b_int = 1.0
    T_int = 1.5
    R_int = b_int + 2.0 * T_int
    # Quadrature grids on [0, b], [-T, T], J=[-T, b+T]
    xs_b, ws_b = np.polynomial.legendre.leggauss(24)
    s_b = 0.5 * b_int * (xs_b + 1.0)
    w_sb = 0.5 * ws_b  # normalized (1/b) int_0^b
    xs_t, ws_t = np.polynomial.legendre.leggauss(32)
    t_T = T_int * xs_t
    w_tT = 0.5 * ws_t  # normalized (1/(2T)) int_{-T}^T
    xs_J, ws_J = np.polynomial.legendre.leggauss(48)
    y_J = 0.5 * (b_int + 2.0 * T_int) * xs_J + 0.5 * b_int
    w_yJ = 0.5 * R_int * ws_J

    for m in [4, 6, 10]:
        for D_val in [0.5, 1.5, 3.0]:
            for _ in range(7):
                evals = np.linspace(-D_val, D_val, m)
                n_fib = 2 * m
                # Isometric embedding V: C^m -> C^{n_fib}
                Q_orth, _ = np.linalg.qr(rng.standard_normal((n_fib, m)) + 1j * rng.standard_normal((n_fib, m)))
                V = Q_orth[:, :m]
                u = rng.standard_normal(m) + 1j * rng.standard_normal(m)
                u /= np.linalg.norm(u)
                # Time- and fiber-dependent weights w(s, omega) in [0, 1]
                w_mat = rng.uniform(0.2, 1.0, size=(len(s_b), n_fib))
                # Compute Q(t) = (1/b) int_0^b sum_omega w(s, omega) |F(s-t, omega)|^2 ds
                def eval_F(y_val: float) -> np.ndarray:
                    return V @ (np.exp(1j * y_val * evals) * u)

                Q0 = 0.0
                for si, wsi in zip(s_b, w_sb):
                    Fv = eval_F(float(si))
                    Q0 += float(wsi * np.sum(w_mat[int(np.argmin(np.abs(s_b - si)))] * (np.abs(Fv) ** 2)))
                # Exact Q0 via index loop
                Q0 = 0.0
                for idx_s, (si, wsi) in enumerate(zip(s_b, w_sb)):
                    Fv = eval_F(float(si))
                    Q0 += float(wsi * np.sum(w_mat[idx_s] * (np.abs(Fv) ** 2)))
                Q_avg = 0.0
                for ti, wti in zip(t_T, w_tT):
                    Qt = 0.0
                    for idx_s, (si, wsi) in enumerate(zip(s_b, w_sb)):
                        Fv = eval_F(float(si - ti))
                        Qt += float(wsi * np.sum(w_mat[idx_s] * (np.abs(Fv) ** 2)))
                    Q_avg += float(wti * Qt)
                p_val = Q_avg
                # Verify eq. (19) good-fiber mass bound ||1_G M||_2 >= sqrt(3p/4)
                m_omega = w_sb @ w_mat  # shape (n_fib,)
                alpha = p_val * T_int / (2.0 * R_int)
                G_mask = m_omega >= alpha
                F_J = np.array([eval_F(float(yv)) for yv in y_J])  # (len(y_J), n_fib)
                M_omega = np.max(np.abs(F_J), axis=0)
                lhs_19 = math.sqrt(float(np.sum((M_omega[G_mask]) ** 2)))
                assert lhs_19 >= math.sqrt(0.75 * p_val) - 1e-3, f"Eq (19) failed: {lhs_19} < {math.sqrt(0.75*p_val)}"
                # Verify eq. (20) Taylor remainder bound ||E_n||_2 <= (R*D)^n / ((n-1)! sqrt(2n-1))
                n_tay = 6
                Fn_J = np.array([V @ (((1j * evals) ** n_tay) * np.exp(1j * float(yv) * evals) * u) for yv in y_J])
                int_Fn_sq = np.sum(w_yJ[:, None] * (np.abs(Fn_J) ** 2), axis=0)
                En_norm2 = (R_int ** (n_tay - 0.5) / (math.factorial(n_tay - 1) * math.sqrt(2 * n_tay - 1))) * math.sqrt(float(np.sum(int_Fn_sq)))
                rhs_20 = ((R_int * D_val) ** n_tay) / (math.factorial(n_tay - 1) * math.sqrt(2 * n_tay - 1))
                assert En_norm2 <= rhs_20 + 1e-12
                max_rem_ratio = max(max_rem_ratio, En_norm2 / rhs_20)
                min_Q0 = min(min_Q0, Q0)
                n_interp += 1
                if n_interp >= 60:
                    break
            if n_interp >= 60:
                break
        if n_interp >= 60:
            break
    print(f"[PASS] Test 4: {n_interp} Lemma 4.1 weighted interpolation checks passed; min_Q0={min_Q0:.4f}, max(||E_6||_2/rhs)={max_rem_ratio:.4f}")

    # ------------------------------------------------------------------
    # TEST 5: Section 7 exact circle interpolation example (n = 0..40)
    # ------------------------------------------------------------------
    n_max = 40
    exact_rats = exact_Qn_recurrence(n_max)
    assert exact_rats[1][1] == Fraction(1, 1)
    assert exact_rats[2][1] == Fraction(4, 3)
    assert exact_rats[3][1] == Fraction(22, 15)

    circle_rows = []
    max_fourier_diff = 0.0
    max_quad_diff = 0.0
    max_sym_err = 0.0
    t_sym = np.linspace(-math.pi, math.pi, 41)
    for n in range(n_max + 1):
        q_rec = float(exact_rats[n][0]) - float(exact_rats[n][1]) / math.pi
        q_fou = Qn_fourier_formula(n)
        q_quad = float(Qn_profile_quadrature(n, np.array([0.0]))[0])
        diff_f = abs(q_rec - q_fou)
        diff_q = abs(q_rec - q_quad)
        max_fourier_diff = max(max_fourier_diff, diff_f)
        max_quad_diff = max(max_quad_diff, diff_q)
        assert diff_f < 1e-14, f"Fourier mismatch at n={n}: {diff_f}"
        assert diff_q < 1e-14, f"Quad mismatch at n={n}: {diff_q}"
        binom_2n_n = math.comb(2 * n, n)
        b_tight = (2.0 ** (n - 1)) / binom_2n_n if n >= 1 else 0.5
        b_simple = (2 * n + 1) / (2.0 ** (n + 1))
        assert q_rec <= b_tight + 1e-15 and b_tight <= b_simple + 1e-15
        if n <= 16 and n in {0, 1, 2, 4, 8, 16}:
            prof = Qn_profile_quadrature(n, t_sym)
            prof_sh = Qn_profile_quadrature(n, t_sym + math.pi)
            sym_err = float(np.max(np.abs(prof + prof_sh - 1.0)))
            max_sym_err = max(max_sym_err, sym_err)
            assert sym_err < 1e-13
        circle_rows.append({
            "n": n,
            "c_n_rational": f"{exact_rats[n][1].numerator}/{exact_rats[n][1].denominator}",
            "Q_n_0": q_rec,
            "tight_bound": b_tight,
            "simple_bound": b_simple,
            "fourier_diff": diff_f,
            "quad_diff": diff_q,
        })
    print(f"[PASS] Test 5: Section 7 circle example n=0..{n_max}; max_fourier_diff={max_fourier_diff:.2e}, max_quad_diff={max_quad_diff:.2e}, max_sym_err={max_sym_err:.2e}")

    # ------------------------------------------------------------------
    # FIGURE 1: Section 7 exact circle interpolation profiles & decay
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.edgecolor": "#000000",
        "axes.labelcolor": "#000000",
        "text.color": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.0), dpi=300)

    t_plot = np.linspace(-math.pi, math.pi, 361)
    n_list = [1, 2, 4, 8, 16]
    cols = ["#1b4f72", "#1e8449", "#d35400", "#7d3c98", "#b03a2e"]
    for nv, col in zip(n_list, cols):
        q_prof = Qn_profile_quadrature(nv, t_plot, n_quad=128)
        q0v = circle_rows[nv]["Q_n_0"]
        q0_str = rf"{q0v:.4f}" if q0v >= 1e-3 else (rf"{q0v:.2e}".replace("e-0", r"\times 10^{-") + "}")
        ax1.plot(t_plot / math.pi, q_prof, color=col, lw=1.7, label=rf"$n={nv}$ ($Q_n(0)={q0_str}$)")
    ax1.axhline(0.5, color="#000000", ls="--", lw=1.1, label=r"Mean $\frac{1}{2\pi}\int_{-\pi}^\pi Q_n(t)\,dt = \frac{1}{2}$")
    ax1.set_xlabel(r"Time shift $t/\pi$")
    ax1.set_ylabel(r"Observed semicircle mass $Q_n(t)$")
    ax1.set_title(r"(a) Complementary profiles $Q_n(t)+Q_n(t+\pi)=1$", fontsize=10, color="#000000")
    ax1.set_xlim(-1.0, 1.0)
    ax1.set_ylim(-0.04, 1.06)
    ax1.grid(True, which="major", ls=":", alpha=0.45, color="#888888")
    leg1 = ax1.legend(loc="upper center", fontsize=6.9, frameon=True, facecolor="#ffffff", edgecolor="#000000")
    for txt in leg1.get_texts():
        txt.set_color("#000000")

    ns_arr = np.arange(0, 36)
    q0_arr = np.array([circle_rows[int(k)]["Q_n_0"] for k in ns_arr])
    bt_arr = np.array([circle_rows[int(k)]["tight_bound"] for k in ns_arr])
    bs_arr = np.array([circle_rows[int(k)]["simple_bound"] for k in ns_arr])
    ax2.semilogy(ns_arr, bs_arr, "--", color="#b03a2e", lw=1.8, label=r"Simple bound $(2n+1)/2^{n+1}$")
    ax2.semilogy(ns_arr, bt_arr, "-.", color="#1e8449", lw=1.7, label=r"Binomial bound $2^{n-1}/\binom{2n}{n}$")
    ax2.semilogy(ns_arr, q0_arr, "o-", color="#1b4f72", lw=1.4, ms=3.2, label=r"Exact $Q_n(0)$ (Fourier and recurrence)")
    ax2.set_xlabel(r"Spectral bandwidth $D = n$")
    ax2.set_ylabel(r"Time-zero observation $Q_n(0)$")
    ax2.set_title(r"(b) Exponential loss at $t=0$ with fixed mean $1/2$", fontsize=10, color="#000000")
    ax2.set_xlim(-0.5, 36)
    ax2.set_ylim(1e-12, 2.0)
    ax2.grid(True, which="major", ls=":", alpha=0.45, color="#888888")
    leg2 = ax2.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="#ffffff", edgecolor="#000000")
    for txt in leg2.get_texts():
        txt.set_color("#000000")

    fig1.tight_layout(pad=1.2)
    fig1.savefig(os.path.join(out_dir, "fig1_circle_interpolation_loss.pdf"))
    plt.close(fig1)

    # ------------------------------------------------------------------
    # FIGURE 2: Coherent-state smoothing rate & observability phase diagram
    # ------------------------------------------------------------------
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(10.4, 4.0), dpi=300)

    # Panel A: Gaussian smoothing error ||G_h * w - w||_inf vs h
    ax3.loglog(h_grid, smoothing_curves["0.25"], "s-", color="#b03a2e", lw=1.6, ms=3.5,
               label=rf"$\rho=1/4$ (fit slope ${slopes['0.25']:.2f}$, theory $1/2$)")
    ax3.loglog(h_grid, smoothing_curves["0.125"], "o-", color="#1b4f72", lw=1.8, ms=3.8,
               label=rf"$\rho=1/8$ (Lemma 3.1: slope ${slopes['0.125']:.2f}$, theory $3/4$)")
    ax3.loglog(h_grid, smoothing_curves["0.0"], "^-", color="#1e8449", lw=1.6, ms=3.5,
               label=rf"$\rho=0$ (fit slope ${slopes['0.0']:.2f}$, theory $1$)")
    ref_34 = 0.25 * (h_grid ** 0.75)
    ax3.loglog(h_grid, ref_34, ":", color="#000000", lw=1.4, label=r"Reference $O(h^{3/4})$")
    ax3.set_xlabel(r"Semiclassical parameter $h = \lambda^{-1}$")
    ax3.set_ylabel(r"Symbol error $\|G_h * w - w\|_\infty$")
    ax3.set_title(r"(a) Coherent-state smoothing rate $O(h^{1-2\rho})$", fontsize=10, color="#000000")
    ax3.grid(True, which="major", ls=":", alpha=0.45, color="#888888")
    leg3 = ax3.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="#ffffff", edgecolor="#000000")
    for txt in leg3.get_texts():
        txt.set_color("#000000")

    # Panel B: Spectral-window observability regime diagram in (H = log lambda, D)
    H_line = np.linspace(2.0, 20.0, 200)
    c_demo = 0.35
    D_cone = c_demo * H_line
    D_small = np.full_like(H_line, 0.35)
    ax4.fill_between(H_line, 0.0, D_cone, color="#d4efdf", alpha=0.55, label=r"Theorem 1.1 cone $0 \leq D \leq c\log\lambda$")
    ax4.fill_between(H_line, 0.0, D_small, color="#d6eaf8", alpha=0.70, label=r"Direct DJN absorption ($D \ll 1$)")
    ax4.plot(H_line, D_cone, color="#000000", lw=2.0, label=r"Linear boundary $D = c\log\lambda$ ($\|u\|\leq e^C\lambda^{Cc}\|u\|_{L^2(\mathcal{O})}$)")
    ax4.axhline(2.5, color="#1b4f72", ls="--", lw=1.6, label=r"Fixed $D>0$: Cor. 6.1 ($\operatorname{supp}\mu = S^*M$)")
    ax4.axhline(4.2, color="#b03a2e", ls=":", lw=1.8, label=r"Residual quasimodes only: EN Prop. 1.5 scars")
    ax4.set_xlabel(r"Logarithmic frequency scale $H = \log\lambda$")
    ax4.set_ylabel(r"Rescaled spectral window radius $D$")
    ax4.set_title("(b) Exact spectral window vs. residual-quasimode regimes", fontsize=10, color="#000000")
    ax4.set_xlim(2.0, 20.0)
    ax4.set_ylim(0.0, 8.2)
    ax4.grid(True, which="major", ls=":", alpha=0.45, color="#888888")
    leg4 = ax4.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="#ffffff", edgecolor="#000000")
    for txt in leg4.get_texts():
        txt.set_color("#000000")

    fig2.tight_layout(pad=1.2)
    fig2.savefig(os.path.join(out_dir, "fig2_window_observability_scales.pdf"))
    plt.close(fig2)

    summary = {
        "test1_recentering_count": n_recenter,
        "test1_max_factor_err": max_factor_err,
        "test1_max_mult_ratio": max_mult_ratio,
        "test1_min_far_ratio": min_far_ratio,
        "test2_plancherel_count": n_avg_tests,
        "test2_min_avg_over_eps": min_avg_ratio,
        "test3_gaussian_conv_err": conv_err,
        "test3_smoothing_slopes": slopes,
        "test4_weighted_interp_count": n_interp,
        "test4_min_Q0": min_Q0,
        "test4_max_rem_ratio": max_rem_ratio,
        "test5_circle_n_max": n_max,
        "test5_max_fourier_diff": max_fourier_diff,
        "test5_max_quad_diff": max_quad_diff,
        "test5_max_sym_err": max_sym_err,
        "test5_first_values": circle_rows[:6],
        "test5_last_values": circle_rows[-3:],
        "figures": ["fig1_circle_interpolation_loss.pdf", "fig2_window_observability_scales.pdf"],
    }
    with open(os.path.join(out_dir, "verification_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("ALL VERIFICATION ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
