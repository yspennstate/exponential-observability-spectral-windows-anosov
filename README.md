# Exponential Observability for Spectral Windows on Anosov Surfaces

Companion verification code and reference logs for the paper:

**Exponential observability for spectral windows on Anosov surfaces**  
Yitzchak Shmalo (December 2026)

## Main Result

Let $(M, g)$ be a closed connected Riemannian surface with Anosov geodesic flow, nonnegative Laplace–Beltrami operator $\Delta \ge 0$, $B = \sqrt{\Delta}$, $H = \log\lambda$, and exact spectral subspace $\mathcal{E}_{\lambda,D} = \operatorname{Ran}\mathbf{1}_{[\lambda - D/H, \lambda + D/H]}(B)$. For any $a \in C_c^\infty(T^*M)$ with $a|_{S^*M} \not\equiv 0$, there exist constants $C, c > 0$ and $\lambda_0 > 1$ such that for all $\lambda \ge \lambda_0$, $0 \le D \le c\log\lambda$, and $u \in \mathcal{E}_{\lambda,D}$,
$$\|\operatorname{Op}_{1/\lambda}(a) u\|_{L^2(M)} \ge e^{-C(1+D)} \|u\|_{L^2(M)},$$
and correspondingly $\|u\|_{L^2(\mathcal{O})} \ge e^{-C(1+D)}\|u\|_{L^2(M)}$ for every nonempty open set $\mathcal{O} \subset M$. In particular, every semiclassical measure of normalized exact logarithmic modes $u_j \in \mathcal{E}_{\lambda_j, D}$ of fixed finite width $D \ge 0$ has full support $\operatorname{supp}\mu = S^*M$.

## Repository Contents

- `code/verify_and_plot.py` — Standalone deterministic Python script verifying:
  1. Lemma 2.1 shifted-frequency factorization and multiplier bounds across $135$ recenterings (maximum algebraic error $3.89\times 10^{-16}$).
  2. Lemma 2.2 Plancherel time-averaging lower bound with an explicit smooth compactly supported bump across $24$ unitary-group instances.
  3. Lemma 3.1 coherent-state Gaussian smoothing error $\|G_h * w - w\|_\infty = O(h^{1-2\rho})$ at $\rho \in \{0, 1/8, 1/4\}$ (fitted slope $0.7506$ at $\rho = 1/8$; Gauss–Hermite check error $1.67\times 10^{-16}$).
  4. Lemma 4.1 fiberwise weighted interpolation estimates across $60$ random finite-dimensional embeddings and time-/fiber-dependent weights.
  5. Section 7 exact circle interpolation model for $0 \le n \le 40$: exact rational-arithmetic recurrence vs. Fourier expansion (maximum discrepancy $3.89\times 10^{-16}$), Gauss–Legendre quadrature ($1.61\times 10^{-15}$), complementary semicircle symmetry ($1.53\times 10^{-14}$), and exponential upper bounds.
- `data/verification_summary.json` — Machine-readable deterministic verification output.
- `data/verified_refs_full.json` — Live Crossref, OpenAlex, and arXiv verification log for all cited references and forward-citation priority checks.

Running `code/verify_and_plot.py` deterministically reproduces both vector PDF figures (`fig1_circle_interpolation_loss.pdf`, `fig2_window_observability_scales.pdf`) and `verification_summary.json`.

## Reproduction

```bash
python3 code/verify_and_plot.py ./out
```

Requires Python 3.10+, `numpy`, and `matplotlib`.

## Math Brain Program

This work is part of the Math Brain research program:
- Method description: <https://github.com/yspennstate/math-brain-public>
- Brain framework: <https://github.com/yspennstate/brain-framework-public>
- Program overview paper: <https://doi.org/10.5281/zenodo.24156239>
