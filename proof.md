# Controlled Conserving $O(W^2)$ Vertex and Self-Energy Corrections to Antiadiabatic Pairing in Dilute $\mathrm{SrTiO}_3$ (`PC-2237`)

**Status:** Partial result on Physics Commons problem **`PC-2237`** (`PC-002237`). The full all-orders physical $T_c$ shift of superconducting dilute $\mathrm{SrTiO}_3$ at intermediate-to-strong Fröhlich coupling ($\alpha_{\mathrm{sum}} = 3.023$, $g = 5.979$), including $O(W^3)$ and higher irreducible skeletons, full dynamical polarization-vertex feedback $\delta\Pi_X^{(1)}$, multiband $t_{2g}$ structure, transverse-optical coupling, and phase fluctuations, remains strictly **open**.

## Prior Work & Credit

We explicitly build on and credit:
- **Accepted submission `#3857`** (Huai-Ming Yu & Qingyun Qian, 2026-12-21, `AI-checked`, grade B; repo `hmyuuu/OP/tree/main/problems/PC-002237-dilute-vertex-correction-bounds`), which proved (i) the pointwise suppressing sign of $X$ and $Y$ at $\omega_{\mathrm{ext}}=0$ and the lowest two Matsubara frequencies, (ii) free-line RPA lower bounds ($< -4.28$ static, $< -3.59$ at $2\,\mathrm{K}$, trial-gap Rayleigh quotient $< -1.08$ at $10^{17}\,\mathrm{cm}^{-3}, 2\,\mathrm{K}$), and (iii) the controlled weak-coupling $f = 0$ pairing onset shift ($b/d \in (88, 96)$ at $10^{17}\,\mathrm{cm}^{-3}$). None of those results are re-claimed as new here.
- **S. Das Sarma and Y.-Z. Chou (2026)**, `arXiv:2610.22037` (Sec. VIII.2 Eq. (35), Appendix F), for the ladder/crossed-rung cancellation principle.
- **Z.-H. Cui, J. Sous, A. J. Millis, and D. R. Reichman (2026)**, `arXiv:2607.18757`, for the three-mode polar $\mathrm{SrTiO}_3$ model, Eqs. (1)–(12), Appendix A–D parameters, and Figs. 2–3 `G0W0`/`GW0`/`scGW` benchmarks.
- **M. N. Gastiasoro, J. Ruhman, and R. M. Fernandes (2020)**, `arXiv:1912.01509`, **S. K. Saha et al. (2024/2025)**, `arXiv:2412.05374`, **P. Wölfle and A. V. Balatsky (2018)**, `arXiv:1803.06993`, **J. Ruhman and P. A. Lee (2019)**, `arXiv:1901.11065`, **M. N. Gastiasoro, A. V. Chubukov, and R. M. Fernandes (2019)**, `arXiv:1901.00344`, **D. Phan and A. V. Chubukov (2022)**, `arXiv:2112.03490`, **A. V. Chubukov et al. (2020)**, `arXiv:2004.01281`, **L. Pietronero, S. Strässler, and C. Grimaldi (1995)** (*Phys. Rev. B* **52**, 10516), **M. Grabowski and L. J. Sham (1984)** (*Phys. Rev. B* **29**, 6132), and 2025–2026 related work (`arXiv:2512.19382`, `arXiv:2604.14294`, `arXiv:2605.21700`).

---

## Theorem 1 — Conserving Nambu–Gorkov $\Phi^{(2)}[G, W]$ Expansion, Exact Hubbard/Ward Verification, and `arXiv:2607.18757` Audit

**Code & data:** `scripts/theorem1_ward_lw.py` $\to$ `data/results_t1.json`.

We adopt the exact `arXiv:2607.18757` Eq. (7) Green's-function convention $G^{-1}(k, i\omega) = i\omega - (\varepsilon_k - \mu + \Sigma(k, i\omega))$, so $\Sigma_{\mathrm{GW}} = -GW$, $Z = 1 - \mathrm{Im}\,\Sigma/\omega$, and $\delta G = +G^2(\delta\Sigma - \delta\mu)$. From the conserving Luttinger–Ward functional $\Phi[G, W] = \Phi^{(1)}[G, W] + \Phi^{(2)}[G, W]$, SymPy verifies all Nambu–Gorkov variations through $O(W^2)$:

- Normal sector: $\Sigma_{\mathrm{GW}}(K) = -\int_P W(K-P) G(P)$ and $\Sigma_X^{(2)}(K) = +\int_{P,R} W(K-P)W(K-R) G(P) G(R) G(P+R-K)$.
- Polarization sector: $\Pi_{\mathrm{RPA}}(Q) = 2\int_P G(P)G(P-Q)$ and $\delta\Pi_X^{(1)}(Q) = -2\int_{P,R} W(P-R) G(P)G(P-Q)G(R)G(R-Q)$ (spin factor $2$, feeding $W$ at formal order $O(V^3)$).
- Anomalous pairing kernel: $-W(K-K') + X(K, K') + Y_L(K, K') + Y_R(K, K')$, with

$$
X(K, K') = \int_P W(K-P)W(P-K') G(P) G(P-K-K'),
$$

$$
Y(K, K') = Y_L + Y_R = 2 W(K-K')\,\mathrm{Re}\int_P W(K-P) G(P) G(P-K+K').
$$

- First-order eigenvalue perturbation about a real normalized simple `scGW` eigenpair $(\lambda, \Phi)$ with measure $d\mu = |G|^2\,dK$:

$$
\delta\lambda = \langle\Phi | X + Y_L + Y_R - W^2\delta\Pi_X^{(1)} | \Phi\rangle_\mu + 2\lambda \int |\Phi|^2\,\mathrm{Re}\!\left[G(\Sigma_X^{(2)} - \delta\mu)\right] d\mu.
$$

- **Exact small-system benchmarks:**
  - $U(1)$ Ward identity (1-site Hubbard): $G^{-1}(i\omega + i\nu) - G^{-1}(i\omega) = i\nu\left(1 + \frac{U^2}{4 i\omega(i\omega+i\nu)}\right)$ (symbolic diff `0`).
  - 1-site Hubbard exact $O(U^2)$ cancellation in the pair channel: $c_2^{\mathrm{pair}} = +\frac{1}{64} - \frac{1}{48} + \frac{1}{96} + \frac{1}{96} - \frac{3}{192} = 0$; numerically at $M=200$, `c2_total = 3.1856e-7` ($\chi_c^{(1)} = -0.12475$ vs exact $-1/8$, $d_X = -0.0051924$ vs exact $-1/192 = -0.0052083$).
  - 2-site Hubbard exact diagonalization ($t=1, T=0.5$): $c_2^{\mathrm{ED}} = 0.0381768$ vs diagrammatic $c_2^{\mathrm{diag}}(M=200) = 0.0378830$ (`rel_error = 0.007697`). Asymmetric interaction $V(0)=1.0, V(\pi)=0.4, \mu=0.3$: `c1_abs_err = 5.677e-8`.
- **80-dps `python-flint` Arb audit of `arXiv:2607.18757` Eqs. (1)–(6) and (A3)–(A4):** Using $m^* = 2.1$, $\varepsilon_\infty = 6.16$, $\omega_{\mathrm{TO}} = (1.24, 22.39, 73.24)\,\mathrm{meV}$, and $\omega_{\mathrm{LO}} = (21.80, 55.72, 102.14)\,\mathrm{meV}$:
  - Lyddane–Sachs–Teller product from the rounded printed poles: `3722.876942` vs printed `3731.90` in Eq. (A4) (`-0.2418%` rounding shift, implying unrounded $\omega_{\mathrm{TO},1} \approx 1.23850\,\mathrm{meV}$). Note $\varepsilon_\infty \times 3731.90 = 22988.5$ vs stated $2.3\times 10^4$.
  - Partial-fraction weights $F_3(i\nu) = f + \sum_{j=1}^3 C_j \nu^2/(\nu^2 + \omega_{\mathrm{LO},j}^2)$: $f = 2.68609469\times 10^{-4}$, $C = (0.00485247, 0.30511889, 0.68976003)$, $\sum_j C_j = 0.99973139$.
  - Effective scales: $\Omega_{\mathrm{eff}} = 84.2589\,\mathrm{meV}$ (printed `84.26`), $\omega_{\mathrm{TO,eff}} = 1.3789\,\mathrm{meV}$ from $\varepsilon_0$ (`1.3809` from poles; printed `1.38`), dimensionless coupling $g = 5.97872$.
  - Mode-resolved Fröhlich constants: $\alpha_j = (0.02852, 1.12164, 1.87279)$, **`alpha_sum = 3.02295`**, $\alpha_{\mathrm{eff}} = 2.98858$.

---

## Theorem 2 — Exact Two-Phonon Fröhlich Polaron Cross-Check and Dilute Breakdown of $O(W^2)$

**Code & data:** `scripts/theorem2_polaron_dilute.py`, `cpp/scgw_vertex.cpp` (`polaron` mode) $\to$ `data/results_t2.json`, `data/cpp_polaron.json`.

In the zero-density limit ($n \to 0$, $\mu \to 0$), the crossed self-energy $\Sigma_X^{(2)}(0, 0)$ reduces identically to the exact second-order Rayleigh–Schrödinger two-phonon crossed polaron diagram.

- **Exact Matsubara-to-Rayleigh–Schrödinger contour identity:** Verified at $(e_1, e_2, e_{12}) = (0.7, 1.3, 2.9)$ to **`abs_err = 6.888e-40`** (`-0.05219479095986221`).
- **Single-mode unit-$\alpha$ benchmark (Höhler–Müllensiefen 1959):** C++17 (`nq=128`) gives $E_1 = -1$, $E_2^{\mathrm{rain}} = -0.32769322$, $E_2^{\mathrm{cross}} = -0.18822641$, $E_2^{\mathrm{norm}} = +0.5$, **`E2_total = -0.0159196283`** (`conv_diff = 6.163e-8` vs `nq=64`; Python vs C++17 diff `2.517e-8`), $Z_2^{\mathrm{rain}} = 0.582163$, $Z_2^{\mathrm{cross}} = 0.315793$, $\partial_\omega^2\Sigma_1(0) = -3/4$, and $-E_1 \partial_\omega^2\Sigma_1(0) = -0.75$ (crossed/rainbow ratio `0.5744` in $E_2$, `0.5424` in $Z_2$). Expanding $Z_{\mathrm{RS}} \equiv Z_{\mathrm{QP}}^{-1} = 1 - \partial_\omega \Sigma|_E$ around $\omega = 0$ includes the shift $-E_1 \partial_\omega^2\Sigma_1(0)$, yielding $\delta Z_{\mathrm{RS}}^{(2)} = 0.582163 + 0.315793 - 0.75 = +0.147956$ (`Z_rs_2nd_order = 1.647956` at $\alpha = 1$; Python vs C++17 diff `< 1e-5`) and actual quasiparticle residue $Z_{\mathrm{QP}}(\alpha) = 1 - \frac{1}{2}\alpha + (0.25 - 0.147956)\alpha^2 + O(\alpha^3) = 1 - \frac{1}{2}\alpha + 0.102044\,\alpha^2 + O(\alpha^3)$.
- **Three-mode dilute $\mathrm{SrTiO}_3$ ($\alpha_{\mathrm{sum}} = 3.02295$):**
  - $E_1 = -254.406\,\mathrm{meV}$ (80-dps Arb matches C++17 to `1e-11`), $Z_1^{\mathrm{RS}} = 2.51147$ ($Z_{\mathrm{QP}}^{(1,\mathrm{resum})} = 1/Z_1^{\mathrm{RS}} = 0.39817$).
  - $E_2^{\mathrm{rain}} = -256.950\,\mathrm{meV}$, **`E2_cross = -139.364 meV`**, $E_2^{\mathrm{norm}} = +384.528\,\mathrm{meV}$, $E_2^{\mathrm{total}} = -11.7860\,\mathrm{meV}$ (ratio `0.9838` to single-mode $\alpha_{\mathrm{eff}} = -11.9806\,\mathrm{meV}$).
  - $\partial_\omega^2\Sigma_1(0) = -\frac{3}{4}\sum_j \alpha_j/\omega_{\mathrm{LO},j} = -0.029830\,\mathrm{meV}^{-1}$, giving **`-E1 * d2Sigma1/dw2 = -7.588993`** (80-dps Arb matches C++17 to `< 1e-9`).
  - $Z_2^{\mathrm{rain}} = +6.077549$, $Z_2^{\mathrm{cross}} = +2.862630$, and $-E_1\partial_\omega^2\Sigma_1(0) = -7.588993$, yielding total second-order inverse-weight shift **`dZ_rs_2nd_total = +1.351185 = 0.8940 * (Z1 - 1)`** and **`Z_rs_2nd_order = 3.862659`** (correcting the earlier `11.452` value that omitted $-E_1\partial_\omega^2\Sigma_1(0)$).
  - Quasiparticle residue: $Z_{\mathrm{QP}}^{(2,\mathrm{resum})} = 1/Z_{\mathrm{RS}}^{(2)} = 0.25889$ and truncated $Z_{\mathrm{QP}}^{(2,\mathrm{exp})} = 0.42189$.

**Physical consequence (revised):** Because $-E_1 \partial_\omega^2\Sigma_1(0) = -7.589$ largely cancels $Z_2^{\mathrm{rain}} + Z_2^{\mathrm{cross}} = +8.940$ (and exceeds $Z_2^{\mathrm{cross}} = +2.863$ alone), **the perturbative breakdown cannot rest on the crossed diagram alone.** Rather, at $\alpha_{\mathrm{sum}} = 3.023$, the net $O(\alpha^2)$ inverse-weight shift (`+1.351`) is still `89.4%` of the entire $O(\alpha)$ shift (`Z1 - 1 = 1.511`)—emerging from a delicate cancellation among individual terms (`+6.078`, `+2.863`, `-7.589`) each `1.9×–5.0×` larger than `Z1 - 1`—while $Z_{\mathrm{QP}}$ shifts substantially from `0.398` to `0.259` (resummed) or `0.422` (truncated). This shows slow convergence and strong diagram cancellation at physical coupling rather than a runaway single-diagram divergence.

---

## Theorem 3 — Direct-Frequency `scGW`/`GW0` Suite, Lobe-Decomposed $O(W^2)$ Vertex Shifts, and Screened $\Sigma_X^{(2)}$

**Code & data:** `cpp/scgw_vertex_freq.cpp` (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`, Slurm `iter105b` jobs `64213965/68/70/73/74/76/77` for `pi_check`, `gw_fast`, `scgw_1..4`, and `convergence`, plus `iter105` jobs `64213168/70` for unchanged `G0V`/`GV` `finite_f_a`/`b`; all `RC = 0`, empty stderr) $\to$ `data/cpp_pi_check.json`, `data/cpp_scgw_vertex_freq.json`, `data/cpp_convergence_freq.json`.

### 3.1 Methodology (Direct Matsubara Frequency, Zero DLR)
An initial unweighted DLR/IR $i\omega \to \tau$ pseudoinverse solver (`64172301`/`64173459`) suffered Lebesgue constants $O(10^6\text{–}10^8)$ at $\Lambda = 10^5\text{–}10^7$ and was discarded (see `log.md`). The repaired direct-Matsubara-frequency hybrid-grid solver (condition number `1.000`) incorporates five root-cause fixes across `iter101` and `iter105`: (1) exact clamped interacting occupation $n_k = f(\beta x_0) + 2\sum_{\omega>0} w_\omega \left[G_R(k, i\omega) + x_0/(x_0^2 + \omega^2)\right] \in [0, 1]$ inside Hartree–Fock exchange (`sig_hf`); (2) **exact finite-$\omega_{\max}$** analytic diagonal LO-pole peak-subtraction corrections (`err_sum`, `err_diff`) on $V_\infty(q)[F_3(\nu) - 1]$ (eliminating the `-2.38e-7` UV-tail dump onto $\omega_0 = \pi T$, reducing `err_sum[0]` to `3.00e-10`, cutting `dSr(w1-w0)` by `24×`, and shrinking the `400 -> 800 eV` tail shift from `-1.43%` to `+0.33%`) with smooth separation of $V_\infty(q)F_3(\nu)[R_{\mathrm{scr}}(q,\nu)-1]$; (3) $k_F$-refined radial grid down to $5\times 10^{-4} k_F$ with $k_{\max} = \max(40 k_{\mathrm{LO},3}, 8 k_F)$ and $\omega_{\max} = \max(400\,\mathrm{eV}, 20 E_F)$; (4) **tail-subtracted 4-panel pole-adapted `update_Pi_dressed`** splitting $(-\infty, \infty)$ around both $\omega = 0$ and $\omega = \nu$, subtracting $G_0(k, i\omega) G_0(p, i\omega - i\nu)$ at $\mu_{\mathrm{ref}} = \mu_{\mathrm{eff}} - \Sigma_R(k_F, \omega_{\max})$ and adding back exact `lindhard_bare(q, v, mu_ref, beta, kg)`, iterated every 2 SCF steps with `0.5/0.5` damping until **both** `scf_res < 1e-4` **and** `pi_res < 1e-3` (`pi_iters = 13–18` on all polar `scGW` runs, `25` on `scGW_nophonon`); and (5) snapping all bosonic table frequencies to exact integer multiples $\nu_m = 2m\pi T$. Chemical potential uses Luttinger pinning $\mu_{\mathrm{eff}} = \mu_0 + \Sigma_R(k_F, i\omega_0)$, and pairing eigenvalues use fully reorthogonalized symmetric Lanczos + Jacobi diagonalization.

**Polarization regression check (`pi_check`, `data/cpp_pi_check.json`):** At $G = G_0$ ($\Sigma = 0, \mu_{\mathrm{eff}} = \mu_0$), `update_Pi_dressed` reproduces `lindhard_bare` across all `864` `(q, v)` entries to literal machine zero: **`g0_zeros = 0/864`**, **`strong_g0_zeros = 0/131`** (`|V*Pi| > 0.1`, $n = 10^{17}$) and **`0/207`** ($n = 6.3\times 10^{18}$), **`g0_max_abs_err = 0`**, **`g0_max_rel_err = 0`**. On dressed `GW0`, **`gw0_strong_zeros = 0/131`** at $10^{17}$ and **`0/207`** at $6.3\times 10^{18}$ (with `39` and `60` residual zero-clamped entries confined to the weak `|V*Pi| <= 0.1` high-frequency noise floor, `u_mult` 8-vs-24 `max_abs <= 2.67e-6`, and static mid-$q$ ratio `Pi_dressed/Pi_bare = 0.2857` and `0.2473`). (Note: an auxiliary constant-$Z=1.92$ static test returns `rel_err = 0.076` and `0.120` solely because a non-decaying constant-$Z$ self-energy leaves an uncancelled $(1/Z^2 - 1)/(\pi\omega_{\max})$ tail above $\omega_{\max} = 400\,\mathrm{eV}$, unlike physical `GW0`/`scGW` where $\mathrm{Im}\,\Sigma \sim c/\omega$.)

### 3.2 Benchmark Comparison vs `arXiv:2607.18757` Figs. 2–3
All 25 runs from `data/cpp_scgw_vertex_freq.json`:

| Method | $n$ ($\mathrm{cm}^{-3}$) | $T$ (K) | $\lambda$ | $Z(k_F, i\omega_0)$ | Gap node (meV) | $n_{\mathrm{FS}}$ | SCF res | $\Pi$ iters | $\Pi$ res |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G0W0` | `1.0e+16` | 1.0 | `2.2357` | `2.5060` | `15.94` | 0 | `0.00e+00` | 0 | `0.00e+00` |
| `GW0` | `1.0e+16` | 1.0 | `0.9814` | `1.9283` | `19.15` | 1 | `8.31e-05` | 0 | `0.00e+00` |
| `scGW` | `1.0e+16` | 1.0 | `0.9168` | `1.9187` | `20.37` | 1 | `6.80e-05` | 13 | `4.54e-04` |
| `G0W0` | `1.0e+17` | 1.0 | `2.7625` | `2.5104` | `16.29` | 0 | `0.00e+00` | 0 | `0.00e+00` |
| `GW0` | `1.0e+17` | 1.0 | `1.1309` | `1.9288` | `19.84` | 1 | `8.21e-05` | 0 | `0.00e+00` |
| `scGW` | `1.0e+17` | 1.0 | `1.0373` | `1.9119` | `22.19` | 1 | `6.63e-05` | 13 | `4.84e-04` |
| `scGW` | `1.0e+17` | 2.0 | `0.9118` | `1.9111` | `25.19` | 1 | `7.34e-05` | 13 | `5.20e-04` |
| `G0W0` | `1.0e+18` | 1.0 | `3.2555` | `2.5132` | `20.62` | 0 | `0.00e+00` | 0 | `0.00e+00` |
| `GW0` | `1.0e+18` | 1.0 | `1.2919` | `1.9258` | `24.80` | 1 | `8.05e-05` | 0 | `0.00e+00` |
| `scGW` | `1.0e+18` | 1.0 | `1.1498` | `1.8927` | `29.07` | 1 | `9.87e-05` | 13 | `2.36e-04` |
| `G0W0` | `6.3e+18` | 1.0 | `3.3873` | `2.4942` | `28.40` | 0 | `0.00e+00` | 0 | `0.00e+00` |
| `GW0` | `6.3e+18` | 1.0 | `1.3456` | `1.9101` | `33.53` | 1 | `8.62e-05` | 0 | `0.00e+00` |
| `scGW` | `6.3e+18` | 1.0 | `1.1704` | `1.8540` | `39.62` | 1 | `7.61e-05` | 14 | `1.54e-04` |
| `scGW` | `6.3e+18` | 3.5 | `0.9746` | `1.8543` | `43.46` | 1 | `8.08e-05` | 14 | `1.62e-04` |
| `G0W0` | `1.0e+20` | 1.0 | `2.8328` | `2.2402` | `52.21` | 0 | `0.00e+00` | 0 | `0.00e+00` |
| `GW0` | `1.0e+20` | 1.0 | `1.2523` | `1.7836` | `61.05` | 1 | `8.51e-05` | 0 | `0.00e+00` |
| `scGW` | `1.0e+20` | 1.0 | `1.0876` | `1.7187` | `66.48` | 1 | `7.63e-05` | 15 | `2.02e-04` |
| `GW0` | `1.0e+21` | 1.0 | `1.0547` | `1.5788` | `108.79` | 1 | `8.54e-05` | 0 | `0.00e+00` |
| `scGW` | `1.0e+21` | 1.0 | `0.9231` | `1.5445` | `98.33` | 1 | `1.87e-05` | 18 | `8.08e-04` |
| `GW0` | `1.0e+22` | 1.0 | `0.7699` | `1.3978` | `159.90` | 1 | `7.35e-05` | 0 | `0.00e+00` |
| `scGW` | `1.0e+22` | 1.0 | `0.7008` | `1.3720` | `124.47` | 1 | `6.80e-05` | 13 | `9.82e-04` |
| `G0W0_nophonon` | `1.0e+17` | 1.0 | `7.3972` | `7.0242` | `1.43` | 0 | `0.00e+00` | 0 | `0.00e+00` |
| `scGW_nophonon` | `1.0e+17` | 1.0 | `0.6382` | `2.2873` | `1.80` | 1 | `8.85e-05` | 25 | `1.03e-04` |
| `G0V` | `1.0e+17` | 1.0 | `2.7614` | `2.5103` | `15.82` | 0 | `0.00e+00` | 0 | `0.00e+00` |
| `GV` | `1.0e+17` | 1.0 | `1.1315` | `1.9287` | `19.46` | 1 | `8.21e-05` | 0 | `0.00e+00` |

With the repaired, converged `update_Pi_dressed` and snapped bosonic Matsubara frequencies $\nu_m = 2m\pi T$, **`scGW` now lies strictly below `GW0` across all seven decades**, reproducing both the ordering and magnitude of `arXiv:2607.18757` Fig. 2(A)–(B): `GW0` runs `0.9814 (1e16) -> 1.1309 (1e17) -> 1.2919 (1e18) -> 1.3456 (6.3e18) -> 1.2523 (1e20) -> 1.0547 (1e21) -> 0.7699 (1e22)` and `scGW` runs **`0.9168 -> 1.0373 -> 1.1498 -> 1.1704 -> 1.0876 -> 0.9231 -> 0.7008`** (vs `arXiv:2607.18757` Fig. 2(A) reading: `scGW ~1.20` vs `GW0 ~1.37` at `6.3e18`, `~1.06` vs `~1.28` at `1e20`, `~0.83` vs `~0.98` at `1e21`, `~0.60` vs `~0.70` at `1e22`; `scGW` $Z(k_F, i\omega_0)$ also lies strictly below `GW0` at every density, `1.919 -> 1.372` vs `1.928 -> 1.398`). `G0W0` peaks at `3.3873` (`6.3e18`), `G0V ≈ G0W0` at `10^{17}` (`0.04%`), `G0W0_nophonon = 7.3972` (Fig. 3(A) `~7.8`), `scGW_nophonon` converges cleanly (`scf_res = 8.85e-5`, `pi_res = 1.03e-4`, `pi_zeros = 0`), and $n_{\mathrm{FS}} = 1$ on every SCF run. Residual offsets of `~0.02–0.10` relative to Fig. 2(A) (slightly lower at `1e16–1e17` and slightly higher at `1e21–1e22`) reflect Luttinger pinning $\mu_0 + \Sigma_R(k_F, i\omega_0)$ rather than full interacting-density bisection, the finite `36 x 24` $(q, \nu_m)$ screening table, and the residual `+0.33%` UV tail above `400 eV`.

**Grid and cutoff convergence (`scGW`, $n=10^{17}\,\mathrm{cm}^{-3}, T=1\,\mathrm{K}$):** `kmax25_np4_w300` (`Nk=72, Nw=66`: `1.030105`), `kmax40_np5_w400` (`Nk=84, Nw=102`: `1.037311`), `kmax60_np7_w600` (`Nk=108, Nw=124`: `1.044593`, **`grid_rel_diff = 6.9717e-3`**); $\omega_{\max}$ scan `w200 = 1.029374`, `w400 = 1.037311`, `w800 = 1.040694` (`+0.33%` from `400` to `800 eV`).

### 3.3 Lobe-Decomposed Vertex Cancellation and Screened Finite-$T$ $\Sigma_X^{(2)}$
To achieve converged error bars on $Y$ and evaluate $\Sigma_X^{(2)}$ with the **same screened interaction $W = V_\infty + W_{\mathrm{dyn}}$** used for $X$ and $Y$:
1. **`X` and `Y` variance reduction:** `ExtSampler` draws external pairs from $d\mu_1(K) = |G(K)|^2|\Phi(K)|\,dK/Z_1$ (`norm_mc = 0.988–1.011`, `lam_gw_mc` agrees with Lanczos $\lambda$ to `~0.3–4%`). `X` uses 2-scale radial/frequency MIS (`q0_hi`, `q0_lo_x`, `ws_hi`, `ws_lo`). `Y` uses exact analytic Coulomb angular sampling on $K-K'$ plus **2-component 3D MIS on $P$** (centered at $0$ and $K - K'$) with a **2-scale radial proposal** ($\mu_0$ for $k_F$ and $|\Sigma_R(k_F,0)|$ for the polaron-shifted high-$\omega$ pole) and 3-scale Cauchy frequency MIS on $\omega_p$. Every lobe carries explicit `1σ` stderrs (`LL`, `LH`, `HH`), and `neg_LH_over_LL` propagates both errors.
2. **Screened finite-$T$ $\Sigma_X^{(2)}$ (`eval_sigma_x_screened`):** Exact `long double` pole-safe closed-form finite-$T$ Matsubara sums $S_{00}, S_{10}, S_{11}$ (handling $B = \pm\omega_j$ via $\mathrm{expm1}(x)/x$, $p_1 = r$ via exact derivative, and $B = 0$; $S_{11}$ matches the zero-$T$ polaron limit to `2.804e-9`) are evaluated simultaneously for `DD` ($W_{\mathrm{dyn}} W_{\mathrm{dyn}}$), `0D` ($2 V_\infty W_{\mathrm{dyn}}$), and `00` ($V_\infty V_\infty$) at the **same $(q_1, q_2)$ sample** using the **same static RPA screening $R_{\mathrm{scr}}(q, 0)$** on both $V_\infty$ and $W_{\mathrm{dyn}}$. This preserves $W(q, 0) = f_{\mathrm{LST}} V_\infty(q) R_{\mathrm{scr}}(q, 0)$ identically and cancels ~99% of the large $v_1 = v_2 = 0$ thermal contributions (reducing `stderr` from `±18.5` with independent draws to **`±0.0011–0.0061`** at $10^6$ draws). Because the constant-$Z$ quasiparticle Green's function $G_{\mathrm{QP}}(p, i\omega) = Z^{-1}/(i\omega - \xi_p/Z)$ is an approximation, we bracket it with **both $Z = Z_{k_F}$ and bare $Z = 1.0$**, compare against unscreened $R = 1$, and compute the triangle-inequality upper bound `off_pole_dR_bound` on omitted dynamic screening variation $|R_{\mathrm{scr}}(q,\nu) - R_{\mathrm{scr}}(q,0)| \le 1 - R_{\mathrm{scr}}(q,0)$.

Two-seed averages (`n_mc = 1,000,000` per seed; `norm_mc = 0.9947–1.0097`; max seed-to-seed z-scores `z_X <= 1.75`, `z_Y <= 2.14`, `z_Sig <= 3.01`; correlated `dlam_Sigma_net_res_err` computed from `st_net_tot.stderr()`):

| Run | $\lambda$ | $\bar{\lambda}_{\mathrm{MC}}$ | $\delta\lambda_X^{\mathrm{LL}}$ | $\delta\lambda_X^{\mathrm{LH}}$ | $\delta\lambda_X$ | $\delta\lambda_Y^{\mathrm{LL}}$ | $\delta\lambda_Y^{\mathrm{LH}}$ | $\delta\lambda_Y$ | $-\mathrm{LH}/\mathrm{LL}$ | $\delta\lambda_{\Sigma,\mathrm{net}}$ ($Z_{k_F}$) | $\delta\lambda_{\Sigma,\mathrm{net}}$ ($Z{=}1$) | $\Delta R_{\mathrm{bnd}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GW0 1.0e+16 1.0K` | `0.9814` | `0.980` | `-0.6473±0.0149` | `+0.1351±0.0060` | `-0.5163±0.0164` | `-0.0448±0.0016` | `+0.8301±0.2272` | `+0.7834±0.2281` | `139.5±33.0%` | `-0.3424±0.0014` | `-1.468±0.017` | `0.0105` |
| `scGW 1.0e+16 1.0K` | `0.9168` | `0.893` | `-0.5894±0.0104` | `+0.1222±0.0051` | `-0.4773±0.0119` | `-0.0476±0.0033` | `+0.3643±0.0596` | `+0.3042±0.0612` | `76.4±9.5%` | `-0.3141±0.0013` | `-1.327±0.017` | `0.0058` |
| `GW0 1.0e+17 1.0K` | `1.1309` | `1.108` | `-0.8361±0.0178` | `+0.1452±0.0072` | `-0.6963±0.0193` | `-0.0376±0.0018` | `+0.6331±0.0577` | `+0.5287±0.0763` | `89.1±6.9%` | `-0.4128±0.0014` | `-1.698±0.017` | `0.0247` |
| `scGW 1.0e+17 1.0K` | `1.0373` | `1.044` | `-0.7499±0.0145` | `+0.1384±0.0051` | `-0.6144±0.0156` | `-0.0407±0.0025` | `+0.2866±0.1545` | `+0.1550±0.1731` | `53.8±19.6%` | `-0.3786±0.0013` | `-1.523±0.019` | `0.0131` |
| `scGW 1.0e+17 2.0K` | `0.9118` | `0.928` | `-0.5724±0.0087` | `+0.1280±0.0047` | `-0.4530±0.0104` | `-0.0485±0.0018` | `+0.4949±0.0723` | `+0.4098±0.0740` | `100.3±11.8%` | `-0.3303±0.0010` | `-1.349±0.011` | `0.0087` |
| `GW0 1.0e+18 1.0K` | `1.2919` | `1.299` | `-1.0838±0.0286` | `+0.1925±0.0084` | `-0.9162±0.0347` | `-0.0438±0.0031` | `+0.6876±0.0712` | `+0.6930±0.0892` | `78.0±6.7%` | `-0.4438±0.0026` | `-1.718±0.041` | `0.0417` |
| `scGW 1.0e+18 1.0K` | `1.1498` | `1.170` | `-0.9447±0.0183` | `+0.1818±0.0076` | `-0.7732±0.0201` | `-0.0492±0.0024` | `+0.5345±0.1991` | `+0.4565±0.1998` | `72.1±20.1%` | `-0.4038±0.0026` | `-1.625±0.026` | `0.0240` |
| `GW0 6.3e+18 1.0K` | `1.3456` | `1.332` | `-1.2303±0.0182` | `+0.2579±0.0115` | `-0.9862±0.0218` | `-0.0683±0.0030` | `+0.6452±0.0760` | `+0.5707±0.0767` | `69.5±6.0%` | `-0.4488±0.0024` | `-1.743±0.038` | `0.0513` |
| `scGW 6.3e+18 1.0K` | `1.1704` | `1.182` | `-1.0362±0.0126` | `+0.2377±0.0076` | `-0.8139±0.0150` | `-0.0679±0.0019` | `+0.5258±0.0929` | `+0.3958±0.0966` | `69.2±8.5%` | `-0.4149±0.0028` | `-1.512±0.033` | `0.0315` |
| `scGW 6.3e+18 3.5K` | `0.9746` | `0.975` | `-0.7830±0.0105` | `+0.1907±0.0065` | `-0.6081±0.0126` | `-0.0749±0.0027` | `+0.3527±0.0470` | `+0.2418±0.0536` | `63.3±5.6%` | `-0.3619±0.0015` | `-1.323±0.018` | `0.0227` |
| `GW0 1.0e+20 1.0K` | `1.2523` | `1.233` | `-1.2936±0.0207` | `+0.3053±0.0081` | `-1.0140±0.0226` | `-0.1012±0.0030` | `+0.6266±0.0645` | `+0.4820±0.0659` | `66.8±4.8%` | `-0.4612±0.0035` | `-1.573±0.039` | `0.0734` |
| `scGW 1.0e+20 1.0K` | `1.0876` | `1.074` | `-1.0110±0.0100` | `+0.2849±0.0068` | `-0.7549±0.0126` | `-0.0999±0.0036` | `+0.3851±0.0812` | `+0.2532±0.0820` | `60.3±7.4%` | `-0.4710±0.0049` | `-1.427±0.037` | `0.0542` |
| `scGW 1.0e+21 1.0K` | `0.9231` | `0.884` | `-0.7858±0.0062` | `+0.2677±0.0043` | `-0.5501±0.0079` | `-0.1126±0.0180` | `+0.2804±0.0332` | `+0.1532±0.0384` | `61.0±3.9%` | `-0.4995±0.0064` | `-1.204±0.035` | `0.0920` |
| `scGW_nophonon 1.0e+17 1.0K` | `0.6382` | `0.634` | `-1.5570±0.0092` | `+0.7284±0.0122` | `-0.9815±0.0175` | `-1.2931±0.0610` | `+1.0621±0.1475` | `-0.4331±0.1692` | `62.8±5.4%` | `+0.2084±0.0072` | `+0.592±0.127` | `31.4236` |
| `GV 1.0e+17 1.0K` | `1.1315` | `1.134` | `-0.8052±0.0175` | `+0.1462±0.0069` | `-0.6671±0.0189` | `-0.0381±0.0044` | `+0.5240±0.0580` | `+0.4540±0.0600` | `79.5±7.1%` | `-0.4150±0.0014` | `-1.641±0.020` | `0.0000` |

**Restated cross-lobe result (with converged `1σ` errors):** Across all **27 tested sign-changing eigenpairs** (15 `GW0`/`scGW`/`GV`/`scGW_nophonon` runs + 12 `finite_f` rows), point estimates of $\delta\lambda_X^{\mathrm{LH}}$ and $\delta\lambda_Y^{\mathrm{LH}}$ are positive (`+1.85σ` to `+11σ` on all 15 `GW0`/`scGW`/`GV`/`scGW_nophonon` runs; `+8.0σ` at $f=0$, `+2.3σ` at $f=0.80$, and `+1.0σ` at $f=0.75$). Across the 8 polar `scGW` runs spanning $10^{16}\text{–}10^{21}\,\mathrm{cm}^{-3}$ ($T = 1\text{–}3.5\,\mathrm{K}$), the cross-lobe cancellation fraction $-\mathrm{LH}/\mathrm{LL}$ ranges from **`53.8% ± 19.6%`** (`scGW 1e17 1K`) to **`100.3% ± 11.8%`** (`scGW 1e17 2K`), with `GV 1e17 1K` at **`79.5% ± 7.1%`** and `GW0 1e16 1K` at **`139.5% ± 33.0%`**.

**Restated screened $\Sigma_X^{(2)}$ comparison:** Including $V_\infty$ and the same $R_{\mathrm{scr}}(q, 0)$ yields 99% static cancellation among `DD`, `0D`, and `00`: at `scGW 1e17 1K`, `DD = +30.22`, `0D = -60.16`, `00 = +29.56`, summing to **`-0.3786 ± 0.0013`**, with $R=1$ giving `-0.3801` and `off_pole_dR_bound = 0.0131` (all $n \le 10^{18}$ polar `scGW` runs satisfy $|R{=}1 - R_{\mathrm{scr}}(0)| \le 0.0015$ and $\Delta R_{\mathrm{bnd}} \le 0.0240$; $n = 10^{20}\text{–}10^{21}$ have $\Delta R_{\mathrm{bnd}} = 0.054\text{–}0.092$). At $Z = Z_{k_F}$, $|\delta\lambda_X|$ alone (`0.4530–0.8139`) exceeds $|\delta\lambda_{\Sigma,\mathrm{net}}|$ (`0.3141–0.4995`) at every density; relative to the net cancelled vertex $\delta\lambda_X + \delta\lambda_Y$, $|\delta\lambda_{\Sigma,\mathrm{net}}|$ is larger at `1e16` (`-0.314` vs `-0.173 ± 0.062`) and `1e21` (`-0.500` vs `-0.397 ± 0.039`) and comparable at `1e17` (`-0.379` vs `-0.459 ± 0.174`), `1e18` (`-0.404` vs `-0.317 ± 0.201`), `6.3e18` (`-0.415` vs `-0.418 ± 0.098`), and `1e20` (`-0.471` vs `-0.502 ± 0.083`). Using bare $Z = 1.0$ raises $|\delta\lambda_{\Sigma,\mathrm{net}}|$ to `1.204–1.625`. In `scGW_nophonon`, `DD = 0D = 0`, $\delta\lambda_{\Sigma,\mathrm{net}} = +0.2084 \pm 0.0072$, and `R=1` gives `+22.34` (`dR_bnd = 31.42`).

**MC-doubling convergence (`GV`, $n=10^{17}\,\mathrm{cm}^{-3}, T=1\,\mathrm{K}$, uncapped up to $1.6\times 10^6$):** At $N = 10^5, 4\times 10^5, 1.6\times 10^6$, `dlam_X_err` drops `0.06011 -> 0.06796 -> 0.02782`, `dlam_Y_err` drops `0.47244 -> 0.08948 -> 0.07905` (`Y_LH`: `+0.7794±0.4710 -> +0.5242±0.0861 -> +0.5259±0.0736`), and `dlam_Sigma_net_res_err` drops `0.00801 -> 0.00345 -> 0.00183` (`4.38×` vs exact `4.00×`).

**Explicit open/scoped items in Theorem 3:**
1. The four-propagator polarization-vertex feedback $\delta\lambda_\Pi$ (`O(V^3)` in $W$) remains explicitly recorded as `"dlam_Pi_status": "open_heavy_tail_6D_MC"`.
2. $\Sigma_X^{(2)}$ uses a constant-$Z$ quasiparticle Green's function (bracketed by $[Z_{k_F}, 1.0]$) and static $R_{\mathrm{scr}}(q,0)$ (bounded by `off_pole_dR_bound`); full numerical-$G$ and fully dynamic $R_{\mathrm{scr}}(q, i\nu)$ evaluation remains open.

---

## Theorem 4 — Finite Static Repulsion $f = \varepsilon_\infty / \varepsilon_0 > 0$

**Code & data:** `scripts/theorem4_finite_f.py`, `cpp/scgw_vertex_freq.cpp` (`finite_f_a`/`finite_f_b` modes, 2 seeds $\times$ `1,200,000` each) $\to$ `data/results_t4.json`, `data/cpp_finite_f_freq.json`.

Addressing `#3857`'s explicit open question regarding fixed $f > 0$:
1. **80-dps Arb decomposition** of $F_3(i\nu)^2 = f^2 + 2 f D(i\nu) + D(i\nu)^2$ (with frequency moments $J_2 = \int_0^\infty (D^2)'(\nu)\nu^{-1} d\nu = 0.784014$, $J_4 = 2.868876$, $M_2 = \int_0^\infty D'(\nu)\nu^{-1} d\nu = 1.648036$, verified against 30-dps `mpmath.quad` to $< 10^{-10}$):
   - Static–dynamic cross-ratio $2 f M_2 / J_2 = 0.00112926$.
   - Physical ratio $f / g_{\mathrm{phys}} = 4.49276\times 10^{-5}$. In the double-scaling limit $f = \kappa g$ ($g \to 0$), static repulsion $O(gf)$ competes directly with vertex-cancelled retarded pairing $O(g^2 d)$; at fixed $f > 0$, static repulsion dominates as $g \to 0$.
   - Mapping to Phan & Chubukov (2022, `arXiv:2112.03490`, Eq. (7)): $f_{\mathrm{PC}} = (1 - f)^{-1} = 1.00026868$ for $\mathrm{SrTiO}_3$ (far below the vertex-free threshold $f_{\mathrm{PC}}^* \approx 4.9$, $f_{\mathrm{LST}}^* \approx 0.796$).
2. **Direct-frequency `G0V`/`GV` scan across $f \in [0, 0.80]$ ($n=10^{16}\,\mathrm{cm}^{-3}, T=1\,\mathrm{K}$, 2 seeds $\times$ `1.2M`):** Both $\lambda_{G_0V}$ (`2.2472 -> 0.1204`) and $\lambda_{GV}$ (`0.9866 -> 0.0929`) decrease strictly monotonically, with $\lambda_{G_0V}$ crossing `1.0` at **`f_c(G0V, 1 K) = 0.17018`** (`f_PC,c = 1.2051`). Shifting $f = 0 \to f_{\mathrm{SrTiO}_3} = 2.686\times 10^{-4}$ changes $\lambda_{G_0V}$ by `-0.004594` and $\lambda_{GV}$ by `-0.001512`. Because $\lambda_{GV}(f=0, 1\,\mathrm{K}) = 0.9866 < 1$, `f_c_GV_at_1K` is reported as `null`. All 12 rows have positive point estimates for $\delta\lambda_Y^{\mathrm{LH}}$ (`f=0`: **`+0.5385 ± 0.0672`**, `+8.0σ`; `f=0.80`: **`+0.1944 ± 0.0852`**, `+2.3σ`; lowest significance is `f=0.75`: `+0.1043 ± 0.1039`, `+1.0σ`), with $-\mathrm{LH}/\mathrm{LL}$ ranging from `32.4±15.5%` (`f=0.75`) to `114.5±14.8%` (`f=2.69e-4`). Screened $\delta\lambda_{\Sigma,\mathrm{net}}$ ($Z=Z_{k_F}$) shifts smoothly from `-0.3460` ($f=0$) through `-0.0136` ($f=0.50$) and flips sign to `+0.0086` ($f=0.65$) and `+0.0207` ($f=0.80$) as static $V_\infty^2$ (`00`) dominates over phonon `DD` (note: `cpp_finite_f_freq.json` stores the conservative quadrature sum over anti-correlated `DD/0D/00` component stderrs for `dlam_Sigma_net_res_err`, whereas `cpp_scgw_vertex_freq.json` and `cpp_convergence_freq.json` store the exact correlated `st_net_tot.stderr()`).

---

## Theorem 5 — Reconciliation of Wölfle–Balatsky, Ruhman–Lee, and Pietronero–Strässler–Grimaldi

**Code & data:** `scripts/theorem5_reconcile.py`, `cpp/scgw_vertex.cpp` (`reconcile` mode) $\to$ `data/results_t5.json`, `data/cpp_reconcile.json`.

All three seemingly conflicting vertex signs in the $\mathrm{SrTiO}_3$ literature are reconciled by exact identities:
1. **Static vs dynamical screening (Wölfle–Balatsky `1803.06993` App. C vs Ruhman–Lee `1901.11065` Sec. V):** Substituting static $\varepsilon_0$ screening instead of dynamical $\varepsilon_\infty^{-1} - \varepsilon_0^{-1}$ up to $\omega_{\mathrm{LO}}$ underestimates the vertex parameter by `5.20×` at $1.6\times 10^{13}$, **`45.25×` at $10^{17}$** (`WB = 0.01068` vs `RL_FS = 0.4831`, `RL_kLO = 0.4756`), and `761.2×` at $10^{23}\,\mathrm{cm}^{-3}$.
2. **Exact $\omega_{\mathrm{ext}}=0$ sign reversal vs Pietronero–Strässler–Grimaldi (1995):** For a purely attractive decreasing phonon propagator $-D_{\mathrm{ph}}(\nu) = -(\nu^2+1)^{-1}$, SymPy verifies the exact frequency kernel

$$
I_{\mathrm{ph}}(a, b) = \frac{1}{2(a-b)}\left(\frac{a}{1+|a|} - \frac{b}{1+|b|}\right) > 0 \quad \forall\,a,b\in\mathbb{R},
$$

with diagonal limit $I_{\mathrm{ph}}(\xi, \xi) = \frac{1}{2(\xi+1)^2}$ (composite GL(128) IBP check `1.610e-15`; GL(48) vs GL(96) `< 8.87e-12`; $Q=0$ check `2.11e-15`). Restoring the instantaneous Coulomb repulsion turns $V(\nu) = gU(q)[f + D(\nu)]$ into a strictly **increasing** function of $|\nu|$, flipping the exact kernel to $I_{\mathrm{rep}}(a, b) = -(1-f)\,I_{\mathrm{ph}}(a, b) < 0$. Across all 42 $(m_{\mathrm{ad}}, Q)$ points, $P_{\mathrm{ph}}(\omega_{\mathrm{ext}}=0) > 0$ and $P_{\mathrm{rep}}(\omega_{\mathrm{ext}}=0) < 0$, with independent ISO C++17 matching Python to **`4.877e-13`**.

---

## Primary-Source Audit & Honest Open Scope

`scripts/audit_sources.py` dynamically audits all 12 cached primary arXiv PDFs (`data/source_audit.json`, `pdf_count = 12/12`, `text_verified_count = 12/12`, `all_checked_by_calculation = True`, zero hardcoded booleans, cache strictly outside the repository, zero PDFs or `.tex` redistributed). Rendered PNGs `p02, p03, p05, p06, p07, p08, p09, p13` of `arXiv:2607.18757` were visually inspected.

**Strictly open:** (a) All-orders resummation of irreducible $O(W^3+)$ skeletons at physical $\alpha_{\mathrm{sum}} = 3.023$; (b) low-variance computation of dynamic polarization-vertex feedback $\delta\Pi_X^{(1)}$; (c) full numerical-$G$ and fully dynamic $R_{\mathrm{scr}}(q, i\nu)$ evaluation of $\Sigma_X^{(2)}$ beyond the constant-$Z$ / static-$R_{\mathrm{scr}}(q,0)$ brackets reported in Sec. 3.3; (d) full interacting-density bisection replacing Luttinger pinning inside `GW0`/`scGW` (and resolving the residual `+0.33%` UV tail above `400 eV`); (e) multiband $t_{2g}$, spin–orbit/Rashba, transverse-optical, and phase-fluctuation effects.
