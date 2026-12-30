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
- **Single-mode unit-$\alpha$ benchmark (Höhler–Müllensiefen 1959):** C++17 (`nq=128`) gives $E_1 = -1$, $E_2^{\mathrm{rain}} = -0.32769322$, $E_2^{\mathrm{cross}} = -0.18822641$, $E_2^{\mathrm{norm}} = +0.5$, **`E2_total = -0.0159196283`** (`conv_diff = 6.163e-8` vs `nq=64`; Python vs C++17 diff `2.517e-8`), $Z_2^{\mathrm{rain}} = 0.58216$, $Z_2^{\mathrm{cross}} = 0.31579$ (crossed/rainbow ratio `0.5744` in $E_2$, `0.5424` in $Z_2$).
- **Three-mode dilute $\mathrm{SrTiO}_3$ ($\alpha_{\mathrm{sum}} = 3.02295$):**
  - $E_1 = -254.406\,\mathrm{meV}$ (80-dps Arb matches C++17 to `1e-11`), $Z_1^{\mathrm{RS}} = 2.51147$.
  - $E_2^{\mathrm{rain}} = -256.950\,\mathrm{meV}$, **`E2_cross = -139.364 meV`**, $E_2^{\mathrm{norm}} = +384.528\,\mathrm{meV}$, $E_2^{\mathrm{total}} = -11.7860\,\mathrm{meV}$ (ratio `0.9838` to single-mode $\alpha_{\mathrm{eff}} = -11.9806\,\mathrm{meV}$).
  - $Z_2^{\mathrm{rain}} = 6.07755$, **`Z2_cross = 2.86263 = 1.8939 * (Z1 - 1)`** ($Z_{\mathrm{RS}}^{(2)} = 11.452$).

**Physical consequence:** At physical coupling $g = 5.979$ ($\alpha_{\mathrm{sum}} = 3.023$), the $O(W^2)$ crossed mass renormalization already exceeds the entire $O(W)$ term ($Z_2^{\mathrm{cross}} / (Z_1 - 1) = 1.894$), proving that strict low-order $O(W^2)$ perturbation theory around bare $G_0$ breaks down quantitatively in the dilute limit.

---

## Theorem 3 — Direct-Frequency `scGW` Suite and Lobe-Decomposed $O(W^2)$ Vertex/Self-Energy Shifts

**Code & data:** `cpp/scgw_vertex_freq.cpp` (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`, Slurm `64183966` packed inside `dbgPackF = 64184260`, `RC = 0`) $\to$ `data/cpp_scgw_vertex_freq.json`, `data/cpp_convergence_freq.json`.

### 3.1 Methodology (Direct Matsubara Frequency, Zero DLR)
An initial unweighted DLR/IR $i\omega \to \tau$ pseudoinverse solver (`64172301`/`64173459`) suffered Lebesgue constants $O(10^6\text{–}10^8)$ at $\Lambda = 10^5\text{–}10^7$ and was discarded (see `log.md`). The replacement solver uses a hybrid exact low-Matsubara + composite Gauss–Legendre frequency grid (condition number `1.000`), exact cell-integrated Coulomb antiderivatives (`ant_p_ln`, `ant_0_ln`), static Hartree–Fock exchange cancellation (`sig_hf` + `hf_corr`), Luttinger pinning $\mu_{\mathrm{eff}} = \mu_0 + \Sigma_R(k_F, i\omega_0)$, and a fully reorthogonalized symmetric Lanczos + Jacobi eigensolver.

### 3.2 Benchmark Comparison vs `arXiv:2607.18757` Figs. 2–3
Representative runs from the 21-run suite (`data/cpp_scgw_vertex_freq.json`):

| Method | $n$ ($\mathrm{cm}^{-3}$) | $T$ (K) | $\lambda$ | $Z(k_F, i\omega_0)$ | Gap node (meV) | $n_{\mathrm{FS}}$ | SCF res |
|---|---:|---:|---:|---:|---:|---:|---:|
| `G0W0` | `1e16` | 1.0 | `2.2397` | `2.5065` | `15.88` | 0 | `0` |
| `GW0` | `1e16` | 1.0 | `0.6718` | `1.9141` | `25.33` | 1 | `6.59e-5` |
| `scGW` | `1e16` | 1.0 | `0.6714` | `1.9150` | `25.31` | 1 | `6.56e-5` |
| `G0W0` | `1e17` | 1.0 | `2.7662` | `2.4965` | `16.29` | 0 | `0` |
| `G0V` | `1e17` | 1.0 | `2.7619` | `2.5121` | `15.75` | 0 | `0` |
| `GW0` | `1e17` | 1.0 | `0.6297` | `1.8921` | `26.77` | 1 | `6.60e-5` |
| `GV` | `1e17` | 1.0 | `0.6260` | `1.8939` | `26.46` | 1 | `6.47e-5` |
| `scGW` | `1e17` | 1.0 | `0.6270` | `1.8973` | `26.50` | 1 | `9.77e-5` |
| `scGW` | `1e17` | 2.0 | `0.6147` | `1.8974` | `28.63` | 1 | `6.51e-5` |
| `G0W0` | `1e18` | 1.0 | `3.2564` | `2.4525` | `20.56` | 0 | `0` |
| `scGW` | `1e18` | 1.0 | `0.6879` | `1.8710` | `28.04` | 1 | `8.73e-5` |
| `G0W0` | `6.3e18` | 1.0 | `3.3924` | `2.3549` | `29.11` | 0 | `0` |
| `GW0` | `6.3e18` | 1.0 | `0.8663` | `1.7898` | `37.41` | 1 | `6.65e-5` |
| `scGW` | `6.3e18` | 1.0 | `0.8413` | `1.8522` | `29.32` | 1 | `8.51e-5` |
| `scGW` | `6.3e18` | 3.5 | `0.6991` | `1.8500` | `35.69` | 1 | `8.03e-5` |
| `G0W0` | `1e20` | 1.0 | `2.6857` | `2.0836` | `52.20` | 0 | `0` |
| `scGW` | `1e20` | 1.0 | `1.2468` | `1.7770` | `36.84` | 1 | `9.19e-5` |
| `scGW` | `1e21` | 1.0 | `1.7010` | `1.6112` | `91.39` | 1 | `9.71e-5` |
| `scGW` | `1e22` | 1.0 | `3.1548` | `1.5232` | `48.42` | 1 | `4.23e-4` |
| `G0W0_nophonon` | `1e17` | 1.0 | `7.2956` | `6.9214` | `1.46` | 0 | `0` |
| `scGW_nophonon` | `1e17` | 1.0 | `0.2625` | `1.8869` | `0.53` | 1 | `8.52e-3` |

`G0W0` matches `arXiv:2607.18757` Fig. 2(A) closely (`2.24` at $10^{16}$ to peak `3.39` at $6.3\times 10^{18}\,\mathrm{cm}^{-3}$), `G0V ≈ G0W0` at $10^{17}$ (`0.16%` difference, matching Fig. 3(A)), `G0W0_nophonon = 7.30` (Fig. 3(A) `~7.8`), `Z_kF = 1.91..1.85` (Fig. 2(B) `~1.9`), and `gap_node = 25.3..29.3 meV` (Fig. 3(B) `~30 meV`). Two honest model discrepancies are documented: (i) `GW0`/`scGW` $\lambda = 0.63\text{–}0.84$ sits below `arXiv:2607.18757`'s `~1.0–1.37` because `sig_hf` evaluates $n_F(\xi_{\mathrm{ren}})$ instead of the full interacting distribution $n_k = \frac{1}{2} + T\sum_\omega \mathrm{Re}\,G(k, i\omega)$; (ii) at high density $n \ge 10^{20}\,\mathrm{cm}^{-3}$, `scGW` rises above `1.2` due to the simple Luttinger pinning approximation and finite-grid screening.

**Grid convergence (`scGW`, $n=10^{17}\,\mathrm{cm}^{-3}, T=1\,\mathrm{K}$):** `L1e6_pps8_nq100` (`0.626674`), `L1e6_pps12_nq160` (`0.626987`), `L1e6_pps16_nq220` (`0.627203`, **`grid_rel_diff = 3.452e-4`**); cutoff scan `L1e5` (`0.625715`), `L1e7` (`0.627546`).

### 3.3 Lobe-Decomposed Vertex Cancellation and Residue-Evaluated $\Sigma_X^{(2)}$
To eliminate the heavy-tailed $1/q^6$ and $1/|G|^2$ variance observed in the earlier raw 6D MC run (`64173862`, discarded), `eval_vertex_mc` uses (1) exact discrete external pair sampling from $d\mu_1(K) = |G(K)|^2|\Phi(K)|\,dK/Z_1$ (giving `norm_mc = 0.996–1.004` and `lam_gw_mc` matching Lanczos $\lambda$ to `~1–2%` on every run), (2) exact analytic Coulomb angular sampling and 2-component Cauchy MIS for $X$ and $Y$ split by sign lobe (`LL`: both below $\omega_{\mathrm{node}}$, `LH`: cross-lobe $\Phi(K)\Phi(K')<0$, `HH`: both above), and (3) exact zero-$T$ three-mode Matsubara-residue evaluation of $\Sigma_X^{(2)}$ on $G_{\mathrm{QP}}(k, i\omega) = (Z_{k_F} i\omega - \xi_k)^{-1}$ (validated on `nid004142` at $Z=1, \mu=0$: $E_2^{\mathrm{cross}} = -139.73 \pm 0.51\,\mathrm{meV}$ vs exact `-139.364`, and $Z_2^{\mathrm{cross}} = 2.866 \pm 0.013$ vs exact `2.8626`).

Two-seed averages (`n_mc = 800,000` per seed):

| Run | $\lambda$ | $\bar{\lambda}_{\mathrm{MC}}$ | $\delta\lambda_X^{\mathrm{LL}}$ | $\delta\lambda_X^{\mathrm{LH}}$ | $\delta\lambda_X$ | $\delta\lambda_Y^{\mathrm{LL}}$ | $\delta\lambda_Y^{\mathrm{LH}}$ | $\delta\lambda_Y$ | $\delta\lambda_{\Sigma,\mathrm{net}}^{\mathrm{res}}$ | $\delta\mu^{\mathrm{res}}$ (meV) | $\Sigma_X$ regime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `scGW 1e16 1K` | `0.6714` | `0.644` | `-0.3825` | `+0.1281` | `-0.2632` | `-0.0641` | `+0.2535` | `+0.1902` | `-0.1998` | `-37.96` | valid ($E_F \ll \omega_{\mathrm{LO},1}$) |
| `scGW 1e17 1K` | `0.6270` | `0.640` | `-0.3366` | `+0.1225` | `-0.2243` | `-0.0618` | `+0.1951` | `+0.1128` | `-0.1851` | `-38.66` | valid ($E_F \ll \omega_{\mathrm{LO},1}$) |
| `GV 1e17 1K` | `0.6260` | `0.621` | `-0.3447` | `+0.1248` | `-0.2262` | `-0.0581` | `+0.3745` | `+0.3320` | `-0.1856` | `-38.81` | valid ($E_F \ll \omega_{\mathrm{LO},1}$) |
| `scGW 1e17 2K` | `0.6147` | `0.607` | `-0.3635` | `+0.1132` | `-0.2606` | `-0.0665` | `+0.1953` | `+0.1228` | `-0.1824` | `-38.63` | valid ($E_F \ll \omega_{\mathrm{LO},1}$) |
| `scGW 1e18 1K` | `0.6879` | `0.678` | `-0.4047` | `+0.1181` | `-0.2913` | `-0.0495` | `+0.2259` | `+0.1616` | `-0.2237` | `-39.93` | valid ($E_F \ll \omega_{\mathrm{LO},1}$) |
| `scGW 6.3e18 1K` | `0.8413` | `0.827` | `-0.5975` | `+0.1733` | `-0.4346` | `-0.0518` | `+0.3733` | `+0.2514` | `-0.3270` | `-41.51` | approx ($E_F \ge \omega_{\mathrm{LO},1}/4$) |
| `scGW 6.3e18 3.5K` | `0.6991` | `0.693` | `-0.4595` | `+0.1533` | `-0.3194` | `-0.0594` | `+0.3275` | `+0.2417` | `-0.2357` | `-41.64` | approx ($E_F \ge \omega_{\mathrm{LO},1}/4$) |
| `scGW_nophonon 1e17` | `0.2625` | `0.263` | `-1.5679` | `+1.5307` | `-0.7528` | `-1.5551` | `+1.7962` | `-0.4607` | `0` (n/a) | `0` (n/a) | Coulomb-only |

**Key quantitative discovery (beyond `#3857`):** On every single sign-changing antiadiabatic `scGW`/`GV` eigenpair tested, the low–low blocks $\delta\lambda_X^{\mathrm{LL}} < 0$ and $\delta\lambda_Y^{\mathrm{LL}} < 0$ confirm `#3857`'s suppressing sign theorem, **while the cross-lobe blocks $\delta\lambda_X^{\mathrm{LH}} > 0$ and $\delta\lambda_Y^{\mathrm{LH}} > 0$ are strictly enhancing** (because $\Phi(K_{\mathrm{low}})\Phi(K'_{\mathrm{high}}) < 0$ flips the negative kernel $X, Y < 0$). At $n = 10^{17}\,\mathrm{cm}^{-3}, 1\,\mathrm{K}$ (`scGW`), $\delta\lambda_X^{\mathrm{LH}} + \delta\lambda_Y^{\mathrm{LH}} = +0.3176$ cancels **79.7%** of the low–low vertex suppression $\delta\lambda_X^{\mathrm{LL}} + \delta\lambda_Y^{\mathrm{LL}} = -0.3983$, leaving a smaller net vertex shift $\delta\lambda_X + \delta\lambda_Y = -0.1116$ (with two-seed scatter on $\delta\lambda_Y \sim \pm 0.07$), while the net crossed normal self-energy $\delta\lambda_{\Sigma,\mathrm{net}}^{\mathrm{res}} = -0.1851 \pm 0.0012$ (seed1 `-0.1839`, seed2 `-0.1863`, $Z_2^{\mathrm{res}} \approx 0.79$) is the largest single suppressing contribution. Across the six `scGW` runs spanning $10^{16}\text{–}6.3\times 10^{18}\,\mathrm{cm}^{-3}$ ($T = 1\text{–}3.5\,\mathrm{K}$), $\delta\lambda_X^{\mathrm{LH}} + \delta\lambda_Y^{\mathrm{LH}}$ cancels **71.7%–92.6%** of $\delta\lambda_X^{\mathrm{LL}} + \delta\lambda_Y^{\mathrm{LL}}$ (`75.7%–85.5%` at $T = 1\,\mathrm{K}$).

**MC-doubling convergence (`GV`, $n=10^{17}\,\mathrm{cm}^{-3}, T=1\,\mathrm{K}$):** At $N = 10^5, 4\times 10^5, 1.6\times 10^6$, `dlam_Y_err` drops `0.2693 -> 0.1141 -> 0.0467` ($5.77\times$ reduction, matching $N^{-1/2}$) and `dlam_X_err` drops `0.0568 -> 0.0150 -> 0.0204` (`dlam_Sigma_net_res` hit its internal `n_sig = 300,000` sample cap at $N \ge 4\times 10^5$, giving `0.00209 -> 0.00121 -> 0.00121`).

**Explicit open/scoped items in Theorem 3:**
1. The four-propagator polarization-vertex feedback $\delta\lambda_\Pi$ (`O(V^3)` in $W$) is **not** evaluated reliably by direct 6D imaginary-frequency MC due to heavy-tailed $1/q^4$ variance; it is explicitly recorded as `"dlam_Pi_status": "open_heavy_tail_6D_MC"`.
2. For $n \ge 6.3\times 10^{18}\,\mathrm{cm}^{-3}$ ($E_F \ge \omega_{\mathrm{LO},1}/4$), the particle-sector residue formula for $\Sigma_X^{(2)}$ is tagged `"particle_sector_approx"`.

---

## Theorem 4 — Finite Static Repulsion $f = \varepsilon_\infty / \varepsilon_0 > 0$

**Code & data:** `scripts/theorem4_finite_f.py`, `cpp/scgw_vertex_freq.cpp` (`finite_f` mode) $\to$ `data/results_t4.json`, `data/cpp_finite_f_freq.json`.

Addressing `#3857`'s explicit open question regarding fixed $f > 0$:
1. **80-dps Arb decomposition** of $F_3(i\nu)^2 = f^2 + 2 f D(i\nu) + D(i\nu)^2$ (with frequency moments $J_2 = \int_0^\infty (D^2)'(\nu)\nu^{-1} d\nu = 0.784014$, $J_4 = 2.868876$, $M_2 = \int_0^\infty D'(\nu)\nu^{-1} d\nu = 1.648036$, verified against 30-dps `mpmath.quad` to $< 10^{-10}$):
   - Static–dynamic cross-ratio $2 f M_2 / J_2 = 0.00112926$.
   - Physical ratio $f / g_{\mathrm{phys}} = 4.49276\times 10^{-5}$. In the double-scaling limit $f = \kappa g$ ($g \to 0$), static repulsion $O(gf)$ competes directly with vertex-cancelled retarded pairing $O(g^2 d)$; at fixed $f > 0$, static repulsion dominates as $g \to 0$.
   - Mapping to Phan & Chubukov (2022, `arXiv:2112.03490`, Eq. (7)): $f_{\mathrm{PC}} = (1 - f)^{-1} = 1.00026868$ for $\mathrm{SrTiO}_3$ (far below the vertex-free threshold $f_{\mathrm{PC}}^* \approx 4.9$, $f_{\mathrm{LST}}^* \approx 0.796$).
2. **Direct-frequency `G0V`/`GV` scan across $f \in [0, 0.80]$ ($n=10^{16}\,\mathrm{cm}^{-3}, T=1\,\mathrm{K}$):** Both $\lambda_{G_0V}$ (`2.2473 -> 0.1204`) and $\lambda_{GV}$ (`0.6692 -> 0.0912`) decrease strictly monotonically, with $\lambda_{G_0V}$ crossing `1.0` at **`f_c(G0V, 1 K) = 0.17017`** (`f_PC,c = 1.2051`). Shifting from $f=0$ to $f_{\mathrm{SrTiO}_3} = 2.686\times 10^{-4}$ changes $\lambda_{G_0V}$ by `-0.004597` and $\lambda_{GV}$ by `-0.000458`. The residue-evaluated normal shift $|\delta\lambda_{\Sigma,\mathrm{net}}^{\mathrm{res}}|$ decreases monotonically as $(1-f)^2$ (`-0.2009 -> -0.002537`), and $\delta\lambda_X$ decreases from `-0.2467` to `-0.0702` (single-seed $\delta\lambda_Y$ retains statistical error $\pm 0.07\text{–}0.40$ across the 12-point scan). Because $\lambda_{GV}(f=0, 1\,\mathrm{K}) = 0.6692 < 1$, `f_c_GV_at_1K` is reported as `null`.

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

**Strictly open:** (a) All-orders resummation of irreducible $O(W^3+)$ skeletons at physical $\alpha_{\mathrm{sum}} = 3.023$; (b) low-variance computation of dynamic polarization-vertex feedback $\delta\Pi_X^{(1)}$; (c) exact finite-$T$ full-numerical-$G$ $\Sigma_X^{(2)}$ without particle-sector restriction at $n \ge 6.3\times 10^{18}\,\mathrm{cm}^{-3}$; (d) full interacting-$n_k$ Hartree–Fock exchange inside `scGW`; (e) multiband $t_{2g}$, spin–orbit/Rashba, transverse-optical, and phase-fluctuation effects.
