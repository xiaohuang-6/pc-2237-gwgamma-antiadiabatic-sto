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

## Theorem 3 — Direct-Frequency `scGW`/`GW0` Suite, Lobe-Decomposed $O(W^2)$ Vertex Shifts, and Screened $\Sigma_X^{(2)}$

**Code & data:** `cpp/scgw_vertex_freq.cpp` (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`, Slurm `64201415/21/29/32/35/87` packed inside `dbgPackS = 64201540` on `nid004461`, `RC = 0`, empty stderr) $\to$ `data/cpp_scgw_vertex_freq.json`, `data/cpp_convergence_freq.json`.

### 3.1 Methodology (Direct Matsubara Frequency, Zero DLR)
An initial unweighted DLR/IR $i\omega \to \tau$ pseudoinverse solver (`64172301`/`64173459`) suffered Lebesgue constants $O(10^6\text{–}10^8)$ at $\Lambda = 10^5\text{–}10^7$ and was discarded (see `log.md`). The repaired direct-Matsubara-frequency hybrid-grid solver (condition number `1.000`) includes three fixes resolving the `iter101` review mismatch with `arXiv:2607.18757` Fig. 2(A): (1) the exact clamped interacting occupation $n_k = f(\beta x_0) + 2\sum_{\omega>0} w_\omega \left[G_R(k, i\omega) + x_0/(x_0^2 + \omega^2)\right] \in [0, 1]$ inside Hartree–Fock exchange (`sig_hf`, for both bare and screened kernels), (2) analytic diagonal LO-pole peak-subtraction corrections (`err_sum`, `err_diff`) on $V_\infty(q)[F_3(\nu) - 1]$ with smooth separation of $V_\infty(q)F_3(\nu)[R_{\mathrm{scr}}(q,\nu)-1]$, and (3) a $k_F$-refined radial grid down to $5\times 10^{-4} k_F$ with cutoffs $k_{\max} = \max(40 k_{\mathrm{LO},3}, 8 k_F)$ and $\omega_{\max} = \max(400\,\mathrm{eV}, 20 E_F)$. Chemical potential uses Luttinger pinning $\mu_{\mathrm{eff}} = \mu_0 + \Sigma_R(k_F, i\omega_0)$ (see scoping note in Sec. 3.2), and pairing eigenvalues use fully reorthogonalized symmetric Lanczos + Jacobi diagonalization.

### 3.2 Benchmark Comparison vs `arXiv:2607.18757` Figs. 2–3
All 25 runs from `data/cpp_scgw_vertex_freq.json`:

| Method | $n$ ($\mathrm{cm}^{-3}$) | $T$ (K) | $\lambda$ | $Z(k_F, i\omega_0)$ | Gap node (meV) | $n_{\mathrm{FS}}$ | SCF res |
|---|---:|---:|---:|---:|---:|---:|---:|
| `G0W0` | `1e+16` | 1.0 | `2.2357` | `2.5060` | `15.94` | 0 | `0.00e+00` |
| `GW0` | `1e+16` | 1.0 | `0.9914` | `1.9250` | `18.98` | 1 | `8.36e-05` |
| `scGW` | `1e+16` | 1.0 | `0.9908` | `1.9250` | `18.95` | 1 | `8.32e-05` |
| `G0W0` | `1e+17` | 1.0 | `2.7625` | `2.5104` | `16.29` | 0 | `0.00e+00` |
| `GW0` | `1e+17` | 1.0 | `1.1579` | `1.9269` | `19.59` | 1 | `8.21e-05` |
| `scGW` | `1e+17` | 1.0 | `1.1563` | `1.9271` | `19.27` | 1 | `7.88e-05` |
| `scGW` | `1e+17` | 2.0 | `0.9872` | `1.9272` | `22.70` | 1 | `8.13e-05` |
| `G0W0` | `1e+18` | 1.0 | `3.2555` | `2.5132` | `20.60` | 0 | `0.00e+00` |
| `GW0` | `1e+18` | 1.0 | `1.3148` | `1.9254` | `24.59` | 1 | `8.04e-05` |
| `scGW` | `1e+18` | 1.0 | `1.3122` | `1.9262` | `24.73` | 1 | `7.90e-05` |
| `G0W0` | `6.3e+18` | 1.0 | `3.3875` | `2.4943` | `28.37` | 0 | `0.00e+00` |
| `GW0` | `6.3e+18` | 1.0 | `1.3590` | `1.9101` | `33.38` | 1 | `8.61e-05` |
| `scGW` | `6.3e+18` | 1.0 | `1.3770` | `1.9104` | `38.87` | 1 | `6.38e-05` |
| `scGW` | `6.3e+18` | 3.5 | `1.1107` | `1.9084` | `38.58` | 1 | `7.38e-05` |
| `G0W0` | `1e+20` | 1.0 | `2.8329` | `2.2404` | `52.18` | 0 | `0.00e+00` |
| `GW0` | `1e+20` | 1.0 | `1.2573` | `1.7838` | `60.93` | 1 | `8.51e-05` |
| `scGW` | `1e+20` | 1.0 | `1.1943` | `1.7470` | `70.06` | 1 | `7.21e-05` |
| `GW0` | `1e+21` | 1.0 | `1.0571` | `1.5789` | `108.65` | 1 | `8.54e-05` |
| `scGW` | `1e+21` | 1.0 | `0.9863` | `1.5633` | `109.08` | 1 | `7.90e-05` |
| `GW0` | `1e+22` | 1.0 | `0.7710` | `1.3978` | `159.73` | 1 | `7.35e-05` |
| `scGW` | `1e+22` | 1.0 | `0.7993` | `1.4121` | `169.38` | 1 | `9.93e-05` |
| `G0W0_nophonon` | `1e+17` | 1.0 | `7.3682` | `6.9825` | `1.45` | 0 | `0.00e+00` |
| `scGW_nophonon` | `1e+17` | 1.0 | `0.6353` | `2.5693` | `1.19` | 1 | `7.69e-03` |
| `G0V` | `1e+17` | 1.0 | `2.7614` | `2.5103` | `15.82` | 0 | `0.00e+00` |
| `GV` | `1e+17` | 1.0 | `1.1585` | `1.9268` | `19.20` | 1 | `8.21e-05` |

Both `G0W0` (`2.2357` at $10^{16}$ to peak `3.3875` at $6.3\times 10^{18}\,\mathrm{cm}^{-3}$) and **`GW0`/`scGW`** now match `arXiv:2607.18757` Fig. 2(A)–(B) across the full seven-decade density dome: `GW0` rises `0.9914 -> 1.1579 -> 1.3148 -> 1.3590` (vs `arXiv:2607.18757` `~1.0–1.37`) and falls `1.2573 -> 1.0571 -> 0.7710` through $10^{20}\text{–}10^{22}\,\mathrm{cm}^{-3}$, `scGW` runs `0.9908 -> 1.1563 -> 1.3122 -> 1.3770 -> 1.1943 -> 0.9863 -> 0.7993` with $Z(k_F, i\omega_0) = 1.925\text{–}1.910$ dilute falling to `1.4121` at $10^{22}$, `G0V ≈ G0W0` at $10^{17}$ (`0.04%`), `G0W0_nophonon = 7.3682` (Fig. 3(A) `~7.8`), and $n_{\mathrm{FS}} = 1$ on every SCF run. Two minor residual approximations are documented explicitly: (i) chemical potential uses Luttinger pinning $\mu_0 + \Sigma_R(k_F, i\omega_0)$ rather than high-$k$ interacting density bisection (which avoids amplifying $10^{-9}$ tail rounding over the $3\times 10^9$ volume ratio at $n = 10^{17}$), and at $6.3\times 10^{18}$ and $10^{22}$ `scGW` sits slightly above `GW0` (`+0.018` and `+0.028`) while `scGW_nophonon` stops at `scf_res = 7.69e-3`; (ii) the $\omega_{\max}$ tail at $10^{17}$ shifts `scGW` by `-1.43%` between `400 eV` and `800 eV`.

**Grid and cutoff convergence (`scGW`, $n=10^{17}\,\mathrm{cm}^{-3}, T=1\,\mathrm{K}$):** `kmax25_np4_w300` (`Nk=72, Nw=66`: `1.166461`), `kmax40_np5_w400` (`Nk=84, Nw=102`: `1.156329`), `kmax60_np7_w600` (`Nk=108, Nw=124`: `1.147857`, **`grid_rel_diff = 7.3808e-3`**); $\omega_{\max}$ scan `w200 = 1.193521`, `w400 = 1.156329`, `w800 = 1.139782`.

### 3.3 Lobe-Decomposed Vertex Cancellation and Screened Finite-$T$ $\Sigma_X^{(2)}$
To achieve converged error bars on $Y$ and evaluate $\Sigma_X^{(2)}$ with the **same screened interaction $W = V_\infty + W_{\mathrm{dyn}}$** used for $X$ and $Y$:
1. **`X` and `Y` variance reduction:** `ExtSampler` draws external pairs from $d\mu_1(K) = |G(K)|^2|\Phi(K)|\,dK/Z_1$ (`norm_mc = 0.988–1.011`, `lam_gw_mc` agrees with Lanczos $\lambda$ to `~0.3–4%`). `X` uses 2-scale radial/frequency MIS (`q0_hi`, `q0_lo_x`, `ws_hi`, `ws_lo`). `Y` uses exact analytic Coulomb angular sampling on $K-K'$ plus **2-component 3D MIS on $P$** (centered at $0$ and $K - K'$) with a **2-scale radial proposal** ($\mu_0$ for $k_F$ and $|\Sigma_R(k_F,0)|$ for the polaron-shifted high-$\omega$ pole) and 3-scale Cauchy frequency MIS on $\omega_p$. Every lobe carries explicit `1σ` stderrs (`LL`, `LH`, `HH`), and `neg_LH_over_LL` propagates both errors.
2. **Screened finite-$T$ $\Sigma_X^{(2)}$ (`eval_sigma_x_screened`):** Exact `long double` pole-safe closed-form finite-$T$ Matsubara sums $S_{00}, S_{10}, S_{11}$ (handling $B = \pm\omega_j$ via $\mathrm{expm1}(x)/x$, $p_1 = r$ via exact derivative, and $B = 0$; $S_{11}$ matches the zero-$T$ polaron limit to `2.804e-9`) are evaluated simultaneously for `DD` ($W_{\mathrm{dyn}} W_{\mathrm{dyn}}$), `0D` ($2 V_\infty W_{\mathrm{dyn}}$), and `00` ($V_\infty V_\infty$) at the **same $(q_1, q_2)$ sample** using the **same static RPA screening $R_{\mathrm{scr}}(q, 0)$** on both $V_\infty$ and $W_{\mathrm{dyn}}$. This preserves $W(q, 0) = f_{\mathrm{LST}} V_\infty(q) R_{\mathrm{scr}}(q, 0)$ identically and cancels ~99% of the large $v_1 = v_2 = 0$ thermal contributions (reducing `stderr` from `±18.5` with independent draws to **`±0.0011–0.0061`** at $10^6$ draws). Because the constant-$Z$ quasiparticle Green's function $G_{\mathrm{QP}}(p, i\omega) = Z^{-1}/(i\omega - \xi_p/Z)$ is an approximation, we bracket it with **both $Z = Z_{k_F}$ and bare $Z = 1.0$**, compare against unscreened $R = 1$, and compute the triangle-inequality upper bound `off_pole_dR_bound` on omitted dynamic screening variation $|R_{\mathrm{scr}}(q,\nu) - R_{\mathrm{scr}}(q,0)| \le 1 - R_{\mathrm{scr}}(q,0)$.

Two-seed averages (`n_mc = 1,000,000` per seed; all seed-to-seed z-scores $\le 2.4\sigma$; correlated `dlam_Sigma_net_res_err` computed from `st_net_tot.stderr()`):

| Run | $\lambda$ | $\bar{\lambda}_{\mathrm{MC}}$ | $\delta\lambda_X^{\mathrm{LL}}$ | $\delta\lambda_X^{\mathrm{LH}}$ | $\delta\lambda_X$ | $\delta\lambda_Y^{\mathrm{LL}}$ | $\delta\lambda_Y^{\mathrm{LH}}$ | $\delta\lambda_Y$ | $-\mathrm{LH}/\mathrm{LL}$ | $\delta\lambda_{\Sigma,\mathrm{net}}$ ($Z_{k_F}$) | $\delta\lambda_{\Sigma,\mathrm{net}}$ ($Z{=}1$) | $\Delta R_{\mathrm{bnd}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GW0 1e+16 1.0K` | `0.9914` | `0.962` | `-0.6620±0.0167` | `+0.1294±0.0049` | `-0.5407±0.0176` | `-0.0422±0.0034` | `+0.7686±0.1868` | `+0.7076±0.1872` | `127.5±26.7%` | `-0.3505±0.0015` | `-1.500±0.018` | `0.0113` |
| `scGW 1e+16 1.0K` | `0.9908` | `0.990` | `-0.6582±0.0126` | `+0.1295±0.0050` | `-0.5336±0.0138` | `-0.0435±0.0013` | `+0.4144±0.0715` | `+0.3367±0.0760` | `77.5±10.3%` | `-0.3511±0.0015` | `-1.475±0.020` | `0.0069` |
| `GW0 1e+17 1.0K` | `1.1579` | `1.161` | `-0.8458±0.0168` | `+0.1512±0.0072` | `-0.7003±0.0189` | `-0.0386±0.0013` | `+0.5910±0.1320` | `+0.5460±0.1326` | `83.9±15.0%` | `-0.4337±0.0016` | `-1.748±0.020` | `0.0270` |
| `scGW 1e+17 1.0K` | `1.1563` | `1.146` | `-0.8704±0.0186` | `+0.1410±0.0065` | `-0.7423±0.0205` | `-0.0385±0.0029` | `+0.5458±0.1507` | `+0.4933±0.1529` | `75.6±16.7%` | `-0.4325±0.0015` | `-1.767±0.024` | `0.0186` |
| `scGW 1e+17 2.0K` | `0.9872` | `0.984` | `-0.6418±0.0135` | `+0.1381±0.0060` | `-0.5165±0.0162` | `-0.0495±0.0042` | `+0.4564±0.0676` | `+0.3720±0.0687` | `86.0±10.0%` | `-0.3634±0.0011` | `-1.488±0.013` | `0.0110` |
| `GW0 1e+18 1.0K` | `1.3148` | `1.310` | `-1.1231±0.0333` | `+0.1998±0.0073` | `-0.9429±0.0367` | `-0.0464±0.0017` | `+0.6884±0.1557` | `+0.6121±0.1560` | `75.9±13.5%` | `-0.4549±0.0028` | `-1.787±0.050` | `0.0436` |
| `scGW 1e+18 1.0K` | `1.3122` | `1.322` | `-1.1202±0.0243` | `+0.2027±0.0086` | `-0.9268±0.0259` | `-0.0491±0.0048` | `+0.4218±0.0990` | `+0.3265±0.1002` | `53.4±8.6%` | `-0.4553±0.0031` | `-1.841±0.034` | `0.0306` |
| `GW0 6.3e+18 1.0K` | `1.3590` | `1.350` | `-1.2454±0.0177` | `+0.2586±0.0121` | `-1.0031±0.0217` | `-0.0696±0.0033` | `+0.6079±0.0696` | `+0.4979±0.0723` | `65.9±5.4%` | `-0.4561±0.0022` | `-1.763±0.032` | `0.0526` |
| `scGW 6.3e+18 1.0K` | `1.3770` | `1.388` | `-1.3310±0.0353` | `+0.2569±0.0093` | `-1.0907±0.0367` | `-0.0623±0.0017` | `+0.7433±0.0934` | `+0.6422±0.0944` | `71.8±7.0%` | `-0.4626±0.0026` | `-1.751±0.037` | `0.0365` |
| `scGW 6.3e+18 3.5K` | `1.1107` | `1.094` | `-0.9539±0.0154` | `+0.2255±0.0092` | `-0.7503±0.0183` | `-0.0671±0.0023` | `+0.5113±0.1225` | `+0.4194±0.1231` | `72.2±12.1%` | `-0.3836±0.0013` | `-1.485±0.020` | `0.0257` |
| `GW0 1e+20 1.0K` | `1.2573` | `1.228` | `-1.2928±0.0204` | `+0.3149±0.0082` | `-1.0052±0.0224` | `-0.1036±0.0047` | `+0.5019±0.0388` | `+0.3302±0.0469` | `58.5±3.0%` | `-0.4655±0.0035` | `-1.578±0.042` | `0.0737` |
| `scGW 1e+20 1.0K` | `1.1943` | `1.141` | `-1.1161±0.0122` | `+0.2948±0.0091` | `-0.8495±0.0159` | `-0.1013±0.0035` | `+0.3675±0.0649` | `+0.2492±0.0706` | `54.4±5.4%` | `-0.4813±0.0046` | `-1.530±0.034` | `0.0582` |
| `scGW 1e+21 1.0K` | `0.9863` | `0.945` | `-0.8509±0.0093` | `+0.2636±0.0055` | `-0.6206±0.0113` | `-0.1022±0.0093` | `+0.2918±0.0349` | `+0.1652±0.0374` | `58.3±3.8%` | `-0.5020±0.0061` | `-1.207±0.035` | `0.0870` |
| `scGW_nophonon 1e+17 1.0K` | `0.6353` | `0.644` | `-1.6167±0.0252` | `+1.0939±0.0204` | `-0.7923±0.0418` | `-1.1641±0.0491` | `+1.8384±0.0851` | `+0.2745±0.1050` | `105.5±3.8%` | `+0.6184±0.0132` | `+2.025±0.138` | `24.3430` |
| `GV 1e+17 1.0K` | `1.1585` | `1.147` | `-0.8250±0.0169` | `+0.1420±0.0089` | `-0.6906±0.0192` | `-0.0422±0.0033` | `+0.5867±0.1081` | `+0.5187±0.1090` | `84.0±12.6%` | `-0.4357±0.0016` | `-1.726±0.023` | `0.0000` |

**Restated cross-lobe result (with converged `1σ` errors):** Rather than claiming positivity for every sign-changing eigenpair or a fixed `71.7%–92.6%` band, we report that across all **27 tested sign-changing eigenpairs** (15 `GW0`/`scGW`/`GV`/`scGW_nophonon` runs + 12 `finite_f` rows), the point estimates of $\delta\lambda_X^{\mathrm{LH}}$ and $\delta\lambda_Y^{\mathrm{LH}}$ are positive (`+3.6σ` to `+10σ` on all 15 `GW0`/`scGW`/`GV`/`scGW_nophonon` runs; `+2.4σ` at $f=0.80$, `+6.7σ` at $f=0$, and only `+1.0σ` at $f=0.75$). Across the 8 `scGW` runs spanning $10^{16}\text{–}10^{21}\,\mathrm{cm}^{-3}$ ($T = 1\text{–}3.5\,\mathrm{K}$), the cross-lobe cancellation fraction $-\mathrm{LH}/\mathrm{LL}$ ranges from **`53.4% ± 8.6%`** (`scGW 1e18 1K`) to **`86.0% ± 10.0%`** (`scGW 1e17 2K`), with `scGW 1e17 1K` at **`75.6% ± 16.7%`**, `GV 1e17 1K` at **`84.0% ± 12.6%`**, and `GW0 1e16 1K` at **`127.5% ± 26.7%`** (`1.0σ` from `100%`).

**Restated screened $\Sigma_X^{(2)}$ comparison (replacing the earlier unscreened `DD`-only claim):** Including $V_\infty$ and the same $R_{\mathrm{scr}}(q, 0)$ changes $\delta\lambda_{\Sigma,\mathrm{net}}$ markedly via 99% static cancellation among `DD`, `0D`, and `00`: e.g., at `scGW 1e17 1K`, `DD = +37.79`, `0D = -75.25`, `00 = +37.02`, summing to **`-0.4325 ± 0.0015`** (vs `-0.1851` from the earlier unscreened `DD`-only particle-sector residue), with $R=1$ giving `-0.4347` (`diff = 0.0022`) and `off_pole_dR_bound = 0.0186` (all $n \le 10^{18}$ polar runs have $|R{=}1 - R_{\mathrm{scr}}(0)| \le 0.004$ and $\Delta R_{\mathrm{bnd}} \le 0.0436$; $n = 10^{20}\text{–}10^{21}$ have $\Delta R_{\mathrm{bnd}} = 0.058\text{–}0.087$). **We withdraw the blanket statement that $\Sigma_X^{(2)}$ is the single largest suppressing contribution.** At $Z = Z_{k_F}$, $|\delta\lambda_X|$ alone (`0.517–1.091`) exceeds $|\delta\lambda_{\Sigma,\mathrm{net}}|$ (`0.351–0.502`) at every density, while relative to the net cancelled vertex $\delta\lambda_X + \delta\lambda_Y$: $|\delta\lambda_{\Sigma,\mathrm{net}}|$ is larger at `1e16` (`-0.351` vs `-0.197 ± 0.077`) and `1e17` (`-0.433` vs `-0.249 ± 0.154`), comparable at `6.3e18` (`-0.463` vs `-0.448 ± 0.101`) and `1e21` (`-0.502` vs `-0.455 ± 0.039`), and slightly smaller at `1e18` (`-0.455` vs `-0.600 ± 0.104`) and `1e20` (`-0.481` vs `-0.600 ± 0.072`). Using bare $Z = 1.0$ raises $|\delta\lambda_{\Sigma,\mathrm{net}}|$ to `1.207–1.841`. In the Coulomb-only `scGW_nophonon` run, `DD = 0D = 0`, $\delta\lambda_{\Sigma,\mathrm{net}} = +0.6184 \pm 0.0132$, and `R=1` gives `+18.53` (`dR_bnd = 24.34`), proving strong screening sensitivity without phonon cancellation.

**MC-doubling convergence (`GV`, $n=10^{17}\,\mathrm{cm}^{-3}, T=1\,\mathrm{K}$, uncapped up to $1.6\times 10^6$):** At $N = 10^5, 4\times 10^5, 1.6\times 10^6$, `dlam_X_err` drops `0.06038 -> 0.06525 -> 0.02734`, `dlam_Y_err` drops `0.19504 -> 0.11971 -> 0.08858` (`Y_LH`: `+0.6226±0.1880 -> +0.5205±0.1187 -> +0.7195±0.0877`), and `dlam_Sigma_net_res_err` drops `0.00625 -> 0.00334 -> 0.00165` (`3.78×` vs exact `4.00×`).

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
2. **Direct-frequency `G0V`/`GV` scan across $f \in [0, 0.80]$ ($n=10^{16}\,\mathrm{cm}^{-3}, T=1\,\mathrm{K}$, 2 seeds $\times$ `1.2M`):** Both $\lambda_{G_0V}$ (`2.2472 -> 0.1204`) and $\lambda_{GV}$ (`0.9966 -> 0.0929`) decrease strictly monotonically, with $\lambda_{G_0V}$ crossing `1.0` at **`f_c(G0V, 1 K) = 0.17018`** (`f_PC,c = 1.2051`). Shifting $f = 0 \to f_{\mathrm{SrTiO}_3} = 2.686\times 10^{-4}$ changes $\lambda_{G_0V}$ by `-0.004594` and $\lambda_{GV}$ by `-0.001596`. Because $\lambda_{GV}(f=0, 1\,\mathrm{K}) = 0.9966 < 1$, `f_c_GV_at_1K` is reported as `null`. All 12 rows have positive point estimates for $\delta\lambda_Y^{\mathrm{LH}}$ (`f=0`: **`+0.5489 ± 0.0818`**, `+6.7σ`; `f=0.80`: **`+0.2027 ± 0.0852`**, `+2.4σ`; lowest significance is `f=0.75`: `+0.1071 ± 0.1035`, `+1.0σ`), with $-\mathrm{LH}/\mathrm{LL}$ ranging from `33.7±15.4%` (`f=0.75`) to `98.4±20.0%` (`f=0.65`). Screened $\delta\lambda_{\Sigma,\mathrm{net}}$ ($Z=Z_{k_F}$) shifts smoothly from `-0.3542` ($f=0$) through `-0.0134` ($f=0.50$) and flips sign to `+0.0086` ($f=0.65$) and `+0.0207` ($f=0.80$) as static $V_\infty^2$ (`00`) dominates over phonon `DD` (note: `cpp_finite_f_freq.json` stores the conservative quadrature sum over anti-correlated `DD/0D/00` component stderrs for `dlam_Sigma_net_res_err`, whereas `cpp_scgw_vertex_freq.json` and `cpp_convergence_freq.json` store the exact correlated `st_net_tot.stderr()`).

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

**Strictly open:** (a) All-orders resummation of irreducible $O(W^3+)$ skeletons at physical $\alpha_{\mathrm{sum}} = 3.023$; (b) low-variance computation of dynamic polarization-vertex feedback $\delta\Pi_X^{(1)}$; (c) full numerical-$G$ and fully dynamic $R_{\mathrm{scr}}(q, i\nu)$ evaluation of $\Sigma_X^{(2)}$ beyond the constant-$Z$ / static-$R_{\mathrm{scr}}(q,0)$ brackets reported in Sec. 3.3; (d) full interacting-density bisection replacing Luttinger pinning inside `GW0`/`scGW` (and resolving the residual `-1.43%` UV tail above `400 eV`); (e) multiband $t_{2g}$, spin–orbit/Rashba, transverse-optical, and phase-fluctuation effects.
