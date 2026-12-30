# PC-2237 — Controlled Conserving $O(W^2)$ Vertex and Self-Energy Corrections in Dilute $\mathrm{SrTiO}_3$

Partial result for OpenRSI Physics Commons problem **`PC-2237`** (`PC-002237`), building explicitly on accepted submission [`#3857`](https://github.com/OpenRSI-Foundation/physics-commons/issues/3857) (Huai-Ming Yu & Qingyun Qian, 2026-12-21, grade B) and the three-mode polar $\mathrm{SrTiO}_3$ model of Cui, Sous, Millis, & Reichman (`arXiv:2607.18757`).

See [`proof.md`](proof.md) for full derivations and tables, [`sources.md`](sources.md) for all 16 verified references, and [`log.md`](log.md) for caught bugs and solver iterations.

## Headline Results

| Theorem | Script / Solver | Key Verified Result |
|---|---|---|
| **T1** (Nambu–Gorkov $\Phi^{(2)}[G,W]$ & `2607.18757` audit) | `scripts/theorem1_ward_lw.py` | 1-site Hubbard `c2_total = 3.19e-7` (exact `0`); 2-site ED vs diag `rel_err = 0.00770`; rounded poles give `LST = 3722.88` vs printed `3731.90` (`-0.242%`); `alpha_sum = 3.02295`, `f = 2.68609e-4`, `g = 5.97872` |
| **T2** (2-phonon Fröhlich polaron) | `scripts/theorem2_polaron_dilute.py`, `cpp/scgw_vertex.cpp` | Unit-$\alpha$ `E2_total = -0.01591963` (`conv = 6.16e-8`; Py–C++ `2.52e-8`; contour–RS `6.89e-40`); 3-mode STO `E1 = -254.41 meV`, `E2_cross = -139.36 meV`, `Z2_cross = 2.863 = 1.894 * (Z1 - 1)` |
| **T3** (Direct-freq `scGW` + lobe-decomposed $O(W^2)$) | `cpp/scgw_vertex_freq.cpp` | 21-run suite (`G0W0 = 2.24..3.39` peak `6.3e18`, `Z = 1.91..1.85`, `n_FS = 1`, `grid_rel_diff = 3.45e-4`); cross-lobe `X_LH + Y_LH` cancels **71.7%–92.6%** of `X_LL + Y_LL` suppression (`scGW 1e17 1K`: `X_LL=-0.337, X_LH=+0.122, Y_LL=-0.062, Y_LH=+0.195`); net polar `dlam_Sigma_net_res = -0.1851` dominates; `dlam_Pi` honestly scoped `open` |
| **T4** (Finite static $f > 0$) | `scripts/theorem4_finite_f.py`, `cpp/scgw_vertex_freq.cpp` | `2f M_2 / J_2 = 0.001129`, `f/g = 4.49e-5`, `f_PC_STO = 1.000269`; monotonic 12-point scan (`f = 0..0.80`): `f_c(G0V, 1 K) = 0.17017` (`f_PC,c = 1.2051`) |
| **T5** (Literature reconciliation) | `scripts/theorem5_reconcile.py`, `cpp/scgw_vertex.cpp` | `RL/WB = 45.25×` at `1e17` (`5.20×`–`761.2×` across `1.6e13..1e23`); exact $\omega_{\mathrm{ext}}=0$ sign flip `P_ph > 0`, `P_rep < 0` on all 42 `(m_ad, Q)` points (Py–C++ max diff `4.88e-13`) |

## Build & Reproduction

Requirements: Python 3.13 (`sympy 1.14`, `python-flint 0.9`, `mpmath 1.4`, `numpy`, `scipy`) and `g++` with C++17 support.

```bash
# Compile zero-warning ISO C++17 solvers
g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/scgw_vertex.cpp -o cpp/scgw_vertex
g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/scgw_vertex_freq.cpp -o cpp/scgw_vertex_freq

# Replay fast analytic / exact cross-checks (writes JSONs to data/)
python3 -B scripts/theorem1_ward_lw.py
./cpp/scgw_vertex polaron data/cpp_polaron.json
python3 -B scripts/theorem2_polaron_dilute.py
python3 -B scripts/theorem5_reconcile.py
./cpp/scgw_vertex reconcile data/cpp_reconcile.json

# Replay full direct-frequency scGW/finite-f/convergence suite (compute node, ~8 min budget)
./cpp/scgw_vertex_freq scgw data/cpp_scgw_vertex_freq.json 800000
./cpp/scgw_vertex_freq finite_f data/cpp_finite_f_freq.json 500000
./cpp/scgw_vertex_freq convergence data/cpp_convergence_freq.json

# Merge finite-f summary, verify everything + build manifest.json, run 43 tamper tests
python3 -B scripts/theorem4_finite_f.py
python3 -B scripts/verify_all.py
python3 -B tests/test_tamper.py
```

To re-run the dynamic primary-source PDF audit against a local private cache outside this repository:
```bash
PC2237_PDF_CACHE=/path/to/private/pdf_cache python3 -B scripts/audit_sources.py
```
No PDFs, `.tex` sources, or compiled binaries are tracked in this repository. All Python entrypoints refuse `-O`, `-OO`, and `PYTHONOPTIMIZE=1` with literal exit code `2`.

## License

Code is licensed under Apache-2.0; text and data are licensed under CC BY 4.0.
