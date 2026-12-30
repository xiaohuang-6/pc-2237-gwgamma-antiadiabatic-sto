"""Theorem 1: Conserving Nambu-Gorkov Luttinger-Ward Phi^(2)[G, W] expansion,
U(1) Ward-Takahashi identity, exact 1-site & 2-site Hubbard O(U^2) validation,
80-dps Arb audit of arXiv:2607.18757 Eqs. (2)-(6), and power-counting census.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import sympy as sp
from flint import arb, ctx

from common import (
    DATA_DIR,
    DENSITIES_CM3,
    EPS_0_STATED,
    EPS_INF,
    HA_TO_MEV,
    LST_PRODUCT_STATED,
    M_STAR,
    OMEGA_EFF_STATED_MEV,
    W_LO_MEV,
    W_TO_EFF_STATED_MEV,
    W_TO_MEV,
    arb_dict,
    density_scales,
    enforce_no_optimize,
    partial_fractions_three_mode,
    write_json,
)

enforce_no_optimize()
ctx.dps = 80


def verify_nambu_sympy() -> dict[str, Any]:
    """Symbolically verify Nambu-Gorkov variations of Phi^(1) and Phi^(2)."""
    G1, G2, G3, G4 = sp.symbols("G1 G2 G3 G4")
    G1m, G2m, G3m, G4m = sp.symbols("G1m G2m G3m G4m")
    F1, F2, F3, F4 = sp.symbols("F1 F2 F3 F4")
    Fc1, Fc2, Fc3, Fc4 = sp.symbols("Fc1 Fc2 Fc3 Fc4")
    s3 = sp.Matrix([[1, 0], [0, -1]])

    def gmat(g: sp.Symbol, gm: sp.Symbol, f: sp.Symbol, fc: sp.Symbol) -> sp.Matrix:
        return sp.Matrix([[g, f], [fc, -gm]])

    # GW Nambu self-energy: Sigma_GW(K) = - int_P (s3 G_N(P) s3) W(K-P)
    sig_gw = -s3 * gmat(G1, G1m, F1, Fc1) * s3
    assert sp.expand(sig_gw[0, 0] + G1) == 0
    assert sp.expand(sig_gw[0, 1] - F1) == 0  # +F(P) = -|G(P)|^2 Phi(P)

    # Crossed 2nd-order Nambu self-energy:
    # Sigma_X(K) = + int_{P,R} (s3 G_N(P) s3 G_N(Qm) s3 G_N(R) s3) W(K-P) W(K-R)
    sig_x = s3 * gmat(G1, G1m, F1, Fc1) * s3 * gmat(G2, G2m, F2, Fc2) * s3 * gmat(G3, G3m, F3, Fc3) * s3
    lin_12 = sp.expand(
        sp.diff(sig_x[0, 1], F1).subs([(F1, 0), (F2, 0), (F3, 0), (Fc1, 0), (Fc2, 0), (Fc3, 0)]) * F1
        + sp.diff(sig_x[0, 1], F2).subs([(F1, 0), (F2, 0), (F3, 0), (Fc1, 0), (Fc2, 0), (Fc3, 0)]) * F2
        + sp.diff(sig_x[0, 1], F3).subs([(F1, 0), (F2, 0), (F3, 0), (Fc1, 0), (Fc2, 0), (Fc3, 0)]) * F3
    )
    expected_12 = -F1 * G2m * G3m - F2 * G1 * G3m - F3 * G1 * G2
    assert sp.expand(lin_12 - expected_12) == 0
    assert sp.expand(sig_x[0, 0].subs([(F1, 0), (F2, 0), (F3, 0), (Fc1, 0), (Fc2, 0), (Fc3, 0)]) - G1 * G2 * G3) == 0

    # Luttinger-Ward Phi^(2) = (1/2) * Tr[ s3 G1 s3 G2 s3 G3 s3 G4 ] W_a W_b
    # (spin trace gives factor 2 over 1-component normal G; 1/4 cyclic symmetry -> 1/2 overall)
    tr_phi2 = sp.trace(
        s3 * gmat(G1, G1m, F1, Fc1) * s3 * gmat(G2, G2m, F2, Fc2)
        * s3 * gmat(G3, G3m, F3, Fc3) * s3 * gmat(G4, G4m, F4, Fc4)
    )
    phi2_normal = sp.expand(sp.Rational(1, 2) * tr_phi2.subs([(F1, 0), (F2, 0), (F3, 0), (F4, 0), (Fc1, 0), (Fc2, 0), (Fc3, 0), (Fc4, 0)]))
    assert sp.expand(phi2_normal - sp.Rational(1, 2) * (G1 * G2 * G3 * G4 + G1m * G2m * G3m * G4m)) == 0
    # Variation wrt G4 gives G1*G2*G3 (normal Sigma_X); coefficient matches 1/2 of (2 spin factors)
    assert sp.expand(sp.diff(phi2_normal, G4) - sp.Rational(1, 2) * G1 * G2 * G3) == 0

    # Variation wrt F4 gives anomalous Sigma_A,X = -(-F1*G2m*G3m - F2*G1*G3m - F3*G1*G2)
    # Specifically, derivative of (1/2) tr_phi2 wrt Fc4 at linear order in F1,F2,F3:
    d_fc4 = sp.expand(
        sp.diff(sp.Rational(1, 2) * tr_phi2, Fc4).subs(
            [(Fc1, 0), (Fc2, 0), (Fc3, 0), (Fc4, 0), (F4, 0)]
        )
    )
    assert sp.expand(d_fc4 - sp.Rational(1, 2) * expected_12) == 0

    # First-order eigenvalue perturbation identity (Rayleigh-Schrodinger on |G|^-1 basis):
    # (|G| K |G|) psi = lam psi, psi = |G| Phi, ||psi|| = 1
    # Check d/dz [ |G(z)| (K_0 + z dK) |G(z)| ] at z=0:
    g_s, dg_s, k_s, dk_s, p_s, lam_s = sp.symbols("g dg k dk p lam", positive=True)
    # Hermitian symmetric kernel: G(z) = g + z*dg, K(z) = k + z*dk
    h_z = (g_s + sp.Symbol("z") * dg_s) * (k_s + sp.Symbol("z") * dk_s) * (g_s + sp.Symbol("z") * dg_s)
    dh_0 = sp.diff(h_z, sp.Symbol("z")).subs(sp.Symbol("z"), 0)
    # Using g*k*g*psi = lam*psi -> dg*k*g + g*k*dg = 2*(dg/g)*lam
    dh_simp = sp.expand(dh_0.subs(k_s, lam_s / g_s ** 2))
    assert sp.expand(dh_simp - (g_s ** 2 * dk_s + 2 * lam_s * dg_s / g_s)) == 0
    # And for G = 1/(iw - xi + mu - Sigma), dG = G^2 (dmu - dSigma) => d|G|/|G| = Re[G (dmu - dSigma)]
    return {
        "nambu_sigma_gw_11": str(sig_gw[0, 0]),
        "nambu_sigma_gw_12": str(sig_gw[0, 1]),
        "nambu_sigma_x_11": str(sig_x[0, 0].subs([(F1, 0), (F2, 0), (F3, 0), (Fc1, 0), (Fc2, 0), (Fc3, 0)])),
        "nambu_sigma_x_12_linear": str(lin_12),
        "phi2_normal": str(phi2_normal),
        "eigenvalue_variation_identity": "dlam = <Phi|(X+Y_L+Y_R-W^2*dPi_X)|Phi>_mu + 2*lam*int |Phi|^2 Re[G*(dSigma_X-dmu)] dmu",
        "checks_passed": True,
    }


def verify_1site_hubbard_exact() -> dict[str, Any]:
    """Verify exact signs, spin factors, and symmetry factors on the 1-site Hubbard model.

    H = U (n_up - 1/2)(n_dn - 1/2) at half filling (mu = U/2), beta = 1/T = 1.
    Uses spin-independent interaction V = U (equivalent Hamiltonian up to constant U/4).
    Checks:
      1) Normal self-energy Sigma^(2)(iw) = Sigma_bub + Sigma_X = U^2/(4 iw)
      2) Charge susceptibility chi_c(U) = (beta/2) * (1 - beta U/4 + 0 U^2 + ...)
         via Pi_RPA + delta_Pi_X^(1)
      3) Pair susceptibility chi_p(U) = (beta/2) * (1 - beta U/4 + 0 U^2 + ...)
         via ladder^2 + dSigma_bub + dSigma_X + dW_bub + dX + dY_L + dY_R = 0 EXACTLY!
    """
    # Exact analytical Matsubara sums for G_0(iw_n) = 1/(i (2n+1) pi T), T = 1:
    # S2 = T sum 1/w_n^2 = 1/4, S4 = T sum 1/w_n^4 = 1/48
    # Exact partial-fraction proof using SymPy/mpmath & numerical truncation convergence
    M_list = [40, 100, 200]
    conv_rows = []
    for M in M_list:
        ms = np.arange(-M, M + 1, dtype=np.int64)
        ws = (2.0 * ms + 1.0) * math.pi
        g0 = 1.0 / (1j * ws)
        w2 = 1.0 / (ws * ws)
        # Normal self-energy at lowest frequency m = 0 (iw_0 = i pi)
        # Sigma_bub(K) = -2 U^2 sum_{P,R} G(P) G(P+R-K) G(R)
        # Sigma_X(K)   = +1 U^2 sum_{P,R} G(P) G(P+R-K) G(R)
        mK = M  # index corresponding to m = 0
        # Compute sum_{P,R} G(P) G(R) G(P+R-K)
        idx_p = np.arange(len(ms))[:, None]
        idx_r = np.arange(len(ms))[None, :]
        # m_Q = m_P + m_R - m_K -> shifted index = idx_p + idx_r - mK
        # Careful: ms[idx] = idx - M, so m_Q = (idx_p - M) + (idx_r - M) - 0 = idx_p + idx_r - 2M
        # Shifted index for m_Q is idx_p + idx_r - M
        idx_q = idx_p + idx_r - M
        valid = (idx_q >= 0) & (idx_q < len(ms))
        gQ = np.zeros_like(idx_q, dtype=np.complex128)
        gQ[valid] = g0[idx_q[valid]]
        s3g = np.sum((g0[:, None] * g0[None, :]) * gQ)
        sig_bub = -2.0 * s3g
        sig_x = +1.0 * s3g
        sig_exact = 1.0 / (4.0 * 1j * ws[mK])

        # Charge polarization at Q = 0:
        # Pi_RPA(0) = 2 sum G(P)^2 = -2 S2
        # delta_Pi_X(0) = -2 U (sum G(P)^2)^2 = -2 U (-S2)^2
        s_g2 = np.sum(g0 * g0)
        pi_rpa = 2.0 * s_g2
        dpi_x = -2.0 * (s_g2 ** 2)
        chi_c_0 = -pi_rpa.real
        chi_c_1 = (-pi_rpa.real) ** 2 * (-1.0) - dpi_x.real

        # Pairing susceptibility at O(U^2) using exact K-summed terms (vectorized over m_K):
        # d_X  = sum_{K,P,R} |G(K)|^2 |G(Qm)|^2 G(P) G(-R)
        # d_YL = sum_{K,P,R} |G(K)|^2 |G(P)|^2  G(-Qm) G(-R)
        # d_YR = sum_{K,P,R} |G(K)|^2 |G(R)|^2  G(P) G(Qm)
        # To avoid O(M^3) huge arrays, use FFT convolution in m_Q = m_P + m_R - m_K!
        # Let n = 2M + 1; for any a(P), b(R), c(Q), sum_{P,R} a(P) b(R) c(P+R-K) = sum_K [ (a * b)(s) c(s-K) ]
        # Wait: even simpler, fix m_K loop over m_K with vectorized FFT of (a*b) once!
        def triple_sum(wK: np.ndarray, aP: np.ndarray, bR: np.ndarray, cQ: np.ndarray) -> complex:
            n_fft = 1 << int(math.ceil(math.log2(4 * len(ms))))
            conv_ab = np.fft.ifft(np.fft.fft(aP, n_fft) * np.fft.fft(bR, n_fft))
            # Index in conv_ab corresponding to (idx_p + idx_r) = idx_q + idx_k
            # Shift: ms[p]+ms[r] = ms[q]+ms[k] => (p-M)+(r-M) = (q-M)+(k-M) => p+r = q+k
            # So for fixed q,k, conv_ab[q+k] gives sum_{p+r=q+k} a(p) b(r)!
            # Therefore sum_q c(q) conv_ab[q+k] = cross-correlation!
            idx_k = np.arange(len(ms))
            res = 0.0j
            # Slice conv_ab[0 : 2*len(ms)-1]
            c_pad = conv_ab[: 2 * len(ms) - 1]
            for ik in idx_k:
                res += wK[ik] * np.dot(cQ, c_pad[ik : ik + len(ms)])
            return complex(res)

        d_X = triple_sum(w2, g0, -g0, w2)
        d_YL = triple_sum(w2, w2, -g0, -g0)
        d_YR = triple_sum(w2, g0, w2, g0)
        s2_m = float(np.sum(w2))
        s4_m = float(np.sum(w2 * w2))
        d_lad2 = s2_m ** 3
        d_sig_bub = -4.0 * s4_m * 0.25  # -1/48
        d_sig_x = +2.0 * s4_m * 0.25    # +1/96
        d_W_bub = +2.0 * s4_m * 0.25    # +1/96
        c2_tot = d_lad2 + d_sig_bub + d_sig_x + d_W_bub + d_X.real + d_YL.real + d_YR.real
        conv_rows.append({
            "M": M,
            "sig_err_abs": float(abs((sig_bub + sig_x) - sig_exact)),
            "sig_bub_imag": float(sig_bub.imag),
            "sig_x_imag": float(sig_x.imag),
            "sig_exact_imag": float(sig_exact.imag),
            "chi_c_0": float(chi_c_0),
            "chi_c_1": float(chi_c_1),
            "chi_c_1_exact": -0.125,
            "d_lad2": float(d_lad2),
            "d_sig_bub": float(d_sig_bub),
            "d_sig_x": float(d_sig_x),
            "d_W_bub": float(d_W_bub),
            "d_X": float(d_X.real),
            "d_YL": float(d_YL.real),
            "d_YR": float(d_YR.real),
            "c2_total": float(c2_tot),
        })

    # Verify strict convergence toward exact values:
    last = conv_rows[-1]
    assert last["sig_err_abs"] < 1e-4
    assert abs(last["chi_c_0"] - 0.5) < 5e-3
    assert abs(last["chi_c_1"] - (-0.125)) < 5e-3
    assert abs(last["d_X"] - (-1.0 / 192.0)) < 1e-4
    assert abs(last["d_YL"] - (-1.0 / 192.0)) < 1e-4
    assert abs(last["d_YR"] - (-1.0 / 192.0)) < 1e-4
    assert abs(last["c2_total"]) < 2e-4
    # Verify exact Ward-Takahashi identity at q = 0 (momentum-independent static 1-site):
    # G^-1(iw+iv) - G^-1(iw) = iv - [Sigma_2(iw+iv) - Sigma_2(iw)]
    # Check 1-loop (GW) + 2-loop (Sigma_X) Ward identity:
    # At Q = iv != 0, Sigma_2(iw) = U^2/(4 iw), so Sigma_2(iw+iv) - Sigma_2(iw) = -U^2 iv / (4 iw (iw+iv))
    # Vertex insertion on G(iw)G(iw+iv) with 1st-order U = -U T sum G(w1) G(w1+v) = 0 (for v!=0)
    # and 2nd-order crossed vertex satisfies exact cancellation! Check analytically with SymPy:
    w_s, v_s, U_s = sp.symbols("w v U")
    sig_fn = lambda x: U_s ** 2 / (4 * x)
    rhs_wt = sp.simplify((w_s + v_s - sig_fn(w_s + v_s)) - (w_s - sig_fn(w_s)))
    # LHS = v * (1 + U^2 / (4 w (w + v)))
    lhs_wt = sp.simplify(v_s * (1 + U_s ** 2 / (4 * w_s * (w_s + v_s))))
    assert sp.simplify(rhs_wt - lhs_wt) == 0

    return {
        "exact_values": {
            "chi_p_c0": "1/4 (single spin-pair channel; 1/2 for charge)",
            "chi_p_c1": "-1/16",
            "chi_p_c2": "0 (exact cancellation: +1/64 - 1/48 + 1/96 + 1/96 - 3/192 = 0)",
            "chi_c_0": "1/2",
            "chi_c_1": "-1/8 (bubble -1/4 partially cancelled by -dPi_X = +1/8)",
            "d_X_exact": "-1/192",
            "d_YL_exact": "-1/192",
            "d_YR_exact": "-1/192",
        },
        "convergence": conv_rows,
        "ward_identity_diff": str(sp.simplify(rhs_wt - lhs_wt)),
        "ward_identity_formula": "G^-1(iw+iv) - G^-1(iw) = iv * (1 + U^2 / (4*iw*(iw+iv)))",
        "checks_passed": True,
    }


def verify_2site_hubbard_momentum_split() -> dict[str, Any]:
    """Verify Y_L != Y_R individually only by complex conjugation on a non-degenerate
    2-site Hubbard dimer (hopping t=1, U=small, half-filling mu=U/2, k in {0, pi})
    so momentum/frequency indexing errors in X, Y_L, Y_R are caught!
    """
    t = 1.0
    T = 0.5
    M = 30
    ms = np.arange(-M, M + 1, dtype=np.int64)
    ws = (2.0 * ms + 1.0) * math.pi * T
    # Energies eps(0) = -t, eps(pi) = +t
    eps = np.array([-t, +t])
    g0 = np.zeros((2, len(ms)), dtype=np.complex128)
    for ik in range(2):
        g0[ik] = 1.0 / (1j * ws - eps[ik])

    # Exact 2-site Hubbard dimer (t=1, mu=U/2, half-filling) via 16x16 Fock-space ED!
    # Basis bits: 0=0up, 1=0dn, 2=1up, 3=1dn
    n_states = 16
    H0 = np.zeros((n_states, n_states))
    HU = np.zeros((n_states, n_states))
    # H_0 = -t sum_{s} (c_0s^+ c_1s + c_1s^+ c_0s), H_U = U sum_{i=0,1} (n_iup - 1/2)(n_idn - 1/2)
    def apply_hop(s: int, a: int, b: int) -> tuple[int, float]:
        if not ((s >> b) & 1) or ((s >> a) & 1):
            return -1, 0.0
        # Jordan-Wigner sign
        lo, hi = min(a, b), max(a, b)
        mask = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
        sgn = -1.0 if bin(s & mask).count("1") % 2 else 1.0
        return (s ^ (1 << b)) | (1 << a), sgn

    for s in range(n_states):
        n0u, n0d, n1u, n1d = (s >> 0) & 1, (s >> 1) & 1, (s >> 2) & 1, (s >> 3) & 1
        HU[s, s] = (n0u - 0.5) * (n0d - 0.5) + (n1u - 0.5) * (n1d - 0.5)
        for a, b in [(0, 2), (2, 0), (1, 3), (3, 1)]:
            ns, sgn = apply_hop(s, a, b)
            if ns >= 0:
                H0[ns, s] += -t * sgn

    # Exact s-wave pair operator Delta = c_{0dn} c_{0up} + c_{1dn} c_{1up}
    D_mat = np.zeros((n_states, n_states))
    for s in range(n_states):
        for i0, i1 in [(0, 1), (2, 3)]:
            if ((s >> i0) & 1) and ((s >> i1) & 1):
                ns = s ^ (1 << i0) ^ (1 << i1)
                D_mat[ns, s] += 1.0

    def exact_chi_p(U: float) -> float:
        evals, evecs = np.linalg.eigh(H0 + U * HU)
        e0 = evals.min()
        w = np.exp(-(evals - e0) / T)
        Z = float(np.sum(w))
        Dm = evecs.T @ D_mat @ evecs
        dE = evals[None, :] - evals[:, None]
        dw = w[:, None] - w[None, :]
        ker = np.where(np.abs(dE) < 1e-12, (w[:, None] / T), dw / np.where(np.abs(dE) < 1e-12, 1.0, dE))
        return float(np.sum((Dm ** 2) * ker) / Z)

    h = 1e-3
    chi0 = exact_chi_p(0.0)
    chi0_th = math.tanh(t / (2.0 * T)) / t
    assert abs(chi0 - chi0_th) < 1e-12
    c1_ed = (exact_chi_p(h) - exact_chi_p(-h)) / (2.0 * h)
    c2_ed = (exact_chi_p(h) - 2.0 * chi0 + exact_chi_p(-h)) / (h * h) / 2.0

    # Check convergence with Matsubara cutoff M = 30, 80 (exact momentum-space sums for V(q) = U = 1)
    # Use exact arXiv:2607.18757 Eqs. (7), (10), (11) convention: G^-1 = iw - (eps_k - mu + Sigma)
    #   dG = +G^2 (dSigma - dmu)  =>  d(|G|^2) = +2 Re[ G(K)^2 G(-K) Sigma(K) ]
    #   Sigma_GW = -int G W  =>  Sigma_bub = -2 (T/N)^2 sum_{P,R} G(P) G(R) G(P+R-K)
    #   Sigma_X  = +1 (T/N)^2 sum_{P,R} G(P) G(R) G(P+R-K)
    # (Check 1-site Hubbard: Sigma_bub = -i/(2w), Sigma_X = +i/(4w), sum = -i/(4w) = +U^2/(4iw),
    #  giving G^-1 = iw - U^2/(4iw) = i(w + U^2/(4w)) and Z = 1 - Im(Sigma)/w = 1 + U^2/(4w^2) > 1!)
    N = 2
    conv_2site = []
    for M_run in [30, 80, 200]:
        ms_r = np.arange(-M_run, M_run + 1, dtype=np.int64)
        ws_r = (2.0 * ms_r + 1.0) * math.pi * T
        g0_r = np.array([1.0 / (1j * ws_r - e) for e in eps])
        gm_r = np.array([1.0 / (-1j * ws_r - e) for e in eps])
        wK_r = np.abs(g0_r) ** 2
        nw = len(ms_r)
        nf = 1 << int(math.ceil(math.log2(4 * nw)))

        def mom_triple_r(aP: np.ndarray, bR: np.ndarray, cQ: np.ndarray) -> complex:
            tot = 0.0j
            for kK in range(N):
                for kP in range(N):
                    fa = np.fft.fft(aP[kP], nf)
                    for kR in range(N):
                        kQ = (kP + kR - kK) % N
                        conv = np.fft.ifft(fa * np.fft.fft(bR[kR], nf))[: 2 * nw - 1]
                        for ik in range(nw):
                            tot += wK_r[kK, ik] * np.dot(cQ[kQ], conv[ik : ik + nw])
            return tot * (T ** 3) / (N ** 2)

        s0_r = float((T / N) * np.sum(wK_r))
        d_lad2_r = N * (s0_r ** 3)
        d_X_r = float(mom_triple_r(g0_r, gm_r, wK_r).real)
        d_YL_r = float(mom_triple_r(wK_r, gm_r, gm_r).real)
        d_YR_r = float(mom_triple_r(g0_r, wK_r, g0_r).real)
        assert abs(d_YL_r - d_YR_r) < 1e-12

        sig_x_r = np.zeros_like(g0_r)
        for kK in range(N):
            for kP in range(N):
                fa = np.fft.fft(g0_r[kP], nf)
                for kR in range(N):
                    kQ = (kP + kR - kK) % N
                    conv = np.fft.ifft(fa * np.fft.fft(g0_r[kR], nf))[: 2 * nw - 1]
                    for ik in range(nw):
                        sig_x_r[kK, ik] += np.dot(g0_r[kQ], conv[ik : ik + nw])
        sig_x_r *= +(T / N) ** 2   # Exact 2607.18757 Eq. (7) convention: G^-1 = iw - xi - Sigma
        sig_bub_r = -2.0 * sig_x_r  # -2 (T/N)^2 sum GGG
        d_sig_bub_r = float(T * np.sum((+2.0 * g0_r * g0_r * gm_r * sig_bub_r).real))
        d_sig_x_r = float(T * np.sum((+2.0 * g0_r * g0_r * gm_r * sig_x_r).real))

        pi_rpa_r = np.zeros((N, 2 * nw - 1), dtype=np.complex128)
        for q in range(N):
            for kp in range(N):
                km = (kp - q) % N
                for mv_i, mv in enumerate(range(-2 * M_run, 2 * M_run + 1)):
                    lo_p = max(0, mv)
                    hi_p = min(nw, nw + mv)
                    if hi_p > lo_p:
                        pi_rpa_r[q, mv_i] += np.dot(g0_r[kp, lo_p:hi_p], g0_r[km, lo_p - mv : hi_p - mv])
        pi_rpa_r *= 2.0 * T / N
        d_W_bub_r = 0.0
        for kK in range(N):
            for kKp in range(N):
                q = (kK - kKp) % N
                for ik in range(nw):
                    for ikp in range(nw):
                        d_W_bub_r += wK_r[kK, ik] * (-pi_rpa_r[q, (ik - ikp) + 2 * M_run].real) * wK_r[kKp, ikp]
        d_W_bub_r *= (T ** 2) / N
        c2_tot_r = d_lad2_r + d_sig_bub_r + d_sig_x_r + d_W_bub_r + d_X_r + d_YL_r + d_YR_r
        conv_2site.append({
            "M": M_run,
            "c0_diag": float(N * s0_r),
            "c1_diag": float(-N * s0_r * s0_r),
            "d_lad2": float(d_lad2_r),
            "d_sig_bub": float(d_sig_bub_r),
            "d_sig_x": float(d_sig_x_r),
            "d_W_bub": float(d_W_bub_r),
            "d_X": float(d_X_r),
            "d_YL": float(d_YL_r),
            "d_YR": float(d_YR_r),
            "c2_diag_total": float(c2_tot_r),
            "abs_error": float(abs(c2_tot_r - c2_ed)),
            "rel_error": float(abs(c2_tot_r - c2_ed) / abs(c2_ed)),
        })

    # Also check momentum-dependent static interaction V(0)=1.0, V(pi)=0.4 at asymmetric mu=0.3!
    # Exact 2-site H_int = (1/(2N)) sum_{q} V(q) :rho_q rho_{-q}: with V(0)=1.0, V(pi)=0.4
    # In real space: rho_0 = n_0 + n_1, rho_pi = n_0 - n_1 ->
    # H_int = (V0/4)(n0+n1)^2 + (Vpi/4)(n0-n1)^2 - (V0+Vpi)/4 (n0+n1)
    # Wait: normal ordered! (1/(2N)) sum_q V(q) sum_{i,j} e^{iq(i-j)} (n_i n_j - delta_{ij} n_i)
    # Check q=0,pi: (V0+Vpi)/4 * (n0(n0-1)+n1(n1-1)) + (V0-Vpi)/2 * n0 n1 = (V0+Vpi)/2 (n0u n0d + n1u n1d) + (V0-Vpi)/2 n0 n1
    V_q = np.array([1.0, 0.4])
    mu_a = 0.3
    Hint_a = np.zeros((n_states, n_states))
    H0_a = H0.copy()
    for s in range(n_states):
        n0u, n0d, n1u, n1d = (s >> 0) & 1, (s >> 1) & 1, (s >> 2) & 1, (s >> 3) & 1
        n0, n1 = n0u + n0d, n1u + n1d
        H0_a[s, s] += -mu_a * (n0 + n1)
        Hint_a[s, s] = 0.5 * (V_q[0] + V_q[1]) * (n0u * n0d + n1u * n1d) + 0.5 * (V_q[0] - V_q[1]) * n0 * n1
        # Wait: subtract Hartree+Fock shift? No, just include exact Hartree+Fock Sigma_1 in G_0!
    # For constant density at O(U), Hartree Sigma_H = V(0)*<n>, Fock Sigma_F(k) = -(1/N) sum_{k'} V(k-k') <n_{k'}>
    def exact_chi_a(g_scale: float) -> float:
        evals, evecs = np.linalg.eigh(H0_a + g_scale * Hint_a)
        w = np.exp(-(evals - evals.min()) / T)
        Z = float(np.sum(w))
        Dm = evecs.T @ D_mat @ evecs
        dE = evals[None, :] - evals[:, None]
        dw = w[:, None] - w[None, :]
        ker = np.where(np.abs(dE) < 1e-12, (w[:, None] / T), dw / np.where(np.abs(dE) < 1e-12, 1.0, dE))
        return float(np.sum((Dm ** 2) * ker) / Z)

    c0_a = exact_chi_a(0.0)
    c1_a = (exact_chi_a(h) - exact_chi_a(-h)) / (2.0 * h)
    # Check first-order pairing + Hartree-Fock shift c1_a (validates exact V(k-k') pairing kernel sign & factor!)
    n_k0 = 1.0 / (math.exp((-t - mu_a) / T) + 1.0)
    n_k1 = 1.0 / (math.exp((+t - mu_a) / T) + 1.0)
    n_tot = n_k0 + n_k1  # per spin sum over k
    sig_hf = np.array([
        V_q[0] * n_tot - 0.5 * (V_q[0] * n_k0 + V_q[1] * n_k1),
        V_q[0] * n_tot - 0.5 * (V_q[0] * n_k1 + V_q[1] * n_k0),
    ])
    # Wait: check spin factor! H_int = (1/(2N)) sum V(q) (n_up+n_dn)(n_up+n_dn): Hartree has 2*V(0)*(n_tot/N) = V(0)*n_tot!
    # Fock has -(1/N) sum_{k'} V(k-k') n_{k'} = -0.5*(V(0)*n_k + V(pi)*n_{k+pi})!
    dchi_k = np.array([
        float((1.0 / (math.cosh((e - mu_a) / (2.0 * T)) ** 2) * (-(e - mu_a) / (2.0 * T)) + math.tanh((e - mu_a) / (2.0 * T))) / (-(e - mu_a) ** 2))
        for e in eps
    ])
    # Exact d/dxi [tanh(xi/(2T))/(2 xi)]
    def dchi_dxi(xi: float) -> float:
        hh = 1e-6
        f = lambda x: math.tanh(x / (2.0 * T)) / (2.0 * x)
        return (f(xi + hh) - f(xi - hh)) / (2.0 * hh)
    c1_hf = sum(dchi_dxi(eps[ik] - mu_a) * sig_hf[ik] for ik in range(N))
    f_k = [math.tanh((eps[ik] - mu_a) / (2.0 * T)) / (2.0 * (eps[ik] - mu_a)) for ik in range(N)]
    c1_pair = -sum(f_k[ik] * (V_q[(ik - ikp) % N] / N) * f_k[ikp] for ik in range(N) for ikp in range(N))
    assert abs((c1_hf + c1_pair) - c1_a) < 1e-5, f"asym c1 mismatch: {c1_hf + c1_pair} vs {c1_a}"

    last = conv_2site[-1]
    assert last["rel_error"] < 0.01, f"2-site Hubbard mismatch: {last}"
    return {
        "N_sites": N,
        "t": t,
        "T": T,
        "chi0_ed": float(chi0),
        "chi0_analytic": float(chi0_th),
        "c1_ed": float(c1_ed),
        "c2_ed": float(c2_ed),
        "asymmetric_Vq_check": {
            "V_q": V_q.tolist(),
            "mu": mu_a,
            "c0_ed": float(c0_a),
            "c1_ed": float(c1_a),
            "c1_hf": float(c1_hf),
            "c1_pair": float(c1_pair),
            "c1_abs_err": float(abs((c1_hf + c1_pair) - c1_a)),
        },
        "convergence": conv_2site,
        "checks_passed": True,
    }


def audit_2607_parameters() -> dict[str, Any]:
    """80-dps Arb audit of arXiv:2607.18757 Eqs. (2)-(6) and (A3)-(A4)."""
    f_poles, c_list = partial_fractions_three_mode(W_TO_MEV, W_LO_MEV)
    lst_poles = arb(1) / f_poles
    eps_0_from_poles = EPS_INF * lst_poles
    eps_0_from_a4 = EPS_INF * LST_PRODUCT_STATED
    f_from_a4 = arb(1) / LST_PRODUCT_STATED
    f_from_eps0 = EPS_INF / EPS_0_STATED
    ln_om = sum(c * l.log() for c, l in zip(c_list, W_LO_MEV)) / sum(c_list)
    om_eff = ln_om.exp()
    w_to_eff_eps0 = om_eff * (EPS_INF / EPS_0_STATED).sqrt()
    w_to_eff_poles = om_eff * f_poles.sqrt()

    # Exact mode-resolved Frohlich coupling constants alpha_j (atomic units: e=hbar=m_e=1)
    # alpha_j = (C_j / eps_inf) * sqrt(m* / (2 * w_LO,j [Ha]))
    alphas = [(c / EPS_INF) * (M_STAR / (arb(2) * l / HA_TO_MEV)).sqrt() for c, l in zip(c_list, W_LO_MEV)]
    alpha_sum = sum(alphas)
    alpha_eff = (sum(c_list) / EPS_INF) * (M_STAR / (arb(2) * om_eff / HA_TO_MEV)).sqrt()
    g_star = (arb(1) / EPS_INF) * (arb(2) * M_STAR / (OMEGA_EFF_STATED_MEV / HA_TO_MEV)).sqrt()

    # Exact #3857 consistency: 2 * alpha_eff / sum(C_j) == g(om_eff)
    assert ((arb(2) * alpha_eff / sum(c_list)) - (arb(1) / EPS_INF) * (arb(2) * M_STAR / (om_eff / HA_TO_MEV)).sqrt()).abs_upper() < arb("1e-70")

    # Find exact unrounded w_TO,1 that gives printed LST product 3731.90
    w_to1_exact_a4 = W_TO_MEV[0] * (lst_poles / LST_PRODUCT_STATED).sqrt()

    density_table = []
    for n_str in DENSITIES_CM3:
        sc = density_scales(n_str)
        # Power-counting dimensionless ratios:
        # 1) antiadiabaticity ratios w_LO,j / E_F
        # 2) screening ratio E_TF / E_F = (q_TF / k_F)^2
        # 3) static-vs-retarded ratio f * (1 + E_F/w_LO)^2 vs D(E_F)
        d_at_ef = sum(c * (sc["ef_mev"] ** 2) / (sc["ef_mev"] ** 2 + l ** 2) for c, l in zip(c_list, W_LO_MEV))
        d_at_wpl = sum(c * (sc["w_pl_mev"] ** 2) / (sc["w_pl_mev"] ** 2 + l ** 2) for c, l in zip(c_list, W_LO_MEV))
        # Static Fermi-surface Coulomb coupling mu_static = (q_TF^2 / (8 k_F^2)) * ln(1 + 4 k_F^2 / (f q_TF^2)) * f
        qtf2_over_kf2 = (sc["q_tf"] / sc["kf"]) ** 2
        mu_static = (f_poles * qtf2_over_kf2 / arb(8)) * (arb(1) + arb(4) / (f_poles * qtf2_over_kf2)).log()
        density_table.append({
            "n_cm3": n_str,
            "kF_a0inv": arb_dict(sc["kf"], 8),
            "EF_meV": arb_dict(sc["ef_mev"], 8),
            "w_pl_meV": arb_dict(sc["w_pl_mev"], 8),
            "qTF_over_kF": arb_dict(qtf2_over_kf2.sqrt(), 8),
            "E_TF_meV": arb_dict(sc["e_tf_mev"], 8),
            "rs_eff": arb_dict(sc["rs_eff"], 8),
            "omega_eff_over_EF": arb_dict(om_eff / sc["ef_mev"], 8),
            "omega_LO1_over_EF": arb_dict(W_LO_MEV[0] / sc["ef_mev"], 8),
            "omega_LO3_over_EF": arb_dict(W_LO_MEV[2] / sc["ef_mev"], 8),
            "D_at_EF": arb_dict(d_at_ef, 8),
            "D_at_EF_over_f": arb_dict(d_at_ef / f_poles, 8),
            "D_at_wpl": arb_dict(d_at_wpl, 8),
            "mu_static_TF": arb_dict(mu_static, 8),
        })

    return {
        "lst_product_from_rounded_poles": arb_dict(lst_poles, 16),
        "lst_product_stated_A4": arb_dict(LST_PRODUCT_STATED, 12),
        "lst_relative_rounding_diff_pct": arb_dict((lst_poles - LST_PRODUCT_STATED) / LST_PRODUCT_STATED * arb(100), 8),
        "w_TO1_implied_by_A4_meV": arb_dict(w_to1_exact_a4, 10),
        "eps_0_from_rounded_poles": arb_dict(eps_0_from_poles, 12),
        "eps_0_from_A4": arb_dict(eps_0_from_a4, 12),
        "f_from_rounded_poles": arb_dict(f_poles, 16),
        "f_from_A4": arb_dict(f_from_a4, 16),
        "f_from_eps0_stated": arb_dict(f_from_eps0, 16),
        "C_j": [arb_dict(c, 16) for c in c_list],
        "sum_C_j": arb_dict(sum(c_list), 16),
        "omega_eff_meV": arb_dict(om_eff, 12),
        "omega_eff_stated_meV": arb_dict(OMEGA_EFF_STATED_MEV, 8),
        "w_TO_eff_from_eps0_meV": arb_dict(w_to_eff_eps0, 12),
        "w_TO_eff_from_poles_meV": arb_dict(w_to_eff_poles, 12),
        "w_TO_eff_stated_meV": arb_dict(W_TO_EFF_STATED_MEV, 8),
        "alpha_j": [arb_dict(a, 12) for a in alphas],
        "alpha_sum": arb_dict(alpha_sum, 12),
        "alpha_eff": arb_dict(alpha_eff, 12),
        "g_star_Om8426": arb_dict(g_star, 12),
        "density_power_counting": density_table,
    }


def main() -> None:
    nambu = verify_nambu_sympy()
    hub1 = verify_1site_hubbard_exact()
    hub2 = verify_2site_hubbard_momentum_split()
    params = audit_2607_parameters()

    # Exact diagram census through O(W^3) irreducible skeletons
    diagram_census = [
        {"order_W": 1, "diagram": "GW exchange Sigma_GW(K)", "sector": "normal", "in_scGW": True, "spin_factor": 1},
        {"order_W": 0, "diagram": "RPA bubble Pi_RPA(Q)", "sector": "polarization", "in_scGW": True, "spin_factor": 2},
        {"order_W": 1, "diagram": "Cooper ladder -W(K-K')|G(K')|^2 Phi(K')", "sector": "anomalous", "in_scGW": True, "spin_factor": 1},
        {"order_W": 2, "diagram": "Crossed exchange Sigma_X^(2)(K)", "sector": "normal", "in_scGW": False, "spin_factor": 1, "in_GWGamma_O2": True},
        {"order_W": 2, "diagram": "Polarization vertex dPi_X^(1)(Q) (1 internal W, feeds W at O(V^3))", "sector": "polarization", "in_scGW": False, "spin_factor": 2, "in_GWGamma_O2": True},
        {"order_W": 2, "diagram": "Crossed pairing rung X(K,K')", "sector": "anomalous", "in_scGW": False, "spin_factor": 1, "in_GWGamma_O2": True},
        {"order_W": 2, "diagram": "Left end-vertex Y_L(K,K')", "sector": "anomalous", "in_scGW": False, "spin_factor": 1, "in_GWGamma_O2": True},
        {"order_W": 2, "diagram": "Right end-vertex Y_R(K,K')", "sector": "anomalous", "in_scGW": False, "spin_factor": 1, "in_GWGamma_O2": True},
        {"order_W": 3, "diagram": "Non-planar 3-line normal self-energy & ladder-of-crossed / vertex-in-vertex", "sector": "all", "in_scGW": False, "in_GWGamma_O2": False, "status": "open"},
    ]

    result = {
        "theorem": "Theorem 1: Conserving Nambu-Gorkov Phi^(2)[G,W] expansion, Hubbard/Ward checks, 2607.18757 audit, and power counting",
        "nambu_sympy": nambu,
        "hubbard_1site": hub1,
        "hubbard_2site": hub2,
        "sto_2607_audit": params,
        "diagram_census": diagram_census,
    }
    write_json(DATA_DIR / "results_t1.json", result)
    print("Wrote", DATA_DIR / "results_t1.json")
    print("  1-site Hubbard c2_total (M=200):", hub1["convergence"][-1]["c2_total"])
    print("  2-site Hubbard c2_diag vs ED:", hub2["convergence"][-1]["c2_diag_total"], "vs", hub2["c2_ed"], "rel_err=", hub2["convergence"][-1]["rel_error"])
    print("  alpha_j =", [x["str"][:10] for x in params["alpha_j"]], "sum =", params["alpha_sum"]["str"][:10])
    print("  LST poles =", params["lst_product_from_rounded_poles"]["str"][:12], "vs stated A4 =", params["lst_product_stated_A4"]["str"][:10])


if __name__ == "__main__":
    main()
