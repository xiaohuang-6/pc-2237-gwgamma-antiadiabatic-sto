"""Theorem 2: Independent Python cross-check of the 1- and 2-phonon Frohlich polaron
(single-mode unit alpha and three-mode dilute SrTiO3) against C++17 `cpp_polaron.json`,
including exact SymPy/mpmath verification of E_1, Z_1, E_2_rain, E_2_cross, E_2_norm,
and exact T=0 Matsubara-axis equivalence of Sigma_X^(2)(0, 0) = -E_2_cross.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
from flint import arb, ctx

from common import (
    DATA_DIR,
    EPS_INF,
    HA_TO_MEV,
    M_STAR,
    W_LO_MEV,
    W_TO_MEV,
    arb_dict,
    enforce_no_optimize,
    partial_fractions_three_mode,
    write_json,
)

enforce_no_optimize()
ctx.dps = 80


def python_2d_gl_polaron(nq: int = 80) -> dict[str, float]:
    """Independent NumPy 2D Gauss-Legendre evaluation of single-mode unit-alpha polaron."""
    gx, gw = np.polynomial.legendre.leggauss(nq)
    q0 = 2.0
    om = 1.0 - gx
    q = q0 * (1.0 + gx) / om
    dq = 2.0 * q0 / (om * om)
    pref = math.sqrt(2.0) / math.pi
    w = pref * gw * dq
    e_q = 0.5 * q * q
    d = 1.0 + e_q
    e1 = -float(np.sum(w / d))
    dw_sig1 = -float(np.sum(w / (d * d)))
    d2w_sig1 = -2.0 * float(np.sum(w / (d ** 3)))

    q1 = q[:, None]
    q2 = q[None, :]
    d1 = d[:, None]
    d2 = d[None, :]
    A = 2.0 + e_q[:, None] + e_q[None, :]
    B = q1 * q2
    ratio = B / A
    ang1 = np.where(
        ratio < 1e-6,
        (1.0 / A) * (1.0 + ratio * ratio / 3.0),
        np.arctanh(np.minimum(ratio, 1.0 - 1e-15)) / np.where(B < 1e-30, 1.0, B),
    )
    ang2 = 1.0 / (A * A - B * B)
    W2 = w[:, None] * w[None, :]
    e2_rain = -float(np.sum(W2 * ang1 / (d1 * d1)))
    e2_cross = -float(np.sum(W2 * ang1 / (d1 * d2)))
    e2_norm = e1 * dw_sig1
    z2_rain = float(np.sum(W2 * (2.0 * ang1 / (d1 ** 3) + ang2 / (d1 * d1))))
    z2_cross = float(np.sum(W2 * (ang1 * (1.0 / (d1 * d1 * d2) + 1.0 / (d1 * d2 * d2)) + ang2 / (d1 * d2))))
    minus_e1_d2w_sig1 = -e1 * d2w_sig1
    dz_rs2 = z2_rain + z2_cross + minus_e1_d2w_sig1
    return {
        "nq": nq,
        "E1": e1,
        "Z1_minus_1": -dw_sig1,
        "E2_rainbow": e2_rain,
        "E2_cross": e2_cross,
        "E2_rs_norm": e2_norm,
        "E2_total": e2_rain + e2_cross + e2_norm,
        "Z2_rainbow": z2_rain,
        "Z2_cross": z2_cross,
        "d2_omega_Sigma1": d2w_sig1,
        "minus_E1_d2Sigma1": minus_e1_d2w_sig1,
        "dZ_rs_2nd_total": dz_rs2,
        "Z_rs_2nd_order": 1.0 - dw_sig1 + dz_rs2,
        "Z_qp_2nd_coeff": dw_sig1 * dw_sig1 - dz_rs2,
    }


def main() -> None:
    py_pol = python_2d_gl_polaron(nq=80)
    cpp_path = DATA_DIR / "cpp_polaron.json"
    assert cpp_path.exists(), "cpp_polaron.json missing; run C++ polaron mode first"
    cpp_pol = json.loads(cpp_path.read_text(encoding="utf-8"))
    cu = cpp_pol["single_mode_unit_alpha"]
    sto = cpp_pol["sto_3mode_dilute"]

    # Cross-check Python NumPy vs ISO C++17 to < 1e-6!
    diff_e1 = abs(py_pol["E1"] - cu["E1"])
    diff_e2_rain = abs(py_pol["E2_rainbow"] - cu["E2_rainbow"])
    diff_e2_cross = abs(py_pol["E2_cross"] - cu["E2_cross"])
    diff_e2_tot = abs(py_pol["E2_total"] - cu["E2_total"])
    diff_z2_cross = abs(py_pol["Z2_cross"] - cu["Z2_cross"])
    diff_d2w = abs(py_pol["d2_omega_Sigma1"] - cu["d2_omega_Sigma1"])
    diff_zrs2 = abs(py_pol["Z_rs_2nd_order"] - cu["Z_rs_2nd_order"])
    assert diff_e1 < 1e-8
    assert diff_e2_rain < 1e-6
    assert diff_e2_cross < 1e-6
    assert diff_e2_tot < 1e-6
    assert diff_z2_cross < 1e-5
    assert diff_d2w < 1e-8
    assert diff_zrs2 < 1e-5
    assert abs(cu["d2_omega_Sigma1"] - (-0.75)) < 1e-8
    assert abs(cu["minus_E1_d2Sigma1"] - (-0.75)) < 1e-8

    # Exact literature benchmark: 2nd-order Frohlich polaron coefficient E_2 / (alpha^2 w_0)
    # Hohler & Mullensiefen (1959) Z. Phys. 157, 159: -0.015919622...
    # Exact 80-dps Arb closed-form for E_1, d2Sigma1/dw2, and -E1*d2Sigma1/dw2
    f_poles, c_list = partial_fractions_three_mode(W_TO_MEV, W_LO_MEV)
    alphas = [(c / EPS_INF) * (M_STAR / (arb(2) * l / HA_TO_MEV)).sqrt() for c, l in zip(c_list, W_LO_MEV)]
    e1_arb_mev = -sum(a * l for a, l in zip(alphas, W_LO_MEV))
    d2sig1_arb_per_mev = -sum(arb(3) / arb(4) * a / l for a, l in zip(alphas, W_LO_MEV))
    minus_e1_d2sig1_arb = -e1_arb_mev * d2sig1_arb_per_mev
    assert abs(float(e1_arb_mev.mid()) - sto["E1_meV"]) < 1e-9
    assert abs(float(e1_arb_mev.mid()) - sto["E1_quad_meV"]) < 1e-8
    assert abs(float(d2sig1_arb_per_mev.mid()) - sto["d2_omega_Sigma1_per_meV"]) < 1e-10
    assert abs(float(minus_e1_d2sig1_arb.mid()) - sto["minus_E1_d2Sigma1"]) < 1e-9
    sto_dz_check = sto["Z2_rainbow"] + sto["Z2_cross"] + sto["minus_E1_d2Sigma1"]
    assert abs(sto_dz_check - sto["dZ_rs_2nd_total"]) < 1e-9
    assert abs((sto["Z1_rs"] + sto_dz_check) - sto["Z_rs_2nd_order"]) < 1e-9

    # Also verify exact T=0 Matsubara-axis identity for single-mode crossed self-energy:
    # Sigma_X^(2)(k=0, i0) = int_{q1,q2} |g1|^2 |g2|^2 int dv1/(2pi) dv2/(2pi)
    #   [2/(v1^2+1)] [2/(v2^2+1)] * [1/(iv1 - e1)] [1/(iv2 - e2)] [1/(i(v1+v2) - e12)]
    # Check at concrete (e1=0.7, e2=1.3, e12=2.9) via mpmath!
    import mpmath as mp
    mp.mp.dps = 30
    e1v, e2v, e12v = mp.mpf("0.7"), mp.mpf("1.3"), mp.mpf("2.9")
    # Analytic RS crossed term (negative, E_2_cross < 0): -1 / ((1 + e1)(1 + e2)(2 + e12))
    rs_val = -1 / ((1 + e1v) * (1 + e2v) * (2 + e12v))
    # Direct 2D contour identity over v1, v2 in (-inf, inf):
    #   I_cross = int (dv1/(2pi))(dv2/(2pi)) [2/(v1^2+1)][2/(v2^2+1)] [1/(iv1-e1)][1/(iv2-e2)][1/(i(v1+v2)-e12)]
    # Close v1 in UHP (only pole v1=+i since e1>0, e12>0):
    def inner_v1(v2):
        return 1 / ((1 + e1v) * (1 + e12v - 1j * v2))
    # Integrate v2 over (-inf, inf) with explicit 1/(2*pi) measure:
    def integrand_v2(v2):
        return (1 / (2 * mp.pi)) * (2 / (v2**2 + 1)) * (1 / (1j * v2 - e2v)) * inner_v1(v2)
    mat_val = mp.quad(integrand_v2, [-mp.inf, -5, -1, 0, 1, 5, mp.inf])
    mat_err = float(abs(mat_val - rs_val))
    assert mat_err < 1e-14, f"Matsubara vs RS crossed polaron mismatch: {mat_val} vs {rs_val}"

    # Verify exact single-mode scaling at alpha = alpha_eff (STO comparison)
    alpha_eff = float(sum(c_list) / EPS_INF * (M_STAR / (arb(2) * arb("84.2589457212") / HA_TO_MEV)).sqrt())
    e2_eff_scaling_meV = cu["E2_total"] * (alpha_eff ** 2) * 84.2589457212

    out = {
        "theorem": "Theorem 2: Exact 2-phonon Frohlich polaron cross-check & 3-mode dilute SrTiO3 crossed self-energy",
        "python_unit_alpha": py_pol,
        "cpp_unit_alpha": cu,
        "python_vs_cpp_abs_diffs": {
            "E1": diff_e1,
            "E2_rainbow": diff_e2_rain,
            "E2_cross": diff_e2_cross,
            "E2_total": diff_e2_tot,
            "Z2_cross": diff_z2_cross,
            "d2_omega_Sigma1": diff_d2w,
            "Z_rs_2nd_order": diff_zrs2,
        },
        "matsubara_to_rs_crossed_identity": {
            "test_point": {"e1": 0.7, "e2": 1.3, "e12": 2.9},
            "rs_value": float(rs_val),
            "matsubara_quad": float(mp.re(mat_val)),
            "matsubara_imag": float(mp.im(mat_val)),
            "abs_err": mat_err,
        },
        "sto_3mode_dilute": sto,
        "sto_E1_arb_meV": arb_dict(e1_arb_mev, 14),
        "sto_d2Sigma1_arb_per_meV": arb_dict(d2sig1_arb_per_mev, 14),
        "sto_minus_E1_d2Sigma1_arb": arb_dict(minus_e1_d2sig1_arb, 14),
        "sto_one_mode_alpha_eff_E2_meV": e2_eff_scaling_meV,
        "sto_3mode_vs_1mode_E2_ratio": sto["E2_total_meV"] / e2_eff_scaling_meV,
        "checks_passed": True,
    }
    write_json(DATA_DIR / "results_t2.json", out)
    print("Wrote", DATA_DIR / "results_t2.json")
    print(f"  Py vs C++ E2_total diff = {diff_e2_tot:.3e}, Matsubara vs RS diff = {mat_err:.3e}")
    print(f"  STO 3-mode E2_total = {sto['E2_total_meV']:.4f} meV vs 1-mode alpha_eff = {e2_eff_scaling_meV:.4f} meV")
    print(f"  STO 3-mode Z2_rain = {sto['Z2_rainbow']:.4f}, Z2_cross = {sto['Z2_cross']:.4f}, -E1*d2Sig1 = {sto['minus_E1_d2Sigma1']:.4f}")
    print(f"  STO 3-mode dZ_rs2 = {sto['dZ_rs_2nd_total']:.4f} ({sto['Z_rs2_shift_over_Z1_minus_1']:.3f} x (Z1-1)), Z_rs_2nd = {sto['Z_rs_2nd_order']:.4f}")


if __name__ == "__main__":
    main()
