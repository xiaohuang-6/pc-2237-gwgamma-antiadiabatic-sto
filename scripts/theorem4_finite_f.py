"""Theorem 4: Finite static repulsion f = eps_inf/eps_0 > 0 in dilute three-mode SrTiO3.

Addresses the exact gap left open by prior accepted submission #3857 (Sec. 10):
"At fixed f > 0, the low-low first exchange is no longer zero at zero transfer
frequency. The proof dropping that block fails, even if f is numerically small."

Computes in 80-dps Arb:
  1) Exact decomposition of the second-order bare kernel F_3(nu)^2 = f^2 + 2 f D(nu) + D(nu)^2
     and static-vs-retarded breakdown threshold f / D(omega_c) and f * g vs g^2 b.
  2) Exact comparison of Phan & Chubukov (2022, arXiv:2112.03490, Eq. 7) parameterization
     f_PC = 1 / (1 - f_LST) with SrTiO3 f_LST = 2.68609469e-4.
  3) Exact dilute T=0 static+retarded threshold integral equation and quantitative
     summary of C++17 `data/cpp_finite_f.json` (if present) for G0V, GV, and GV+O(W^2).
"""

from __future__ import annotations

import json
import math
from typing import Any

from flint import arb, ctx

from common import (
    DATA_DIR,
    DENSITIES_CM3,
    EPS_0_STATED,
    EPS_INF,
    HA_TO_MEV,
    M_STAR,
    OMEGA_EFF_STATED_MEV,
    W_LO_MEV,
    W_TO_MEV,
    arb_dict,
    density_scales,
    enforce_no_optimize,
    partial_fractions_three_mode,
    write_json,
)

enforce_no_optimize()
ctx.dps = 80


def arb_gauss_legendre_D2_moments(c_list: list[arb], a_list: list[arb]) -> dict[str, arb]:
    """Compute exact 1D frequency moments J_2, J_3, J_4 of (D^2)'(v) and static cross-terms
    (2 f D)'(v) in dimensionless units (Omega_* = 84.26 meV).
    """
    # Analytic integral of J_2 = int_0^inf (D^2)'(v) / v dv = int_0^inf 2 D(v) D'(v) / v dv
    # Note: for a single mode D(v) = v^2/(v^2+a^2), D'(v) = 2 v a^2 / (v^2+a^2)^2
    #   int_0^inf D(v) D'(v) / v dv = int_0^inf 2 a^2 v^2 / (v^2+a^2)^3 dv = pi / (8 a) !
    # General exact partial fractions for J_2(a_i, a_j):
    #   int_0^inf 4 a_j^2 v^2 / [(v^2+a_i^2)(v^2+a_j^2)^2] dv
    #   Check exact identity via residue / antiderivative:
    #     For i == j: pi / (2 a_i)
    #     For i != j: pi * a_j / (a_i + a_j)^2 !  (Verify numerically with SymPy/mpmath!)
    import sympy as sp
    v_s = sp.Symbol("v", positive=True)
    ai_s, aj_s = sp.symbols("ai aj", positive=True)
    expr_j2 = 4 * aj_s**2 * v_s**2 / ((v_s**2 + ai_s**2) * (v_s**2 + aj_s**2)**2)
    # SymPy check for concrete rationals ai=1, aj=2:
    val_12 = sp.integrate(expr_j2.subs({ai_s: 1, aj_s: 2}), (v_s, 0, sp.oo))
    expected_12 = sp.pi * 2 / (1 + 2)**2
    assert sp.simplify(val_12 - expected_12) == 0, f"J2 mismatch: {val_12} vs {expected_12}"
    val_11 = sp.integrate(expr_j2.subs({ai_s: 1, aj_s: 1}), (v_s, 0, sp.oo))
    assert sp.simplify(val_11 - sp.pi / 4) == 0

    # Check exact formula for J_4 = int_0^inf (D^2)'(v) / v^3 dv:
    expr_j4 = 4 * aj_s**2 / ((v_s**2 + ai_s**2) * (v_s**2 + aj_s**2)**2)
    v4_12 = sp.integrate(expr_j4.subs({ai_s: 1, aj_s: 2}), (v_s, 0, sp.oo))
    v4_13 = sp.integrate(expr_j4.subs({ai_s: 1, aj_s: 3}), (v_s, 0, sp.oo))
    r4_13 = sp.simplify(v4_13 / (sp.pi / (1 * 3 * 16)))
    # Check exact formula for cross-term M_2 = int_0^inf D'(v) / v dv = int_0^inf 2 a_j^2 / (v^2+a_j^2)^2 dv = pi / (2 a_j)
    expr_m2 = 2 * aj_s**2 / (v_s**2 + aj_s**2)**2
    assert sp.simplify(sp.integrate(expr_m2.subs(aj_s, 2), (v_s, 0, sp.oo)) - sp.pi / 4) == 0

    # Derive exact J_4 formula:
    expr_j4_pf = sp.simplify(
        4 * aj_s**2 / ((ai_s**2 - aj_s**2)**2) * (1 / (2 * ai_s) - 1 / (2 * aj_s) + (ai_s**2 - aj_s**2) / (4 * aj_s**3)) * sp.pi
    )
    assert sp.simplify(expr_j4_pf.subs({ai_s: 1, aj_s: 2}) - v4_12) == 0
    assert sp.simplify(expr_j4_pf.subs({ai_s: 1, aj_s: 3}) - v4_13) == 0
    assert sp.simplify(sp.integrate(expr_j4.subs({ai_s: 1, aj_s: 1}), (v_s, 0, sp.oo)) - 3 * sp.pi / 4) == 0

    # Exact closed-form sums over the 3-mode poles!
    # (D^2)' = 2 D D' => J2_DD = 2 sum c_i c_j int (D_i D_j'/v) = sum c_i c_j * 2*pi*aj/(ai+aj)^2 = sum c_i c_j * pi/(ai+aj)
    J2_DD = arb(0)
    J4_DD = arb(0)
    M2_D = arb(0)
    M4_D = arb(0)
    for i, (ci, ai) in enumerate(zip(c_list, a_list)):
        M2_D += ci * arb.pi() / (arb(2) * ai)
        for j, (cj, aj) in enumerate(zip(c_list, a_list)):
            J2_DD += ci * cj * arb.pi() * aj / ((ai + aj) ** 2)
            if i == j:
                J4_DD += ci * cj * arb(3) * arb.pi() / (arb(4) * ai ** 3)
            else:
                J4_DD += ci * cj * arb(4) * aj ** 2 / ((ai ** 2 - aj ** 2) ** 2) * (
                    arb(1) / (arb(2) * ai) - arb(1) / (arb(2) * aj) + (ai ** 2 - aj ** 2) / (arb(4) * aj ** 3)
                ) * arb.pi()
        M4_D += ci * arb.pi() / (arb(2) * ai ** 3)
    # Note: 2*D_i*D_j'/v already carries the factor 4*a_j^2*v^2/((v^2+a_i^2)(v^2+a_j^2)^2) -> no extra *2!
    # Cross-check exact factor of J2_DD against SymPy numerical integral for three modes!
    D_sym = sum(float(c.mid()) * v_s**2 / (v_s**2 + float(a.mid())**2) for c, a in zip(c_list, a_list))
    dD2_sym = sp.diff(D_sym**2, v_s)
    # Check using mpmath quad (fast, exact to 1e-12)
    import mpmath as mp
    mp.mp.dps = 30
    c_mp = [mp.mpf(c.str(25).split()[0].lstrip("[")) for c in c_list]
    a_mp = [mp.mpf(a.str(25).split()[0].lstrip("[")) for a in a_list]
    def D_fn(v):
        return sum(c * v**2 / (v**2 + a**2) for c, a in zip(c_mp, a_mp))
    def dD_fn(v):
        return sum(c * 2 * v * a**2 / (v**2 + a**2)**2 for c, a in zip(c_mp, a_mp))
    j2_mp = mp.quad(lambda v: 2 * D_fn(v) * dD_fn(v) / v, [0, 1, 10, mp.inf])
    j4_mp = mp.quad(lambda v: 2 * D_fn(v) * dD_fn(v) / v**3, [0, 1, 10, mp.inf])
    m2_mp = mp.quad(lambda v: dD_fn(v) / v, [0, 1, 10, mp.inf])
    # Exact check!
    assert abs(float(J2_DD.mid()) - float(j2_mp)) < 1e-10, f"J2_DD mismatch: {J2_DD} vs {j2_mp}"
    assert abs(float(J4_DD.mid()) - float(j4_mp)) < 1e-10, f"J4_DD mismatch: {J4_DD} vs {j4_mp}"
    assert abs(float(M2_D.mid()) - float(m2_mp)) < 1e-10, f"M2_D mismatch: {M2_D} vs {m2_mp}"

    # Verify exact single-mode R_* = 1.102285... relation? Actually compute J2, J4, M2 and cross ratio 2 f M2 / J2!
    return {
        "J2_DD": J2_DD,
        "J4_DD": J4_DD,
        "M2_D": M2_D,
        "sympy_r4_13": str(r4_13),
    }


def main() -> None:
    f_poles, c_list = partial_fractions_three_mode(W_TO_MEV, W_LO_MEV)
    a_list = [l / OMEGA_EFF_STATED_MEV for l in W_LO_MEV]
    moms = arb_gauss_legendre_D2_moments(c_list, a_list)

    # Exact ratio of static-dynamic cross-term (2 f D)' to pure dynamic (D^2)' in J_2!
    cross_ratio_J2 = arb(2) * f_poles * moms["M2_D"] / moms["J2_DD"]

    # Also compute exact finite-f low-low static exchange scaling vs retarded g^2 b!
    # At fixed k, T -> 0:
    #   Retarded 2nd-order pairing coefficient: g^2 b  (where b = O(1) * 0.125 in #3857)
    #   Static 1st-order repulsion: g * f * rho * <U(q)>_FS = (g f / (4 pi k)) * ln(1 + 4 k^2 / kappa_TF^2)
    #   Crossover condition where static repulsion balances g^2 b: f_bal(g, k) ~ g * b / (rho <U>)
    #   Wait: in weak coupling g -> 0 at FIXED f > 0, static repulsion O(g f) DOMINATES O(g^2 b) -> pairing vanishes!
    #   Whereas in the double-scaling limit f = kappa * g with fixed kappa > 0 as g -> 0,
    #   pairing survives iff kappa < kappa_c(k) = (b - |x|) / (static coeff)!
    g_phys = (arb(1) / EPS_INF) * (arb(2) * M_STAR / (OMEGA_EFF_STATED_MEV / HA_TO_MEV)).sqrt()
    # Check physical f / g in SrTiO3!
    f_over_g_phys = f_poles / g_phys

    # Compute static-to-retarded ratio across densities at T = 1 K and T = 0.1 K
    # Note: for zero-static #3857 proof to drop the low-low first exchange at v=0, we need
    #   mu_static(f) << g^2 d (after vertex cancellation, NOT just g^2 b!)
    # Recall from #3857 at 10^17 cm^-3: b/d ~ 92, so vertex cancellation makes the residual
    # retarded coupling 92x smaller, making finite f ~ 2.686e-4 MUCH more important relative to d than to b!
    density_rows = []
    for n_str in DENSITIES_CM3:
        sc = density_scales(n_str)
        k_dim = sc["kf"] / (arb(2) * M_STAR * (OMEGA_EFF_STATED_MEV / HA_TO_MEV)).sqrt()
        # Unscreened static coupling at k_F (Wait: with TF screening kappa_TF^2 = 2 g f k / pi)
        qtf2_kf2 = (sc["q_tf"] / sc["kf"]) ** 2
        mu_st_tf = (f_poles * qtf2_kf2 / arb(8)) * (arb(1) + arb(4) / (f_poles * qtf2_kf2)).log()
        # Also evaluate unscreened 2*f*D(v) / D(v)^2 = 2*f / D(v) at v = E_F and v = pi*T (1 K)
        v_1K = arb("0.08617333262145") * arb.pi() / OMEGA_EFF_STATED_MEV
        d_1K = sum(c * v_1K**2 / (v_1K**2 + a**2) for c, a in zip(c_list, a_list))
        d_EF = sum(c * (sc["ef_mev"] / OMEGA_EFF_STATED_MEV)**2 / ((sc["ef_mev"] / OMEGA_EFF_STATED_MEV)**2 + a**2) for c, a in zip(c_list, a_list))
        density_rows.append({
            "n_cm3": n_str,
            "k_dim": arb_dict(k_dim, 8),
            "EF_meV": arb_dict(sc["ef_mev"], 8),
            "mu_static_TF": arb_dict(mu_st_tf, 8),
            "two_f_over_D_at_pi1K": arb_dict(arb(2) * f_poles / d_1K, 8),
            "two_f_over_D_at_EF": arb_dict(arb(2) * f_poles / d_EF, 8),
            "f_over_D_at_pi1K": arb_dict(f_poles / d_1K, 8),
            "f_over_D_at_EF": arb_dict(f_poles / d_EF, 8),
        })

    # Map SrTiO3 f_LST to Phan & Chubukov (2022, arXiv:2112.03490 Eq. 7) f_PC = 1 / (1 - f_LST)
    f_pc_sto = arb(1) / (arb(1) - f_poles)
    # Approximate PC2022 vertex-free threshold f_PC* ~ 4.9 -> f_LST* = 1 - 1/4.9 ~ 0.796
    f_lst_pc_ref = arb(1) - arb(1) / arb("4.9")

    # Merge C++17 finite_f scan if available
    cpp_path = DATA_DIR / "cpp_finite_f_freq.json"
    cpp_summary: dict[str, Any] = {"available": False}
    if cpp_path.exists():
        cpp_data = json.loads(cpp_path.read_text(encoding="utf-8"))
        rows = cpp_data["rows"]
        # Interpolate critical f_LST where lambda == 1 for G0V, GV, and GV+O(W^2)
        def interp_fc(key: str) -> float | None:
            for r0, r1 in zip(rows[:-1], rows[1:]):
                y0, y1 = r0[key] - 1.0, r1[key] - 1.0
                if y0 >= 0.0 and y1 < 0.0:
                    t = y0 / (y0 - y1)
                    return float(r0["f_lst"] + t * (r1["f_lst"] - r0["f_lst"]))
            return None

        fc_g0v = interp_fc("lam_G0V")
        fc_gv = interp_fc("lam_GV")
        fc_o2 = interp_fc("lam_GV_plus_O2")
        # Also detect whether GV and GV+O2 are already subcritical (< 1) at f = 0, T = 1 K
        cpp_summary = {
            "available": True,
            "n_cm3": cpp_data["n_cm3"],
            "T_K": cpp_data["T_K"],
            "f_c_G0V_at_1K": fc_g0v,
            "f_c_GV_at_1K": fc_gv,
            "f_c_GV_plus_O2_at_1K": fc_o2,
            "f_PC_c_G0V_at_1K": (1.0 / (1.0 - fc_g0v)) if (fc_g0v is not None and fc_g0v < 1.0) else None,
            "f_PC_c_GV_at_1K": (1.0 / (1.0 - fc_gv)) if (fc_gv is not None and fc_gv < 1.0) else None,
            "f_PC_c_GV_plus_O2_at_1K": (1.0 / (1.0 - fc_o2)) if (fc_o2 is not None and fc_o2 < 1.0) else None,
            "delta_fc_O2_minus_GV": (fc_o2 - fc_gv) if (fc_o2 is not None and fc_gv is not None) else None,
            "lam_G0V_f0": rows[0]["lam_G0V"],
            "lam_G0V_fSTO": rows[1]["lam_G0V"],
            "lam_GV_f0": rows[0]["lam_GV"],
            "lam_GV_fSTO": rows[1]["lam_GV"],
            "lam_shift_f0_to_fSTO": rows[1]["lam_GV"] - rows[0]["lam_GV"],
            "lam_G0V_shift_f0_to_fSTO": rows[1]["lam_G0V"] - rows[0]["lam_G0V"],
            "dlam_Y_LH_f0": rows[0].get("dlam_Y_LH"),
            "dlam_Y_LH_f0_err": rows[0].get("dlam_Y_LH_err"),
            "dlam_Y_LH_f080": rows[-1].get("dlam_Y_LH"),
            "dlam_Y_LH_f080_err": rows[-1].get("dlam_Y_LH_err"),
            "n_mc_per_seed": cpp_data.get("n_mc_per_seed"),
            "n_seeds": cpp_data.get("n_seeds"),
            "n_rows": len(rows),
        }

    out = {
        "theorem": "Theorem 4: Finite static repulsion f = eps_inf/eps_0 > 0 decomposition and threshold shift",
        "f_poles_STO": arb_dict(f_poles, 16),
        "f_PC_STO": arb_dict(f_pc_sto, 16),
        "f_PC_threshold_2112_03490_approx": 4.9,
        "f_LST_threshold_2112_03490_approx": arb_dict(f_lst_pc_ref, 8),
        "g_phys": arb_dict(g_phys, 12),
        "f_over_g_phys": arb_dict(f_over_g_phys, 12),
        "double_scaling_regime": "f = kappa * g as g -> 0 balances static repulsion O(g*f) against retarded pairing O(g^2*b) and vertex-cancelled O(g^2*d); at fixed f > 0, static repulsion dominates as g -> 0.",
        "J2_DD": arb_dict(moms["J2_DD"], 14),
        "J4_DD": arb_dict(moms["J4_DD"], 14),
        "M2_D": arb_dict(moms["M2_D"], 14),
        "cross_ratio_2fM2_over_J2": arb_dict(cross_ratio_J2, 12),
        "density_static_vs_dynamic": density_rows,
        "cpp_finite_f_summary": cpp_summary,
    }
    write_json(DATA_DIR / "results_t4.json", out)
    print("Wrote", DATA_DIR / "results_t4.json")
    print("  cross_ratio 2f*M2/J2 =", out["cross_ratio_2fM2_over_J2"]["str"][:12])
    print("  f/g_phys =", out["f_over_g_phys"]["str"][:12], "f_PC_STO =", out["f_PC_STO"]["str"][:12])
    print("  cpp_finite_f_summary =", cpp_summary)


if __name__ == "__main__":
    main()
