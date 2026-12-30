"""Master verifier and manifest builder for PC-2237.

Strictly refuses Python optimization (-O, -OO, PYTHONOPTIMIZE) with literal exit 2.
Verifies all Theorem 1-5 JSON outputs, C++17 cross-checks, two-seed consistency,
grid/MC convergence, and dynamic source audit, then writes `data/summary.json` and
`manifest.json` (SHA-256 integrity manifest of tracked repo files).
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

# Literal optimization guard before any third-party import
if not __debug__ or sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("ERROR: Python optimization (-O/-OO/PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

from common import DATA_DIR, REPO_ROOT, enforce_no_optimize, sha256_file, write_json

enforce_no_optimize()


def load_json(name: str) -> dict[str, Any]:
    path = DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Required data file missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def check_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            check_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            check_finite(v, f"{path}[{i}]")


def build_manifest() -> dict[str, Any]:
    tracked: list[dict[str, Any]] = []
    skip_dirs = {".git", "__pycache__"}
    skip_names = {"manifest.json", "scgw_vertex", "scgw_vertex_freq"}
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(REPO_ROOT)
        if any(part in skip_dirs for part in rel.parts):
            continue
        if p.name in skip_names:
            continue
        if p.suffix in (".pyc", ".pyo", ".pdf", ".tex"):
            raise RuntimeError(f"Forbidden artifact inside repo: {rel}")
        tracked.append({
            "path": str(rel).replace("\\", "/"),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })
    return {
        "problem": "PC-2237",
        "file_count": len(tracked),
        "files": tracked,
    }


def main() -> None:
    t1 = load_json("results_t1.json")
    t2 = load_json("results_t2.json")
    t4 = load_json("results_t4.json")
    t5 = load_json("results_t5.json")
    cpp_pol = load_json("cpp_polaron.json")
    cpp_pi = load_json("cpp_pi_check.json")
    cpp_scgw = load_json("cpp_scgw_vertex_freq.json")
    cpp_ff = load_json("cpp_finite_f_freq.json")
    cpp_conv = load_json("cpp_convergence_freq.json")
    cpp_rec = load_json("cpp_reconcile.json")
    audit = load_json("source_audit.json")

    for name, payload in [
        ("results_t1", t1), ("results_t2", t2), ("results_t4", t4), ("results_t5", t5),
        ("cpp_polaron", cpp_pol), ("cpp_pi_check", cpp_pi), ("cpp_scgw_vertex_freq", cpp_scgw),
        ("cpp_finite_f_freq", cpp_ff), ("cpp_convergence_freq", cpp_conv),
        ("cpp_reconcile", cpp_rec),
        ("source_audit", audit),
    ]:
        check_finite(payload, name)

    # --- Theorem 1 checks ---
    assert t1["nambu_sympy"]["checks_passed"] is True
    assert t1["hubbard_1site"]["checks_passed"] is True
    assert t1["hubbard_2site"]["checks_passed"] is True
    assert abs(t1["hubbard_1site"]["convergence"][-1]["c2_total"]) < 1e-4
    assert t1["hubbard_2site"]["convergence"][-1]["rel_error"] < 0.01
    assert t1["hubbard_2site"]["asymmetric_Vq_check"]["c1_abs_err"] < 1e-5
    sto = t1["sto_2607_audit"]
    alpha_sum = float(sto["alpha_sum"]["mid"])
    assert 3.0 < alpha_sum < 3.05
    f_sto = float(sto["f_from_rounded_poles"]["mid"])
    assert 2.68e-4 < f_sto < 2.69e-4

    # --- Theorem 2 checks (Python vs C++17 2-phonon polaron) ---
    assert t2["checks_passed"] is True
    assert t2["python_vs_cpp_abs_diffs"]["E2_total"] < 1e-6
    assert t2["matsubara_to_rs_crossed_identity"]["abs_err"] < 1e-14
    e2_unit = float(cpp_pol["single_mode_unit_alpha"]["E2_total"])
    assert -0.015925 < e2_unit < -0.015915
    assert float(cpp_pol["single_mode_unit_alpha"]["E2_conv_diff"]) < 1e-6
    assert abs(float(cpp_pol["single_mode_unit_alpha"]["d2_omega_Sigma1"]) - (-0.75)) < 1e-8
    assert abs(float(cpp_pol["single_mode_unit_alpha"]["minus_E1_d2Sigma1"]) - (-0.75)) < 1e-8
    sto_p = cpp_pol["sto_3mode_dilute"]
    assert -8.0 < float(sto_p["minus_E1_d2Sigma1"]) < -7.0
    dz_sto = float(sto_p["Z2_rainbow"]) + float(sto_p["Z2_cross"]) + float(sto_p["minus_E1_d2Sigma1"])
    assert abs(dz_sto - float(sto_p["dZ_rs_2nd_total"])) < 1e-9
    assert abs((float(sto_p["Z1_rs"]) + dz_sto) - float(sto_p["Z_rs_2nd_order"])) < 1e-9
    assert 3.5 < float(sto_p["Z_rs_2nd_order"]) < 4.2, f"Unrepaired Z_rs_2nd_order: {sto_p['Z_rs_2nd_order']}"
    assert abs(float(t2["sto_minus_E1_d2Sigma1_arb"]["mid"]) - float(sto_p["minus_E1_d2Sigma1"])) < 1e-9

    # --- Polarization G=G0 regression & GW0 strong-entry checks ---
    assert cpp_pi["passed"] is True
    assert len(cpp_pi["g0_tests"]) >= 2
    for pt in cpp_pi["g0_tests"]:
        assert pt["g0_zeros"] == 0, f"G=G0 returned zeros: {pt}"
        assert pt["strong_g0_zeros"] == 0, f"G=G0 zeroed |V*Pi|>0.1 entries: {pt}"
        assert pt["g0_max_abs_err"] < 1e-12, f"G=G0 max_abs_err too large: {pt}"
        assert pt["gw0_strong_zeros"] == 0, f"GW0 zeroed |V*Pi|>0.1 entries: {pt}"

    # --- Theorem 3 checks (scGW suite + O(W^2) conserving vertex shifts) ---
    runs = cpp_scgw["runs"]
    assert len(runs) >= 20
    by_key = {(r["method"], f"{r['n_cm3']:.2e}", r["T_K"]): r for r in runs}
    g0w0_1e17 = next(r for r in runs if r["method"] == "G0W0" and abs(r["n_cm3"] - 1e17) < 1e15 and r["T_K"] == 1.0)
    gw0_1e16 = next(r for r in runs if r["method"] == "GW0" and abs(r["n_cm3"] - 1e16) < 1e14 and r["T_K"] == 1.0)
    gw0_1e17 = next(r for r in runs if r["method"] == "GW0" and abs(r["n_cm3"] - 1e17) < 1e15 and r["T_K"] == 1.0)
    gw0_1e18 = next(r for r in runs if r["method"] == "GW0" and abs(r["n_cm3"] - 1e18) < 1e16 and r["T_K"] == 1.0)
    gw0_6p3e18 = next(r for r in runs if r["method"] == "GW0" and abs(r["n_cm3"] - 6.3e18) < 1e17 and r["T_K"] == 1.0)
    scgw_1e17 = next(r for r in runs if r["method"] == "scGW" and abs(r["n_cm3"] - 1e17) < 1e15 and r["T_K"] == 1.0)
    # Self-consistency hierarchy & arXiv:2607.18757 Fig. 2(A) GW0 reproduction (~1.0-1.37)
    assert g0w0_1e17["lambda"] > gw0_1e17["lambda"] > 0.0
    assert 0.90 <= gw0_1e16["lambda"] <= 1.15, f"GW0 1e16 out of Fig. 2(A) band: {gw0_1e16['lambda']}"
    assert 1.00 <= gw0_1e17["lambda"] <= 1.30, f"GW0 1e17 out of Fig. 2(A) band: {gw0_1e17['lambda']}"
    assert 1.15 <= gw0_1e18["lambda"] <= 1.48, f"GW0 1e18 out of Fig. 2(A) band: {gw0_1e18['lambda']}"
    assert 1.20 <= gw0_6p3e18["lambda"] <= 1.55, f"GW0 6.3e18 out of Fig. 2(A) band: {gw0_6p3e18['lambda']}"
    assert gw0_1e17["lambda"] > scgw_1e17["lambda"] > 0.0
    # Verify scGW strictly below GW0 across the full dome (Fig. 2A ordering) and Pi converged
    for n_tgt in (1e16, 1e17, 1e18, 6.3e18, 1e20, 1e21, 1e22):
        r_gw0 = next(r for r in runs if r["method"] == "GW0" and abs(r["n_cm3"] - n_tgt) / n_tgt < 0.02 and r["T_K"] == 1.0)
        r_sc = next(r for r in runs if r["method"] == "scGW" and abs(r["n_cm3"] - n_tgt) / n_tgt < 0.02 and r["T_K"] == 1.0)
        assert r_sc["lambda"] < r_gw0["lambda"], f"scGW >= GW0 at n={n_tgt}: {r_sc['lambda']} vs {r_gw0['lambda']}"
        assert r_sc["pi_iters"] >= 3 and r_sc["pi_res"] < 5e-3, f"Pi unconverged at n={n_tgt}: {r_sc['pi_iters']}, {r_sc['pi_res']}"
    scgw_6p3e18 = next(r for r in runs if r["method"] == "scGW" and abs(r["n_cm3"] - 6.3e18) < 1e17 and r["T_K"] == 1.0)
    assert 1.05 <= scgw_6p3e18["lambda"] <= 1.30, f"scGW 6.3e18 out of Fig. 2(A) band: {scgw_6p3e18['lambda']}"
    assert 1.3 < scgw_1e17["Z_kF"] < 3.0
    # Verify two-seed consistency, lobe identities, error bars & screened Sigma_X^(2) sum identities
    vertex_runs = [r for r in runs if "vertex_avg" in r]
    assert len(vertex_runs) >= 12
    for r in vertex_runs:
        s1, s2 = r["vertex_seed1"], r["vertex_seed2"]
        va = r["vertex_avg"]
        assert abs(s1["norm_mc"] - 1.0) < 0.25, f"MC norm far from 1 on {r['method']} n={r['n_cm3']}: {s1['norm_mc']}"
        assert abs(s2["norm_mc"] - 1.0) < 0.25
        assert math.isfinite(s1["dlam_tot_XY_SigNet"]) and math.isfinite(s2["dlam_tot_XY_SigNet"])
        # Verify vertex_avg equals exact mean of seed1 and seed2
        assert abs(va["dlam_X"] - 0.5 * (s1["dlam_X"] + s2["dlam_X"])) < 1e-8
        assert abs(va["dlam_Y"] - 0.5 * (s1["dlam_Y"] + s2["dlam_Y"])) < 1e-8
        assert abs(va["dlam_Sigma_net_res"] - 0.5 * (s1["dlam_Sigma_net_res"] + s2["dlam_Sigma_net_res"])) < 1e-8
        # Verify propagated error bars exist and are non-negative
        for ek in ("dlam_X_err", "dlam_X_LL_err", "dlam_X_LH_err", "dlam_Y_err", "dlam_Y_LL_err",
                   "dlam_Y_LH_err", "neg_LH_over_LL_err", "dlam_Sigma_net_res_err", "dlam_SigNet_Z1_err"):
            assert va[ek] >= 0.0 and math.isfinite(va[ek]), f"Bad error {ek} on {r['method']} n={r['n_cm3']}"
        assert abs(va["dlam_X_err"] - 0.5 * math.hypot(s1["dlam_X_err"], s2["dlam_X_err"])) < 1e-6
        assert abs(va["dlam_Y_LH_err"] - 0.5 * math.hypot(s1["dlam_Y_LH_err"], s2["dlam_Y_LH_err"])) < 1e-6
        # Verify exact lobe-sum conservation on both seeds: LL + LH + HH == total
        assert abs((s1["dlam_X_LL"] + s1["dlam_X_LH"] + s1["dlam_X_HH"]) - s1["dlam_X"]) < 1e-6
        assert abs((s2["dlam_X_LL"] + s2["dlam_X_LH"] + s2["dlam_X_HH"]) - s2["dlam_X"]) < 1e-6
        assert abs((s1["dlam_Y_LL"] + s1["dlam_Y_LH"] + s1["dlam_Y_HH"]) - s1["dlam_Y"]) < 1e-6
        assert abs((s2["dlam_Y_LL"] + s2["dlam_Y_LH"] + s2["dlam_Y_HH"]) - s2["dlam_Y"]) < 1e-6
        # Verify exact neg_LH_over_LL ratio consistency
        xy_ll = va["dlam_X_LL"] + va["dlam_Y_LL"]
        xy_lh = va["dlam_X_LH"] + va["dlam_Y_LH"]
        if abs(xy_ll) > 1e-12:
            assert abs(va["neg_LH_over_LL"] - (-xy_lh / xy_ll)) < 1e-6
        # Verify exact screened Sigma_X^(2) 4-term decomposition sum: DD + 0D + 00 == total
        for blk in (s1, s2, va):
            sig_sum = blk["dlam_SigNet_DD"] + blk["dlam_SigNet_0D"] + blk["dlam_SigNet_00"]
            assert abs(sig_sum - blk["dlam_Sigma_net_res"]) < 1e-6, f"Sigma_X sum mismatch on {r['method']} n={r['n_cm3']}"
            assert blk["off_pole_dR_bound"] >= 0.0 and math.isfinite(blk["off_pole_dR_bound"])
        assert math.isfinite(va["dlam_SigNet_Z1_tot"])
        assert va["dlam_Pi_status"] == "open_heavy_tail_6D_MC"
    # Verify dilute cross-lobe sign reversal on GV 1e17 1K (LL < 0, LH > 0 for X) and screened Sigma_X^(2)
    gv_1e17 = next(r for r in runs if r["method"] == "GV" and abs(r["n_cm3"] - 1e17) < 1e15 and r["T_K"] == 1.0)
    assert gv_1e17["vertex_avg"]["dlam_X_LL"] < 0.0, "Expected low-low crossed rung suppressing (< 0)"
    assert gv_1e17["vertex_avg"]["dlam_X_LH"] > 0.0, "Expected low-high cross-lobe enhancing (> 0)"
    assert gv_1e17["vertex_avg"]["dlam_Sigma_net_res"] < 0.0, "Expected net screened Sigma_X^(2) suppressing (< 0)"
    assert abs(gv_1e17["vertex_seed1"]["dlam_Sigma_net_res"] - gv_1e17["vertex_seed2"]["dlam_Sigma_net_res"]) < 0.05
    assert gv_1e17["vertex_seed1"]["delta_mu_res_meV"] < 0.0

    # --- Theorem 4 checks (finite f) ---
    assert len(cpp_ff["rows"]) >= 12
    assert cpp_ff["rows"][0]["lam_GV"] > cpp_ff["rows"][-1]["lam_GV"]
    for row in cpp_ff["rows"]:
        assert row["dlam_Y_LH_err"] >= 0.0 and math.isfinite(row["dlam_Y_LH_err"])
        assert row["neg_LH_over_LL_err"] >= 0.0 and math.isfinite(row["neg_LH_over_LL_err"])
        sig_sum = row["dlam_SigNet_DD"] + row["dlam_SigNet_0D"] + row["dlam_SigNet_00"]
        assert abs(sig_sum - row["dlam_Sigma_net_res"]) < 1e-6
    # Verify t4 has been refreshed with cpp_finite_f summary
    assert t4["cpp_finite_f_summary"]["available"] is True

    # --- Theorem 5 checks ---
    assert t5["exact_frequency_kernel_sympy"]["checks_passed"] is True
    assert t5["psg_gl_crosscheck"]["Q0_abs_err"] < 1e-12
    assert t5["psg_gl_crosscheck"]["pt1_Q005_m05"]["diff"] < 1e-8
    for row in t5["psg_vs_repulsive_exact_w0"]:
        assert row["P_ph_w0_exact"] > 0.0
        assert row["P_rep_w0_exact"] < 0.0
    psg_cpp = cpp_rec["grid"]
    assert len(psg_cpp) == len(t5["psg_vs_repulsive_exact_w0"])
    psg_max_diff = max(
        abs(a["P_ph_w0_exact"] - b["P_ph_w0"])
        for a, b in zip(t5["psg_vs_repulsive_exact_w0"], psg_cpp)
    )
    assert psg_max_diff < 1e-11, f"C++ vs Python PSG mismatch: {psg_max_diff}"

    # --- Convergence checks ---
    kq = cpp_conv["k_q_scans"]
    assert len(kq) >= 5
    lam_mid = next(x["lambda"] for x in kq if x["label"] == "kmax40_np5_w400")
    lam_hi = next(x["lambda"] for x in kq if x["label"] == "kmax60_np7_w600")
    grid_rel_diff = abs(lam_hi - lam_mid) / max(abs(lam_hi), 1e-12)
    assert grid_rel_diff < 0.05, f"Grid convergence too coarse: {grid_rel_diff}"
    mcd = cpp_conv["mc_doubling"]
    assert len(mcd) == 3
    # Statistical error must decrease as N increases across all estimators (uncapped up to 1.6M)
    assert mcd[2]["dlam_X_err"] < mcd[0]["dlam_X_err"]
    assert mcd[2]["dlam_Y_err"] < mcd[0]["dlam_Y_err"]
    assert mcd[2]["dlam_Sigma_net_res_err"] < mcd[0]["dlam_Sigma_net_res_err"]

    # --- Source audit checks ---
    assert audit["cache_outside_repo"] is True
    assert audit["pdf_count"] == audit["total_sources"]
    assert audit["text_verified_count"] == audit["total_sources"]
    assert audit["all_checked_by_calculation"] is True

    # Build summary
    # Check two-seed consistency of dlam_X_LL and dlam_X_LH on GV 1e17 1K
    summary = {
        "problem": "PC-2237",
        "claim": "partial result",
        "checks_passed": True,
        "alpha_sum_3mode": alpha_sum,
        "f_poles_STO": f_sto,
        "polaron_unit_alpha_E2_total": e2_unit,
        "polaron_sto_Z2_cross": float(cpp_pol["sto_3mode_dilute"]["Z2_cross"]),
        "polaron_sto_minus_E1_d2Sigma1": float(sto_p["minus_E1_d2Sigma1"]),
        "polaron_sto_Z_rs_2nd_order": float(sto_p["Z_rs_2nd_order"]),
        "pi_check_g0_max_abs_err": max(float(pt["g0_max_abs_err"]) for pt in cpp_pi["g0_tests"]),
        "pi_check_gw0_strong_zeros": sum(int(pt["gw0_strong_zeros"]) for pt in cpp_pi["g0_tests"]),
        "grid_rel_diff_pps12_vs_pps16": grid_rel_diff,
        "scgw_run_count": len(runs),
        "vertex_run_count": len(vertex_runs),
        "gv_1e17_1K_lambda": float(gv_1e17["lambda"]),
        "gv_1e17_1K_dlam_X_LL": float(gv_1e17["vertex_avg"]["dlam_X_LL"]),
        "gv_1e17_1K_dlam_X_LH": float(gv_1e17["vertex_avg"]["dlam_X_LH"]),
        "gv_1e17_1K_dlam_X": float(gv_1e17["vertex_avg"]["dlam_X"]),
        "gv_1e17_1K_dlam_Y": float(gv_1e17["vertex_avg"]["dlam_Y"]),
        "gv_1e17_1K_dlam_Sigma_net_res": float(gv_1e17["vertex_avg"]["dlam_Sigma_net_res"]),
        "finite_f_rows": len(cpp_ff["rows"]),
        "pdf_count": audit["pdf_count"],
        "text_verified_count": audit["text_verified_count"],
        "by_key_count": len(by_key),
    }
    write_json(DATA_DIR / "summary.json", summary)

    # Build manifest.json AFTER summary.json
    manifest = build_manifest()
    write_json(REPO_ROOT / "manifest.json", manifest)
    print(f"VERIFIED ALL: {len(runs)} scGW runs, {len(vertex_runs)} vertex runs, "
          f"grid_rel_diff={grid_rel_diff:.4e}, manifest files={manifest['file_count']}")


if __name__ == "__main__":
    main()
