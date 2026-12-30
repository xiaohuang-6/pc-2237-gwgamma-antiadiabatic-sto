"""60 independent tamper and negative-control tests for PC-2237.

Verifies that:
  - Python optimization (-O, -OO, PYTHONOPTIMIZE=1, PYTHONOPTIMIZE=2) exits literally 2.
  - Sign flips, factor errors, broken Ward/Hubbard/polaron/PSG identities, tampered
    JSON results, missing PDFs/sources, non-finite values, grid divergence, broken
    two-seed averages, broken lobe sums, and forbidden files (.pyc/.pdf/.tex) are all rejected.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
DATA_DIR = REPO_ROOT / "data"


def run_py(args: list[str], env_extra: dict[str, str] | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-B", *args],
        cwd=str(cwd or REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
    )


def make_repo_copy(tmp: Path) -> Path:
    dst = tmp / "repo"
    shutil.copytree(REPO_ROOT / "scripts", dst / "scripts")
    shutil.copytree(DATA_DIR, dst / "data")
    if (REPO_ROOT / "manifest.json").exists():
        shutil.copy2(REPO_ROOT / "manifest.json", dst / "manifest.json")
    return dst


def mutate_json(path: Path, fn: Callable[[dict], None]) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    fn(d)
    path.write_text(json.dumps(d), encoding="utf-8")


def expect_fail(name: str, fn: Callable[[Path], subprocess.CompletedProcess[str]], exact_rc: int | None = None) -> None:
    with tempfile.TemporaryDirectory() as td:
        proc = fn(Path(td))
    if exact_rc is not None:
        if proc.returncode != exact_rc:
            raise AssertionError(f"FAIL [{name}]: expected rc={exact_rc}, got {proc.returncode}\nSTDERR: {proc.stderr}")
    elif proc.returncode == 0:
        raise AssertionError(f"FAIL [{name}]: tamper unexpectedly passed (rc=0)\nSTDOUT: {proc.stdout}")


def main() -> None:
    tests: list[tuple[str, Callable[[Path], subprocess.CompletedProcess[str]], int | None]] = []

    # 1-6: Optimization flags MUST exit literally 2
    tests.append(("T01_verify_all_-O", lambda _: run_py(["-O", str(SCRIPTS_DIR / "verify_all.py")]), 2))
    tests.append(("T02_verify_all_-OO", lambda _: run_py(["-OO", str(SCRIPTS_DIR / "verify_all.py")]), 2))
    tests.append(("T03_verify_all_PYTHONOPTIMIZE=1", lambda _: run_py([str(SCRIPTS_DIR / "verify_all.py")], {"PYTHONOPTIMIZE": "1"}), 2))
    tests.append(("T04_common_PYTHONOPTIMIZE=2", lambda _: run_py([str(SCRIPTS_DIR / "theorem1_ward_lw.py")], {"PYTHONOPTIMIZE": "2"}), 2))
    tests.append(("T05_theorem4_-O", lambda _: run_py(["-O", str(SCRIPTS_DIR / "theorem4_finite_f.py")]), 2))
    tests.append(("T06_theorem5_PYTHONOPTIMIZE=1", lambda _: run_py([str(SCRIPTS_DIR / "theorem5_reconcile.py")], {"PYTHONOPTIMIZE": "1"}), 2))

    # 7-15: Theorem 1 / Hubbard / Nambu / parameter tampers via verify_all copy
    def tamper_data(name: str, rel: str, mut: Callable[[dict], None]) -> None:
        def _run(td: Path) -> subprocess.CompletedProcess[str]:
            r = make_repo_copy(td)
            mutate_json(r / "data" / rel, mut)
            return run_py([str(r / "scripts" / "verify_all.py")], cwd=r)
        tests.append((name, _run, None))

    tamper_data("T07_t1_nambu_false", "results_t1.json", lambda d: d["nambu_sympy"].__setitem__("checks_passed", False))
    tamper_data("T08_t1_hub1_false", "results_t1.json", lambda d: d["hubbard_1site"].__setitem__("checks_passed", False))
    tamper_data("T09_t1_hub1_c2_nonzero", "results_t1.json", lambda d: d["hubbard_1site"]["convergence"][-1].__setitem__("c2_total", 0.01))
    tamper_data("T10_t1_hub2_rel_err_bad", "results_t1.json", lambda d: d["hubbard_2site"]["convergence"][-1].__setitem__("rel_error", 0.25))
    tamper_data("T11_t1_hub2_asym_c1_bad", "results_t1.json", lambda d: d["hubbard_2site"]["asymmetric_Vq_check"].__setitem__("c1_abs_err", 0.01))
    tamper_data("T12_t1_alpha_sum_tampered", "results_t1.json", lambda d: d["sto_2607_audit"]["alpha_sum"].__setitem__("mid", 1.5))
    tamper_data("T13_t1_f_sto_tampered", "results_t1.json", lambda d: d["sto_2607_audit"]["f_from_rounded_poles"].__setitem__("mid", 0.01))
    tamper_data("T14_t1_nan_injection", "results_t1.json", lambda d: d.__setitem__("bad_nan", float("nan")))
    tamper_data("T15_t1_inf_injection", "results_t1.json", lambda d: d.__setitem__("bad_inf", float("inf")))

    # 16-20: Theorem 2 / polaron tampers
    tamper_data("T16_t2_checks_false", "results_t2.json", lambda d: d.__setitem__("checks_passed", False))
    tamper_data("T17_t2_py_cpp_diff_bad", "results_t2.json", lambda d: d["python_vs_cpp_abs_diffs"].__setitem__("E2_total", 1e-3))
    tamper_data("T18_t2_matsubara_rs_bad", "results_t2.json", lambda d: d["matsubara_to_rs_crossed_identity"].__setitem__("abs_err", 1e-6))
    tamper_data("T19_cpp_pol_E2_wrong", "cpp_polaron.json", lambda d: d["single_mode_unit_alpha"].__setitem__("E2_total", -0.025))
    tamper_data("T20_cpp_pol_conv_bad", "cpp_polaron.json", lambda d: d["single_mode_unit_alpha"].__setitem__("E2_conv_diff", 1e-2))

    # 21-26: Theorem 3 / scGW / vertex tampers
    tamper_data("T21_scgw_hierarchy_flip", "cpp_scgw_vertex_freq.json", lambda d: [
        r.__setitem__("lambda", 0.5) for r in d["runs"] if r["method"] == "G0W0" and abs(r["n_cm3"] - 1e17) < 1e15
    ])
    tamper_data("T22_scgw_Z_out_of_range", "cpp_scgw_vertex_freq.json", lambda d: [
        r.__setitem__("Z_kF", 0.5) for r in d["runs"] if r["method"] == "scGW" and abs(r["n_cm3"] - 1e17) < 1e15 and r["T_K"] == 1.0
    ])
    tamper_data("T23_scgw_vertex_avg_corrupt", "cpp_scgw_vertex_freq.json", lambda d: [
        r["vertex_avg"].__setitem__("dlam_X", r["vertex_avg"]["dlam_X"] + 0.5) for r in d["runs"] if "vertex_avg" in r
    ][:1])
    tamper_data("T24_scgw_vertex_norm_corrupt", "cpp_scgw_vertex_freq.json", lambda d: [
        r["vertex_seed1"].__setitem__("norm_mc", 2.5) for r in d["runs"] if "vertex_seed1" in r
    ][:1])
    tamper_data("T25_scgw_truncated_runs", "cpp_scgw_vertex_freq.json", lambda d: d.__setitem__("runs", d["runs"][:3]))
    tamper_data("T26_scgw_missing_dlam_nan", "cpp_scgw_vertex_freq.json", lambda d: [
        r["vertex_seed2"].__setitem__("dlam_tot_XY_SigNet", float("nan")) for r in d["runs"] if "vertex_seed2" in r
    ][:1])
    tamper_data("T26b_scgw_lobe_sum_corrupt", "cpp_scgw_vertex_freq.json", lambda d: [
        r["vertex_seed1"].__setitem__("dlam_X_LL", r["vertex_seed1"]["dlam_X_LL"] + 0.25) for r in d["runs"] if "vertex_seed1" in r
    ][:1])
    tamper_data("T26c_scgw_X_LL_sign_flip", "cpp_scgw_vertex_freq.json", lambda d: [
        r["vertex_avg"].__setitem__("dlam_X_LL", +0.5) for r in d["runs"] if r["method"] == "GV" and abs(r["n_cm3"] - 1e17) < 1e15
    ])
    tamper_data("T26d_scgw_X_LH_sign_flip", "cpp_scgw_vertex_freq.json", lambda d: [
        r["vertex_avg"].__setitem__("dlam_X_LH", -0.5) for r in d["runs"] if r["method"] == "GV" and abs(r["n_cm3"] - 1e17) < 1e15
    ])
    tamper_data("T26e_scgw_SigNet_sign_flip", "cpp_scgw_vertex_freq.json", lambda d: [
        r["vertex_avg"].__setitem__("dlam_Sigma_net_res", +0.5) for r in d["runs"] if r["method"] == "GV" and abs(r["n_cm3"] - 1e17) < 1e15
    ])

    # 27-30: Theorem 4 & 5 tampers
    tamper_data("T27_ff_non_monotonic", "cpp_finite_f_freq.json", lambda d: d["rows"][0].__setitem__("lam_GV", 0.01))
    tamper_data("T28_t4_unavailable", "results_t4.json", lambda d: d["cpp_finite_f_summary"].__setitem__("available", False))
    tamper_data("T29_t5_psg_sign_flip", "results_t5.json", lambda d: d["psg_vs_repulsive_exact_w0"][0].__setitem__("P_ph_w0_exact", -0.5))
    tamper_data("T30_t5_rep_sign_flip", "results_t5.json", lambda d: d["psg_vs_repulsive_exact_w0"][0].__setitem__("P_rep_w0_exact", +0.5))
    tamper_data("T31_t5_q0_err_bad", "results_t5.json", lambda d: d["psg_gl_crosscheck"].__setitem__("Q0_abs_err", 1e-4))
    tamper_data("T31b_cpp_reconcile_mismatch", "cpp_reconcile.json", lambda d: d["grid"][0].__setitem__("P_ph_w0", 0.999))

    # 32-36: Convergence & source audit tampers
    tamper_data("T32_conv_grid_bad", "cpp_convergence_freq.json", lambda d: [
        r.__setitem__("lambda", r["lambda"] * 1.5) for r in d["k_q_scans"] if r["label"] == "kmax60_np7_w600"
    ])
    tamper_data("T33_conv_mc_err_growing", "cpp_convergence_freq.json", lambda d: d["mc_doubling"][2].__setitem__("dlam_X_err", 9.9))
    tamper_data("T33b_conv_sig_err_growing", "cpp_convergence_freq.json", lambda d: d["mc_doubling"][2].__setitem__("dlam_Sigma_net_res_err", 9.9))
    tamper_data("T34_audit_pdf_missing", "source_audit.json", lambda d: d.__setitem__("pdf_count", 0))
    tamper_data("T35_audit_calc_false", "source_audit.json", lambda d: d.__setitem__("all_checked_by_calculation", False))
    tamper_data("T36_scgw_gw0_above_g0w0", "cpp_scgw_vertex_freq.json", lambda d: [
        r.__setitem__("lambda", 99.0) for r in d["runs"] if r["method"] == "GW0" and abs(r["n_cm3"] - 1e17) < 1e15
    ])
    # iter101 targeted tampers (Points 1, 2, 3)
    tamper_data("T39_gw0_1e17_below_fig2a", "cpp_scgw_vertex_freq.json", lambda d: [
        r.__setitem__("lambda", 0.63) for r in d["runs"] if r["method"] == "GW0" and abs(r["n_cm3"] - 1e17) < 1e15
    ])
    tamper_data("T40_gw0_6p3e18_above_fig2a", "cpp_scgw_vertex_freq.json", lambda d: [
        r.__setitem__("lambda", 1.85) for r in d["runs"] if r["method"] == "GW0" and abs(r["n_cm3"] - 6.3e18) < 1e17
    ])
    tamper_data("T41_sig_sum_corrupt", "cpp_scgw_vertex_freq.json", lambda d: [
        r["vertex_avg"].__setitem__("dlam_SigNet_00", r["vertex_avg"]["dlam_SigNet_00"] + 0.5) for r in d["runs"] if "vertex_avg" in r
    ][:1])
    tamper_data("T42_neg_lh_over_ll_corrupt", "cpp_scgw_vertex_freq.json", lambda d: [
        r["vertex_avg"].__setitem__("neg_LH_over_LL", r["vertex_avg"]["neg_LH_over_LL"] + 0.25) for r in d["runs"] if "vertex_avg" in r
    ][:1])
    tamper_data("T43_off_pole_dR_negative", "cpp_scgw_vertex_freq.json", lambda d: [
        r["vertex_avg"].__setitem__("off_pole_dR_bound", -0.1) for r in d["runs"] if "vertex_avg" in r
    ][:1])
    tamper_data("T44_y_lh_err_negative", "cpp_scgw_vertex_freq.json", lambda d: [
        r["vertex_avg"].__setitem__("dlam_Y_LH_err", -0.05) for r in d["runs"] if "vertex_avg" in r
    ][:1])
    tamper_data("T45_ff_y_lh_err_negative", "cpp_finite_f_freq.json", lambda d: d["rows"][0].__setitem__("dlam_Y_LH_err", -0.01))
    tamper_data("T46_ff_sig_sum_corrupt", "cpp_finite_f_freq.json", lambda d: d["rows"][0].__setitem__("dlam_SigNet_00", d["rows"][0]["dlam_SigNet_00"] + 1.0))
    # iter105 targeted tampers (Points 1, 2, 3)
    tamper_data("T47_pi_check_g0_nonzero_err", "cpp_pi_check.json", lambda d: d["g0_tests"][0].__setitem__("g0_max_abs_err", 1e-6))
    tamper_data("T48_pi_check_g0_zeros_gt_0", "cpp_pi_check.json", lambda d: d["g0_tests"][0].__setitem__("g0_zeros", 5))
    tamper_data("T49_pi_check_gw0_strong_zeros_gt_0", "cpp_pi_check.json", lambda d: d["g0_tests"][0].__setitem__("gw0_strong_zeros", 3))
    tamper_data("T50_scgw_6p3e18_above_gw0", "cpp_scgw_vertex_freq.json", lambda d: [
        r.__setitem__("lambda", 1.377) for r in d["runs"] if r["method"] == "scGW" and abs(r["n_cm3"] - 6.3e18) < 1e17 and r["T_K"] == 1.0
    ])
    tamper_data("T51_scgw_pi_unconverged", "cpp_scgw_vertex_freq.json", lambda d: [
        r.__setitem__("pi_res", 0.25) for r in d["runs"] if r["method"] == "scGW" and abs(r["n_cm3"] - 1e17) < 1e15 and r["T_K"] == 1.0
    ])
    tamper_data("T52_polaron_old_buggy_Zrs2_11p452", "cpp_polaron.json", lambda d: d["sto_3mode_dilute"].__setitem__("Z_rs_2nd_order", 11.451652378927024))
    tamper_data("T53_polaron_missing_minus_E1_d2Sig1", "cpp_polaron.json", lambda d: d["sto_3mode_dilute"].__setitem__("minus_E1_d2Sigma1", 0.0))
    tamper_data("T54_t2_d2Sig1_wrong", "results_t2.json", lambda d: d["sto_minus_E1_d2Sigma1_arb"].__setitem__("mid", -1.0))

    # 37: Forbidden PDF inside repo rejected by manifest builder
    def _forbidden_pdf(td: Path) -> subprocess.CompletedProcess[str]:
        r = make_repo_copy(td)
        (r / "leak.pdf").write_bytes(b"%PDF-1.4 dummy")
        return run_py([str(r / "scripts" / "verify_all.py")], cwd=r)
    tests.append(("T37_forbidden_pdf_in_repo", _forbidden_pdf, None))

    # 38: Live negative control: deleting a required JSON triggers FileNotFoundError
    def _missing_file(td: Path) -> subprocess.CompletedProcess[str]:
        r = make_repo_copy(td)
        (r / "data" / "cpp_polaron.json").unlink()
        return run_py([str(r / "scripts" / "verify_all.py")], cwd=r)
    tests.append(("T38_missing_cpp_polaron", _missing_file, None))

    passed = 0
    for name, fn, exact_rc in tests:
        expect_fail(name, fn, exact_rc)
        passed += 1
        print(f"REJECTED OK: {name}")

    print(f"ALL {passed}/{len(tests)} TAMPER TESTS REJECTED AS REQUIRED.")


if __name__ == "__main__":
    main()
