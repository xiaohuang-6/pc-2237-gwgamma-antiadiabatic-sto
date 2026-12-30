"""Common strict guards, 80-dps Arb helpers, and SrTiO3 model constants.

Refuses Python optimization (-O, -OO, PYTHONOPTIMIZE) with literal exit code 2.
All constants are taken verbatim from Cui, Sous, Millis, & Reichman (2026),
arXiv:2607.18757, Eqs. (1)-(6) and (A3)-(A4), plus CODATA 2018 atomic-unit
conversions.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any


def enforce_no_optimize() -> None:
    """Exit with literal status 2 if Python optimization is enabled."""
    if not __debug__ or sys.flags.optimize != 0:
        sys.stderr.write(
            "ERROR: Python optimization (-O/-OO/PYTHONOPTIMIZE) is forbidden.\n"
        )
        sys.exit(2)
    env_opt = os.environ.get("PYTHONOPTIMIZE", "")
    if env_opt not in ("", "0"):
        sys.stderr.write(
            f"ERROR: PYTHONOPTIMIZE={env_opt!r} is forbidden.\n"
        )
        sys.exit(2)


enforce_no_optimize()

from flint import arb, ctx  # noqa: E402

ctx.dps = 80

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

# CODATA 2018 exact/stated conversion constants (matching #3857 and standard atomic units)
HA_TO_MEV = arb("27211.386245988")
HA_TO_EV = arb("27.211386245988")
BOHR_TO_CM = arb("5.29177210903e-9")
KB_MEV_PER_K = arb("0.08617333262145")

# Cui, Sous, Millis, Reichman (arXiv:2607.18757), Eqs. (1)-(4) & (A3)-(A4)
M_STAR = arb("2.1")
EPS_INF = arb("6.16")
EPS_0_STATED = arb("2.3e4")
LST_PRODUCT_STATED = arb("3731.90")
W_TO_MEV = [arb("1.24"), arb("22.39"), arb("73.24")]
W_LO_MEV = [arb("21.80"), arb("55.72"), arb("102.14")]
OMEGA_EFF_STATED_MEV = arb("84.26")
W_TO_EFF_STATED_MEV = arb("1.38")

# Standard representative densities spanning dilute -> dome -> overdoped
DENSITIES_CM3 = [
    "1.6e13",
    "1e16",
    "1e17",
    "1e18",
    "6.3e18",
    "3.2e19",
    "1.6e20",
    "4e20",
    "1e21",
    "4e21",
    "1e22",
    "1e23",
]


def arb_dict(x: arb, digits: int = 16) -> dict[str, Any]:
    """Serialize an Arb ball with midpoint and rigorous radius bound."""
    mid = float(x.mid())
    rad = float(x.rad())
    return {
        "str": x.str(digits),
        "mid": mid,
        "rad": rad,
    }


def partial_fractions_three_mode(
    w_to: list[arb] | None = None,
    w_lo: list[arb] | None = None,
) -> tuple[arb, list[arb]]:
    """Return (f_poles, [C_1, C_2, C_3]) for F_3(iv) = f + sum_j C_j v^2/(v^2+w_LO,j^2)."""
    if w_to is None:
        w_to = W_TO_MEV
    if w_lo is None:
        w_lo = W_LO_MEV
    if len(w_to) != len(w_lo):
        raise ValueError("TO and LO mode counts must match")
    f_val = arb(1)
    for lo, to in zip(w_lo, w_to):
        f_val *= (to / lo) ** 2
    coeffs: list[arb] = []
    for j in range(len(w_lo)):
        num = arb(1)
        den = w_lo[j] ** 2
        for i in range(len(w_lo)):
            num *= w_lo[j] ** 2 - w_to[i] ** 2
            if i != j:
                den *= w_lo[j] ** 2 - w_lo[i] ** 2
        coeffs.append(num / den)
    # Rigorous identity check: f + sum C_j == 1
    assert (f_val + sum(coeffs) - arb(1)).abs_upper() < arb("1e-70")
    for c in coeffs:
        assert c > arb(0)
    return f_val, coeffs


def density_scales(n_cm3_str: str) -> dict[str, arb]:
    """Compute k_F (a0^-1), E_F (meV), omega_pl (meV), q_TF (a0^-1), E_TF (meV)."""
    n_au = arb(n_cm3_str) * (BOHR_TO_CM ** 3)
    kf = (arb(3) * arb.pi() ** 2 * n_au) ** (arb(1) / arb(3))
    ef_ha = kf ** 2 / (arb(2) * M_STAR)
    w_pl_ha = (arb(4) * arb.pi() * n_au / (EPS_INF * M_STAR)).sqrt()
    q_tf2 = arb(4) * M_STAR * kf / (arb.pi() * EPS_INF)
    q_tf = q_tf2.sqrt()
    e_tf_ha = q_tf2 / (arb(2) * M_STAR)
    return {
        "n_au": n_au,
        "kf": kf,
        "ef_mev": ef_ha * HA_TO_MEV,
        "w_pl_mev": w_pl_ha * HA_TO_MEV,
        "q_tf": q_tf,
        "e_tf_mev": e_tf_ha * HA_TO_MEV,
        "rs_eff": (arb(3) / (arb(4) * arb.pi() * n_au)) ** (arb(1) / arb(3)) * M_STAR / EPS_INF,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")
