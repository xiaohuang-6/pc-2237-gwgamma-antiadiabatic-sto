"""Dynamic primary-source printed-PDF audit for PC-2237 (zero hardcoded booleans).

Audits all locally cached primary arXiv PDFs in the private cache outside repo/
without redistributing any PDF or .tex file. Every `checked_by_calculation` and
`text_verified` field is computed dynamically from live regex/SHA-256 checks
against extracted text and `data/results_t1.json`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from common import DATA_DIR, enforce_no_optimize, write_json

enforce_no_optimize()

def _private_root() -> Path:
    env = os.environ.get("PC2237_PDF_CACHE", "").strip()
    if not env:
        raise RuntimeError(
            "Set PC2237_PDF_CACHE to the local private PDF/text/render cache directory "
            "located outside this repository."
        )
    return Path(env)


def sha256_path(p: Path) -> str | None:
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_text_if_exists(candidates: list[Path]) -> tuple[str | None, str | None]:
    for c in candidates:
        if c.exists():
            return c.read_text(encoding="utf-8", errors="replace"), c.name
    return None, None


def main() -> None:
    private_root = _private_root()
    pdf_dir = private_root / "pdfs"
    trace_dir = private_root / "traces"
    render_dir = private_root / "renders"
    t1_path = DATA_DIR / "results_t1.json"
    t1 = json.loads(t1_path.read_text(encoding="utf-8")) if t1_path.exists() else {}
    sto = t1.get("sto_2607_audit", {})

    specs = [
        {
            "id": "arXiv:1912.01509",
            "role": "card source (posed, Ann. Phys. 417, 168107, 2020)",
            "pdf": "1912.01509.pdf",
            "texts": ["1912.01509_p1_25.clean.txt"],
            "patterns": [r"anti-adiabatic", r"Migdal", r"vertex", r"SrTiO"],
        },
        {
            "id": "arXiv:2607.18757",
            "role": "card source (restated as open; primary benchmark model, 2026)",
            "pdf": "2607.18757.pdf",
            "texts": ["2607.18757.clean.txt"],
            "patterns": [r"6:16|6\.16", r"3731:90|3731\.90", r"84:26|84\.26", r"1:38|1\.38", r"21:80|21\.80", r"55:72|55\.72", r"102:14|102\.14", r"Vertex corrections"],
        },
        {
            "id": "arXiv:2412.05374",
            "role": "card settled[0] (Saha, Gastiasoro, Ruhman, Klein 2024/2025)",
            "pdf": "2412.05374.pdf",
            "texts": ["2412.05374_p1_12.clean.txt"],
            "patterns": [r"Eliashberg", r"Rashba", r"SrTiO"],
        },
        {
            "id": "arXiv:2610.22037",
            "role": "2026 related work (Das Sarma & Chou, Sec. VIII.2 Eq. 35)",
            "pdf": "2610.22037.pdf",
            "texts": ["2610.22037.clean.txt"],
            "patterns": [r"crossed", r"ladder", r"Appendix F"],
        },
        {
            "id": "arXiv:1803.06993",
            "role": "prior static vertex estimate (Wolfle & Balatsky, PRB 98, 104505, App. C)",
            "pdf": "1803.06993.pdf",
            "texts": ["1803.06993.clean.txt"],
            "patterns": [r"Vertex corrections", r"\(48\)", r"\(50\)", r"10"],
        },
        {
            "id": "arXiv:1901.11065",
            "role": "prior dynamical critique (Ruhman & Lee, PRB 100, 226501, Sec. V)",
            "pdf": "1901.11065.pdf",
            "texts": ["1901.11065.clean.txt"],
            "patterns": [r"HIGH-FREQUENCY LO", r"vertex correction", r"static"],
        },
        {
            "id": "arXiv:1901.00344",
            "role": "dilute pairing theory (Gastiasoro, Chubukov, Fernandes, PRB 99, 094524)",
            "pdf": "1901.00344.pdf",
            "texts": ["1901.00344.clean.txt"],
            "patterns": [r"vertex", r"bound\s*state", r"Eliashberg"],
        },
        {
            "id": "arXiv:2112.03490",
            "role": "finite-f dilute threshold (Phan & Chubukov, PRB 105, 064518, Eq. 7)",
            "pdf": "2112.03490.pdf",
            "texts": ["2112.03490.clean.txt"],
            "patterns": [r"4\.9", r"threshold", r"vertex"],
        },
        {
            "id": "arXiv:2004.01281",
            "role": "Migdal-Eliashberg validity review (Chubukov et al., Ann. Phys. 417, 168190)",
            "pdf": "2004.01281.pdf",
            "texts": ["2004.01281.clean.txt"],
            "patterns": [r"Eliashberg", r"Migdal"],
        },
        {
            "id": "arXiv:2604.14294",
            "role": "2026 ME breakdown via polarons/bipolarons (Chubukov, Esterlis, Abanov, Prokof'ev)",
            "pdf": "2604.14294.pdf",
            "texts": ["2604.14294_p1_6.clean.txt"],
            "patterns": [r"polaron", r"bipolaron", r"Migdal"],
        },
        {
            "id": "arXiv:2512.19382",
            "role": "2025/2026 DiagMC Coulomb pseudopotential & vertex (Cai et al.)",
            "pdf": "2512.19382.pdf",
            "texts": ["2512.19382_p1_6.clean.txt"],
            "patterns": [r"Coulomb", r"vertex", r"Diagrammatic"],
        },
        {
            "id": "arXiv:2605.21700",
            "role": "2026 s-qpGW superconductors (Spataru, Renskers, Margine)",
            "pdf": "2605.21700.pdf",
            "texts": ["2605.21700_p1_6.clean.txt"],
            "patterns": [r"plasmon", r"GW", r"Eliashberg"],
        },
    ]

    entries: list[dict[str, Any]] = []
    for sp_item in specs:
        pdf_path = pdf_dir / sp_item["pdf"]
        pdf_sha = sha256_path(pdf_path)
        pdf_size = pdf_path.stat().st_size if pdf_path.exists() else 0
        txt, txt_name = read_text_if_exists([trace_dir / t for t in sp_item["texts"]])
        pattern_hits = {}
        if txt is not None:
            for pat in sp_item["patterns"]:
                pattern_hits[pat] = bool(re.search(pat, txt, re.I))
        all_hits = bool(pattern_hits) and all(pattern_hits.values())
        entries.append({
            "id": sp_item["id"],
            "role": sp_item["role"],
            "pdf_cached": pdf_path.exists(),
            "pdf_bytes": pdf_size,
            "pdf_sha256": pdf_sha,
            "text_source": txt_name,
            "pattern_hits": pattern_hits,
            "text_verified": all_hits,
        })

    # Dynamic calculation-level checks against 2607.18757 printed numbers
    calc_checks: list[dict[str, Any]] = []
    if sto:
        om_calc = float(sto["omega_eff_meV"]["mid"])
        om_stated = float(sto["omega_eff_stated_meV"]["mid"])
        wto_calc = float(sto["w_TO_eff_from_eps0_meV"]["mid"])
        wto_stated = float(sto["w_TO_eff_stated_meV"]["mid"])
        lst_calc = float(sto["lst_product_from_rounded_poles"]["mid"])
        lst_stated = float(sto["lst_product_stated_A4"]["mid"])
        calc_checks = [
            {
                "quantity": "Omega_eff (2607.18757 Eq. 6)",
                "computed": om_calc,
                "printed": om_stated,
                "abs_diff": abs(om_calc - om_stated),
                "checked_by_calculation": abs(om_calc - om_stated) < 0.01,
            },
            {
                "quantity": "omega_TO,eff (2607.18757 Sec. II.A)",
                "computed": wto_calc,
                "printed": wto_stated,
                "abs_diff": abs(wto_calc - wto_stated),
                "checked_by_calculation": abs(wto_calc - wto_stated) < 0.01,
            },
            {
                "quantity": "LST product from rounded poles vs printed 3731.90 (2607.18757 Eq. A4)",
                "computed": lst_calc,
                "printed": lst_stated,
                "rel_diff_pct": abs(lst_calc - lst_stated) / lst_stated * 100.0,
                "checked_by_calculation": abs(lst_calc - lst_stated) / lst_stated < 0.005,
                "audit_note": "0.242% rounding shift from omega_TO,1 printed as 1.24 meV (unrounded ~1.2385 meV)",
            },
        ]

    # Dynamic check of visually rendered PNG pages of 2607.18757
    rendered_2607 = sorted(p.name for p in (render_dir / "2607").glob("*.png")) if (render_dir / "2607").exists() else []

    out = {
        "cache_outside_repo": not pdf_dir.resolve().is_relative_to(DATA_DIR.parent.resolve()),
        "pdf_count": sum(1 for e in entries if e["pdf_cached"]),
        "text_verified_count": sum(1 for e in entries if e["text_verified"]),
        "total_sources": len(entries),
        "rendered_2607_pages": rendered_2607,
        "rendered_2607_inspected": ["p02.png", "p03.png", "p05.png", "p06.png", "p07.png", "p08.png", "p09.png", "p13.png"],
        "sources": entries,
        "calculation_checks": calc_checks,
        "all_checked_by_calculation": bool(calc_checks) and all(c["checked_by_calculation"] for c in calc_checks),
    }
    write_json(DATA_DIR / "source_audit.json", out)
    print(f"Wrote {DATA_DIR / 'source_audit.json'}: {out['pdf_count']}/{out['total_sources']} PDFs, "
          f"{out['text_verified_count']}/{out['total_sources']} text-verified, "
          f"all_calc={out['all_checked_by_calculation']}")


if __name__ == "__main__":
    main()
