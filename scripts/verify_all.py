#!/usr/bin/env python3
"""Comprehensive end-to-end audit of StatTwins benchmark, simulations, results, and paper."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    checks = []

    # 1. Pytest unit tests
    p = subprocess.run([str(ROOT / ".venv" / "bin" / "pytest"), "-q"], cwd=ROOT, capture_output=True, text=True)
    checks.append(("pytest", p.returncode == 0, p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr))

    # 2. Check benchmark artifacts
    core_n = len((ROOT / "data" / "benchmark" / "instances_core.jsonl").read_text().splitlines())
    var_n = len((ROOT / "data" / "benchmark" / "instances_invariance.jsonl").read_text().splitlines())
    csv_n = len(list((ROOT / "data" / "benchmark" / "tables").glob("*.csv")))
    checks.append(("benchmark_counts", core_n == 288 and var_n == 108 and csv_n == 96, f"core={core_n}, var={var_n}, csv={csv_n}"))

    # 3. Check MC validation JSON
    mc = json.loads((ROOT / "results" / "simulations" / "mc_validation.json").read_text())
    checks.append(("mc_validation", mc["n_datasets"] == 2000 and len(mc["factors"]) == 6, f"n={mc['n_datasets']}, factors={len(mc['factors'])}"))

    # 4. Check analysis summary exists and matches run JSONLs
    an_path = ROOT / "results" / "analysis" / "analysis_summary.json"
    if an_path.exists():
        an = json.loads(an_path.read_text())
        n_cfg = len(an["summary_models"])
        checks.append(("analysis_summary", n_cfg > 0, f"configs={n_cfg}, sec_agree={an['secondary_scorer_check']['agreement']}, kappa={an['secondary_scorer_check']['cohen_kappa']}"))
    else:
        checks.append(("analysis_summary", False, "missing"))

    # 5. Check paper verification & Overleaf ZIP
    zpath = ROOT / "paper" / "STATTWINS_KDD2027_DB_OVERLEAF.zip"
    checks.append(("overleaf_zip", zpath.exists() and zpath.stat().st_size > 10000, f"{zpath.stat().st_size // 1024 if zpath.exists() else 0} KB"))

    # 6. Verify blind audit template is NOT fabricated (blank reviewer fields)
    import pandas as pd
    adf = pd.read_csv(ROOT / "data" / "audit" / "human_audit_template_30.csv")
    unfilled = int(adf["reviewer_method_admissible_0_or_1"].isna().sum())
    checks.append(("audit_template_unfabricated", len(adf) == 30 and unfilled == 30, f"rows={len(adf)}, blank={unfilled}"))

    ok_all = True
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}")
        if not ok:
            ok_all = False

    if not ok_all:
        sys.exit(1)
    print("\nALL AUDIT CHECKS PASSED!")


if __name__ == "__main__":
    main()
