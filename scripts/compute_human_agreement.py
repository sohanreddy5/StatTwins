#!/usr/bin/env python3
"""Compute scorer vs external human statistics reviewer agreement (Cohen's kappa)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from stattwins.prompts import parse_analysis_plan
from stattwins.schema import BenchmarkInstance
from stattwins.scorer import score_plan
from stattwins.stats_eval import cohen_kappa


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-csv", type=Path, default=ROOT / "data" / "audit" / "human_audit_template_30.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.audit_csv)
    filled = df.dropna(subset=["model_response_json_TO_FILL", "reviewer_method_admissible_0_or_1"])
    if len(filled) == 0:
        print("Audit template has 0 completed human rows yet — fill columns and re-run.")
        return

    core = {
        x.instance_id: x
        for x in (BenchmarkInstance.model_validate_json(line) for line in (ROOT / "data" / "benchmark" / "instances_core.jsonl").read_text().splitlines())
    }
    auto_m, hum_m, auto_d, hum_d, auto_o, hum_o = [], [], [], [], [], []
    for _, row in filled.iterrows():
        inst = core[row["instance_id"]]
        plan, err = parse_analysis_plan(str(row["model_response_json_TO_FILL"]))
        sc = score_plan(inst, plan, err, "human_audit", "audit")
        auto_m.append(int(sc.method_admissible))
        hum_m.append(int(row["reviewer_method_admissible_0_or_1"]))
        if pd.notna(row.get("reviewer_design_recognized_0_or_1")):
            auto_d.append(int(sc.design_recognized))
            hum_d.append(int(row["reviewer_design_recognized_0_or_1"]))
        if pd.notna(row.get("reviewer_over_corrected_0_or_1")):
            auto_o.append(int(sc.over_corrected))
            hum_o.append(int(row["reviewer_over_corrected_0_or_1"]))

    report = {
        "n_audited": len(filled),
        "method_admissible_agreement": float(sum(a == b for a, b in zip(auto_m, hum_m)) / len(auto_m)),
        "method_admissible_kappa": cohen_kappa(auto_m, hum_m),
        "design_recognized_agreement": float(sum(a == b for a, b in zip(auto_d, hum_d)) / len(auto_d)) if auto_d else None,
        "design_recognized_kappa": cohen_kappa(auto_d, hum_d) if auto_d else None,
        "over_corrected_agreement": float(sum(a == b for a, b in zip(auto_o, hum_o)) / len(auto_o)) if auto_o else None,
        "over_corrected_kappa": cohen_kappa(auto_o, hum_o) if auto_o else None,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
