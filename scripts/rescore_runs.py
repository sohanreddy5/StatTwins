#!/usr/bin/env python3
"""Deterministically re-score all saved raw JSONL generations with current scorer/gold."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from stattwins.prompts import parse_analysis_plan
from stattwins.schema import BenchmarkInstance
from stattwins.scorer import independent_audit_method_check, score_plan


def main() -> None:
    inst_map = {}
    for fn in ("instances_core.jsonl", "instances_invariance.jsonl"):
        for line in (ROOT / "data" / "benchmark" / fn).read_text(encoding="utf-8").splitlines():
            if line.strip():
                inst = BenchmarkInstance.model_validate_json(line)
                inst_map[inst.instance_id] = inst

    total = 0
    for fp in sorted((ROOT / "results" / "runs").glob("*.jsonl")):
        lines = [ln for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        out_lines = []
        for ln in lines:
            obj = json.loads(ln)
            inst = inst_map[obj["instance_id"]]
            meta = obj.get("meta", {})
            plan, err = parse_analysis_plan(obj["raw_text"])
            sc = score_plan(
                inst, plan, err,
                model_id=meta.get("model_id", obj["score"]["model_id"]),
                prompt_mode=meta.get("prompt_mode", obj["score"]["prompt_mode"]),
                sample_idx=0,
            )
            obj["score"] = sc.model_dump()
            obj["secondary_method_admissible"] = independent_audit_method_check(inst, plan) if plan is not None else False
            out_lines.append(json.dumps(obj))
            total += 1
        fp.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"Re-scored {total} saved generations deterministically.")


if __name__ == "__main__":
    main()
