#!/usr/bin/env python3
"""Step 1: Generate StatTwins benchmark JSONL files, CSVs, Croissant, and blind audit sheet."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from stattwins.croissant import write_croissant_metadata, write_dataset_card
from stattwins.generator import export_stratified_audit_sheet, generate_benchmark


def main() -> None:
    out_dir = ROOT / "data" / "benchmark"
    core, variants = generate_benchmark(out_dir, base_seed=20270125)
    n_scen = len({x.scenario_id for x in core})
    write_croissant_metadata(out_dir / "croissant.json", len(core), len(variants), n_scen)
    write_dataset_card(out_dir / "dataset_card.json", len(core), len(variants), n_scen)
    export_stratified_audit_sheet(core, ROOT / "data" / "audit" / "human_audit_template_30.csv", seed=20270125)
    print(f"Generated {n_scen} scenarios, {len(core)} core instances, {len(variants)} invariance/decoy variants.")
    print(f"Total CSV tables written: {len(list((out_dir / 'tables').glob('*.csv')))}")
    print(f"Croissant metadata: {out_dir / 'croissant.json'}")
    print(f"Blind 30-item audit template: {ROOT / 'data' / 'audit' / 'human_audit_template_30.csv'}")


if __name__ == "__main__":
    main()
