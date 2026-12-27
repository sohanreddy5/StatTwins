#!/usr/bin/env python3
"""Step 2: Run 2,000-dataset Monte Carlo simulation validation sweep across all 6 factors."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from stattwins.simulations import run_all_simulations


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "benchmark_config.yaml").read_text())
    sim_cfg = cfg["simulations"]
    t0 = time.time()
    res = run_all_simulations(
        n_datasets=int(sim_cfg["n_datasets"]),
        alpha=float(sim_cfg["alpha"]),
        seed=int(sim_cfg["seed"]),
    )
    res["elapsed_seconds"] = round(time.time() - t0, 2)
    out_path = ROOT / "results" / "simulations" / "mc_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Completed {res['n_datasets']}-dataset MC validation across 6 factors in {res['elapsed_seconds']}s.")
    for f, fdata in res["factors"].items():
        print(f"  [{f}] sweep points: {len(fdata['sweep'])} -> {fdata['sweep'][0]} ... {fdata['sweep'][-1]}")


if __name__ == "__main__":
    main()
