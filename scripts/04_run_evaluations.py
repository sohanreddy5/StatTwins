#!/usr/bin/env python3
"""Step 4: Run resumable MLX evaluations across StatTwins instances & prompt modes.

Every generation is appended immediately to JSONL in ``results/runs/`` along with
raw_text, parsed plan status, InstanceScore, secondary regex check, HF commit SHA,
and UTC timestamp. Re-running skips already-completed instance_ids cleanly.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from stattwins.prompts import build_messages, parse_analysis_plan
from stattwins.runners.mlx_runner import MLXRunner
from stattwins.schema import BenchmarkInstance
from stattwins.scorer import independent_audit_method_check, score_plan


def load_instances(subset: str) -> List[BenchmarkInstance]:
    core = [
        BenchmarkInstance.model_validate_json(line)
        for line in (ROOT / "data" / "benchmark" / "instances_core.jsonl").read_text().splitlines()
        if line.strip()
    ]
    var = [
        BenchmarkInstance.model_validate_json(line)
        for line in (ROOT / "data" / "benchmark" / "instances_invariance.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if subset == "core":
        return core
    if subset == "all":
        return core + var
    if subset == "invariance":
        return var
    if subset == "pilot":
        # 2 scenarios/factor x 2 twins x 3 levels = 72 balanced instances
        pilot_scen = {f"{f}_0{i}" for f in ["pairing", "clustering", "sampling", "missingness", "assignment", "multiplicity"] for i in (1, 2)}
        return [x for x in core if x.scenario_id in pilot_scen]
    raise ValueError(f"Unknown subset: {subset}")


def read_done_ids(jsonl_path: Path) -> Set[str]:
    if not jsonl_path.exists():
        return set()
    done: Set[str] = set()
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            done.add(obj["instance_id"])
        except Exception:
            continue
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None, help="Model IDs from benchmark_config.yaml")
    ap.add_argument("--prompt-modes", nargs="+", default=["zero_shot_json"])
    ap.add_argument("--subset", choices=["pilot", "core", "invariance", "all"], default="core")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=None, help="Override config max_tokens")
    ap.add_argument("--max-items", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "configs" / "benchmark_config.yaml").read_text())
    model_map: Dict[str, dict] = {m["id"]: m for m in cfg["evaluation"]["models"]}
    target_models = args.models or list(model_map.keys())

    instances = load_instances(args.subset)
    if args.max_items:
        instances = instances[: args.max_items]

    runs_dir = ROOT / "results" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    for mid in target_models:
        mcfg = model_map[mid]
        # Check if all prompt modes already complete before loading weights
        need_load = False
        for pm in args.prompt_modes:
            out_file = runs_dir / f"{mid}__{pm}.jsonl"
            done = read_done_ids(out_file)
            if any(inst.instance_id not in done for inst in instances):
                need_load = True
                break
        if not need_load:
            print(f"[SKIP] {mid} already complete for subset={args.subset}, prompts={args.prompt_modes}", flush=True)
            continue

        max_tok = args.max_tokens if args.max_tokens is not None else int(mcfg["max_tokens"])
        runner = MLXRunner(
            model_id=mid,
            hf_repo=mcfg["hf_repo"],
            enable_thinking=mcfg.get("enable_thinking"),
            max_tokens=max_tok,
            temperature=float(mcfg.get("temperature", 0.0)),
            batch_size=args.batch_size,
        )

        for pm in args.prompt_modes:
            out_file = runs_dir / f"{mid}__{pm}.jsonl"
            done = read_done_ids(out_file)
            todo = [inst for inst in instances if inst.instance_id not in done]
            if not todo:
                print(f"[SKIP] {mid} / {pm} already has all {len(instances)} items", flush=True)
                continue

            print(f"[RUN] {mid} / {pm}: {len(todo)} pending (of {len(instances)}), batch_size={args.batch_size}, max_tokens={max_tok}", flush=True)
            t_start = time.time()
            n_ok = 0
            n_parse = 0
            with open(out_file, "a", encoding="utf-8") as fp:
                for i in range(0, len(todo), args.batch_size):
                    chunk = todo[i : i + args.batch_size]
                    msgs = [build_messages(inst, pm) for inst in chunk]
                    gens = runner.generate_many(msgs)
                    for inst, gen in zip(chunk, gens):
                        plan, err = parse_analysis_plan(gen["raw_text"])
                        sc = score_plan(inst, plan, err, model_id=mid, prompt_mode=pm, sample_idx=0)
                        sec_ok = independent_audit_method_check(inst, plan) if plan is not None else False
                        if sc.parse_success:
                            n_parse += 1
                        if sc.method_admissible:
                            n_ok += 1
                        rec = {
                            "instance_id": inst.instance_id,
                            "scenario_id": inst.scenario_id,
                            "factor": inst.factor,
                            "twin": inst.twin,
                            "level": inst.level,
                            "variant_type": inst.variant_type,
                            "meta": {
                                "model_id": gen["model_id"],
                                "hf_repo": gen["hf_repo"],
                                "hf_revision": gen["hf_revision"],
                                "enable_thinking": gen["enable_thinking"],
                                "temperature": gen["temperature"],
                                "max_tokens": gen["max_tokens"],
                                "elapsed_sec": gen["elapsed_sec"],
                                "timestamp_utc": gen["timestamp_utc"],
                                "prompt_mode": pm,
                            },
                            "raw_text": gen["raw_text"],
                            "score": sc.model_dump(),
                            "secondary_method_admissible": sec_ok,
                        }
                        fp.write(json.dumps(rec) + "\n")
                    fp.flush()
                    done_cnt = min(i + args.batch_size, len(todo))
                    elapsed = time.time() - t_start
                    rate = done_cnt / max(elapsed, 0.1)
                    print(
                        f"  {mid}/{pm}: {done_cnt}/{len(todo)} "
                        f"({rate:.2f} item/s, parse={n_parse}/{done_cnt}, adm={n_ok}/{done_cnt})",
                        flush=True,
                    )

        # Free Metal / unified memory cleanly between models
        del runner
        gc.collect()
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass


if __name__ == "__main__":
    main()
