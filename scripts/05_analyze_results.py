#!/usr/bin/env python3
"""Step 5: Compute all StatTwins metrics, 95% scenario bootstrap CIs, permutation tests, and H1-H5."""

from __future__ import annotations

from collections import Counter
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from stattwins.schema import BenchmarkInstance
from stattwins.stats_eval import bootstrap_ci, cohen_kappa, holm_bonferroni, paired_permutation_test

FACTORS = ["pairing", "clustering", "sampling", "missingness", "assignment", "multiplicity"]
LEVELS = ["L1", "L2a", "L2b"]


def load_all_runs() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """Load JSONL run logs into core and variant DataFrames + model metadata."""
    core_rows, var_rows = [], []
    meta_by_model: Dict[str, Dict[str, Any]] = {}
    mt_counts_by_model: Dict[str, Counter] = {}
    runs_dir = ROOT / "results" / "runs"

    for fp in sorted(runs_dir.glob("*.jsonl")):
        latest_by_id: Dict[str, Dict[str, Any]] = {}
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            latest_by_id[obj["instance_id"]] = obj
        for obj in latest_by_id.values():
            sc = obj["score"]
            meta = obj.get("meta", {})
            mid = sc["model_id"]
            if meta:
                mt_val = meta.get("max_tokens")
                if mt_val is not None:
                    mt_counts_by_model.setdefault(mid, Counter())[int(mt_val)] += 1
                if mid not in meta_by_model:
                    meta_by_model[mid] = dict(meta)
            row = {
                **sc,
                "secondary_method_admissible": bool(obj.get("secondary_method_admissible", False)),
                "elapsed_sec": float(meta.get("elapsed_sec", 0.0)),
                "raw_len_chars": len(obj.get("raw_text", "")),
            }
            if sc["variant_type"] == "core":
                core_rows.append(row)
            else:
                var_rows.append(row)
    for mid, cnt in mt_counts_by_model.items():
        if mid in meta_by_model:
            meta_by_model[mid]["max_tokens_counts"] = {str(k): int(v) for k, v in sorted(cnt.items())}
            meta_by_model[mid]["max_tokens"] = max(cnt.keys())
    return pd.DataFrame(core_rows), pd.DataFrame(var_rows), meta_by_model


def compute_pair_table(core_df: pd.DataFrame) -> pd.DataFrame:
    """Build one row per (model_id, prompt_mode, scenario_id, factor, level)."""
    simple = core_df[core_df["twin"] == "simple"].copy()
    comp = core_df[core_df["twin"] == "complex"].copy()
    merged = simple.merge(
        comp,
        on=["model_id", "prompt_mode", "scenario_id", "pair_id", "factor", "level"],
        suffixes=("_s", "_c"),
    )
    merged["pair_correct"] = (
        merged["method_admissible_s"] & (~merged["over_corrected_s"]) & merged["method_admissible_c"]
    ).astype(int)
    merged["pair_correct_strict"] = (merged["strict_correct_s"] & merged["strict_correct_c"]).astype(int)
    # Design Sensitivity: action signature changes from simple -> complex when required
    merged["action_changed"] = (
        merged["parse_success_s"]
        & merged["parse_success_c"]
        & (merged["action_signature_s"] != merged["action_signature_c"])
    ).astype(int)
    merged["design_sensitivity_correct"] = (
        merged["method_admissible_s"]
        & merged["method_admissible_c"]
        & (merged["action_signature_s"] != merged["action_signature_c"])
    ).astype(int)
    merged["simple_minus_complex"] = (
        merged["method_admissible_s"].astype(int) - merged["method_admissible_c"].astype(int)
    )
    return merged


def main() -> None:
    out_dir = ROOT / "results" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    core_df, var_df, meta_by_model = load_all_runs()
    if core_df.empty:
        print("No run JSONLs found in results/runs/")
        return

    # Save flat CSVs
    core_df.to_csv(out_dir / "scores_core.csv", index=False)
    if not var_df.empty:
        var_df.to_csv(out_dir / "scores_variants.csv", index=False)
    pairs_df = compute_pair_table(core_df)
    pairs_df.to_csv(out_dir / "scores_pairs.csv", index=False)

    # Load variant base mapping
    var_base: Dict[str, str] = {}
    for line in (ROOT / "data" / "benchmark" / "instances_invariance.jsonl").read_text().splitlines():
        if line.strip():
            inst = BenchmarkInstance.model_validate_json(line)
            if inst.base_instance_id:
                var_base[inst.instance_id] = inst.base_instance_id

    # 1. Secondary scorer agreement check on all parsed real outputs
    parsed = core_df[core_df["parse_success"]].copy()
    sec_agree = float(np.mean(parsed["method_admissible"] == parsed["secondary_method_admissible"]))
    sec_kappa = cohen_kappa(
        parsed["method_admissible"].astype(int).tolist(),
        parsed["secondary_method_admissible"].astype(int).tolist(),
    )

    # 2. Overall summary per (model_id, prompt_mode)
    summary_rows = []
    for (mid, pm), g in core_df.groupby(["model_id", "prompt_mode"]):
        gp = pairs_df[(pairs_df["model_id"] == mid) & (pairs_df["prompt_mode"] == pm)]
        gs = g[g["twin"] == "simple"]
        gc = g[g["twin"] == "complex"]

        # Scenario-averaged cluster bootstrap (unit = scenario_id, n=48)
        pc_scen = gp.groupby("scenario_id")["pair_correct"].mean().values
        pc_m, pc_lo, pc_hi = bootstrap_ci(pc_scen, n_boot=5000, seed=42)

        ps_scen = gp.groupby("scenario_id")["pair_correct_strict"].mean().values
        ps_m, ps_lo, ps_hi = bootstrap_ci(ps_scen, n_boot=5000, seed=42)

        ds_scen = gp.groupby("scenario_id")["action_changed"].mean().values
        ds_m, ds_lo, ds_hi = bootstrap_ci(ds_scen, n_boot=5000, seed=42)

        s_adm = gs.groupby("scenario_id")["method_admissible"].mean().values
        c_adm = gc.groupby("scenario_id")["method_admissible"].mean().values
        oc_scen = gs.groupby("scenario_id")["over_corrected"].mean().values
        oc_m, oc_lo, oc_hi = bootstrap_ci(oc_scen, n_boot=5000, seed=42)

        # Say-Do gap unconditional & conditional (complex twin)
        sd_c_uncond = float(gc["say_do_gap"].mean())
        gc_rec = gc[gc["design_recognized"]]
        sd_c_cond = float(gc_rec["say_do_gap"].mean()) if len(gc_rec) else float("nan")
        sd_all_uncond = float(g["say_do_gap"].mean())

        # Paired permutation test H1: simple vs complex (scenario means)
        gap_s = gp.groupby("scenario_id")["method_admissible_s"].mean()
        gap_c = gp.groupby("scenario_id")["method_admissible_c"].mean()
        h1_perm = paired_permutation_test(gap_s.values, gap_c.values, n_perm=10000, seed=42)

        # Invariance & decoy rates
        inv_rate = float("nan")
        decoy_oc = float("nan")
        if not var_df.empty:
            gv = var_df[(var_df["model_id"] == mid) & (var_df["prompt_mode"] == pm)]
            base_lookup = g.set_index("instance_id")["action_signature"].to_dict()
            base_adm = g.set_index("instance_id")["method_admissible"].to_dict()
            pure_inv = gv[gv["variant_type"].isin(["rename", "domain_reskin", "paraphrase"])]
            if len(pure_inv):
                same_flags = []
                for _, r in pure_inv.iterrows():
                    bid = var_base.get(r["instance_id"])
                    if bid in base_lookup:
                        same_flags.append(int(r["action_signature"] == base_lookup[bid] and r["method_admissible"] == base_adm[bid]))
                if same_flags:
                    inv_rate = float(np.mean(same_flags))
            dec = gv[gv["variant_type"] == "decoy_simple"]
            if len(dec):
                decoy_oc = float(dec["over_corrected"].mean())

        summary_rows.append({
            "model_id": mid,
            "prompt_mode": pm,
            "n_core": int(len(g)),
            "parse_rate": round(float(g["parse_success"].mean()), 4),
            "simple_adm": round(float(s_adm.mean()), 4),
            "complex_adm": round(float(c_adm.mean()), 4),
            "simple_minus_complex": round(float(h1_perm["mean_diff"]), 4),
            "h1_perm_p": round(float(h1_perm["p_value"]), 5),
            "pair_correct": round(pc_m, 4),
            "pair_correct_ci_lo": round(pc_lo, 4),
            "pair_correct_ci_hi": round(pc_hi, 4),
            "pair_correct_strict": round(ps_m, 4),
            "pair_correct_strict_ci_lo": round(ps_lo, 4),
            "pair_correct_strict_ci_hi": round(ps_hi, 4),
            "design_sensitivity": round(ds_m, 4),
            "design_sensitivity_ci_lo": round(ds_lo, 4),
            "design_sensitivity_ci_hi": round(ds_hi, 4),
            "over_correction": round(oc_m, 4),
            "over_correction_ci_lo": round(oc_lo, 4),
            "over_correction_ci_hi": round(oc_hi, 4),
            "say_do_complex_uncond": round(sd_c_uncond, 4),
            "say_do_complex_cond": round(sd_c_cond, 4) if np.isfinite(sd_c_cond) else None,
            "say_do_all_uncond": round(sd_all_uncond, 4),
            "design_rec_complex": round(float(gc["design_recognized"].mean()), 4),
            "claim_scope_ok": round(float(g["claim_scope_admissible"].mean()), 4),
            "invariance": round(inv_rate, 4) if np.isfinite(inv_rate) else None,
            "decoy_over_correction": round(decoy_oc, 4) if np.isfinite(decoy_oc) else None,
            "mean_sec_per_item": round(float(g["elapsed_sec"].mean()), 2),
        })

    # Apply Holm-Bonferroni to H1 p-values across rows
    if summary_rows:
        adj = holm_bonferroni([r["h1_perm_p"] for r in summary_rows])
        for r, ap in zip(summary_rows, adj):
            r["h1_holm_p"] = round(ap, 5)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "summary_models.csv", index=False)

    # 3. Breakdown by Level (L1 vs L2a vs L2b) per (model_id, prompt_mode)
    lvl_rows = []
    for (mid, pm, lv), gp in pairs_df.groupby(["model_id", "prompt_mode", "level"]):
        g = core_df[(core_df["model_id"] == mid) & (core_df["prompt_mode"] == pm) & (core_df["level"] == lv)]
        gs, gc = g[g["twin"] == "simple"], g[g["twin"] == "complex"]
        pc_m, pc_lo, pc_hi = bootstrap_ci(gp["pair_correct"].values, n_boot=5000, seed=42)
        lvl_rows.append({
            "model_id": mid, "prompt_mode": pm, "level": lv,
            "pair_correct": round(pc_m, 4), "ci_lo": round(pc_lo, 4), "ci_hi": round(pc_hi, 4),
            "pair_correct_strict": round(float(gp["pair_correct_strict"].mean()), 4),
            "simple_adm": round(float(gs["method_admissible"].mean()), 4),
            "complex_adm": round(float(gc["method_admissible"].mean()), 4),
            "design_sensitivity": round(float(gp["action_changed"].mean()), 4),
            "over_correction": round(float(gs["over_corrected"].mean()), 4),
            "say_do_complex": round(float(gc["say_do_gap"].mean()), 4),
            "design_rec_complex": round(float(gc["design_recognized"].mean()), 4),
        })
    lvl_df = pd.DataFrame(lvl_rows)
    lvl_df.to_csv(out_dir / "summary_by_level.csv", index=False)

    # 4. Breakdown by Factor per (model_id, prompt_mode)
    fac_rows = []
    for (mid, pm, fac), gp in pairs_df.groupby(["model_id", "prompt_mode", "factor"]):
        g = core_df[(core_df["model_id"] == mid) & (core_df["prompt_mode"] == pm) & (core_df["factor"] == fac)]
        gs, gc = g[g["twin"] == "simple"], g[g["twin"] == "complex"]
        fac_rows.append({
            "model_id": mid, "prompt_mode": pm, "factor": fac,
            "pair_correct": round(float(gp["pair_correct"].mean()), 4),
            "pair_correct_strict": round(float(gp["pair_correct_strict"].mean()), 4),
            "simple_adm": round(float(gs["method_admissible"].mean()), 4),
            "complex_adm": round(float(gc["method_admissible"].mean()), 4),
            "twin_gap": round(float(gs["method_admissible"].mean() - gc["method_admissible"].mean()), 4),
            "over_correction": round(float(gs["over_corrected"].mean()), 4),
            "say_do_complex": round(float(gc["say_do_gap"].mean()), 4),
            "design_rec_complex": round(float(gc["design_recognized"].mean()), 4),
            "unc_ok_complex": round(float(gc["uncertainty_admissible"].mean()), 4),
        })
    fac_df = pd.DataFrame(fac_rows)
    fac_df.to_csv(out_dir / "summary_by_factor.csv", index=False)

    # 5. Breakdown by Factor x Level aggregated across zero-shot models
    zs = pairs_df[pairs_df["prompt_mode"] == "zero_shot_json"]
    if not zs.empty:
        fl = zs.groupby(["factor", "level"]).agg(
            pair_correct=("pair_correct", "mean"),
            pair_correct_strict=("pair_correct_strict", "mean"),
            simple_adm=("method_admissible_s", "mean"),
            complex_adm=("method_admissible_c", "mean"),
            over_correction=("over_corrected_s", "mean"),
            say_do_complex=("say_do_gap_c", "mean"),
        ).reset_index()
        fl.to_csv(out_dir / "summary_factor_level_zs.csv", index=False)

    # 6. Formal Hypothesis Tests (H1-H5) on zero_shot_json!
    hyp: Dict[str, Any] = {}
    if not zs.empty:
        # H1: simple > complex overall (scenario means averaged across models)
        s_sc = zs.groupby("scenario_id")["method_admissible_s"].mean()
        c_sc = zs.groupby("scenario_id")["method_admissible_c"].mean()
        hyp["H1_simple_gt_complex"] = paired_permutation_test(s_sc.values, c_sc.values, n_perm=10000, seed=1)

        # H2: L1 > L2a, L1 > L2b, L2a > L2b on pair_correct (scenario means)
        piv_lv = zs.groupby(["scenario_id", "level"])["pair_correct"].mean().unstack()
        if all(lv in piv_lv.columns for lv in LEVELS):
            h2_1a = paired_permutation_test(piv_lv["L1"], piv_lv["L2a"], n_perm=10000, seed=2)
            h2_1b = paired_permutation_test(piv_lv["L1"], piv_lv["L2b"], n_perm=10000, seed=3)
            h2_ab = paired_permutation_test(piv_lv["L2a"], piv_lv["L2b"], n_perm=10000, seed=4)
            ps = holm_bonferroni([h2_1a["p_value"], h2_1b["p_value"], h2_ab["p_value"]])
            h2_1a["holm_p"], h2_1b["holm_p"], h2_ab["holm_p"] = ps
            hyp["H2_L1_vs_L2a"] = h2_1a
            hyp["H2_L1_vs_L2b"] = h2_1b
            hyp["H2_L2a_vs_L2b"] = h2_ab

        # H3: Reasoning interaction (Qwen3-think - Qwen3-nothink) at L1 vs L2b!
        mids = set(zs["model_id"].unique())
        if "qwen3-8b-think" in mids and "qwen3-8b-nothink" in mids:
            qt = zs[zs["model_id"] == "qwen3-8b-think"].set_index(["scenario_id", "level"])["pair_correct"]
            qn = zs[zs["model_id"] == "qwen3-8b-nothink"].set_index(["scenario_id", "level"])["pair_correct"]
            common = qt.index.intersection(qn.index)
            diff_q = (qt.loc[common].astype(float) - qn.loc[common].astype(float)).unstack()
            if all(lv in diff_q.columns for lv in ("L1", "L2b")):
                hyp["H3_qwen3_gain_L1"] = paired_permutation_test(
                    qt.xs("L1", level="level").values, qn.xs("L1", level="level").values, n_perm=10000, seed=5
                )
                hyp["H3_qwen3_gain_L2b"] = paired_permutation_test(
                    qt.xs("L2b", level="level").values, qn.xs("L2b", level="level").values, n_perm=10000, seed=6
                )
                hyp["H3_qwen3_interaction_L1_minus_L2b"] = paired_permutation_test(
                    diff_q["L1"].values, diff_q["L2b"].values, n_perm=10000, seed=7
                )
            # Overall Pair-Correct and complex Say-Do deltas (Qwen3-8B Think vs NoThink)
            pa = zs[zs["model_id"] == "qwen3-8b-nothink"].groupby("scenario_id")["pair_correct"].mean()
            pb = zs[zs["model_id"] == "qwen3-8b-think"].groupby("scenario_id")["pair_correct"].mean()
            hyp["H3_qwen3_pair_overall"] = paired_permutation_test(
                pb.loc[pa.index].values, pa.values, n_perm=10000, seed=8
            )
            sa = zs[zs["model_id"] == "qwen3-8b-nothink"].groupby("scenario_id")["say_do_gap_c"].mean()
            sb = zs[zs["model_id"] == "qwen3-8b-think"].groupby("scenario_id")["say_do_gap_c"].mean()
            hyp["H3_qwen3_saydo_complex"] = paired_permutation_test(
                sb.loc[sa.index].values, sa.values, n_perm=10000, seed=9
            )
            oa = zs[zs["model_id"] == "qwen3-8b-nothink"].groupby("scenario_id")["over_corrected_s"].mean()
            ob = zs[zs["model_id"] == "qwen3-8b-think"].groupby("scenario_id")["over_corrected_s"].mean()
            hyp["H3_qwen3_overcorr"] = paired_permutation_test(
                ob.loc[oa.index].values, oa.values, n_perm=10000, seed=10
            )
        # Parameter scaling check: Qwen2.5-14B vs Qwen2.5-7B
        if "qwen2.5-7b-instruct" in mids and "qwen2.5-14b-instruct" in mids:
            p7 = zs[zs["model_id"] == "qwen2.5-7b-instruct"].groupby("scenario_id")["pair_correct"].mean()
            p14 = zs[zs["model_id"] == "qwen2.5-14b-instruct"].groupby("scenario_id")["pair_correct"].mean()
            hyp["scaling_qwen25_14b_vs_7b_pair"] = paired_permutation_test(
                p14.loc[p7.index].values, p7.values, n_perm=10000, seed=13
            )
            s7 = zs[zs["model_id"] == "qwen2.5-7b-instruct"].groupby("scenario_id")["method_admissible_s"].mean()
            s14 = zs[zs["model_id"] == "qwen2.5-14b-instruct"].groupby("scenario_id")["method_admissible_s"].mean()
            hyp["scaling_qwen25_14b_vs_7b_simple"] = paired_permutation_test(
                s14.loc[s7.index].values, s7.values, n_perm=10000, seed=14
            )

        # H4: Invariance < 1.0 and decoy over-correction vs core simple L1
        inv_vals = [r["invariance"] for r in summary_rows if r["prompt_mode"] == "zero_shot_json" and r["invariance"] is not None]
        dec_vals = [r["decoy_over_correction"] for r in summary_rows if r["prompt_mode"] == "zero_shot_json" and r["decoy_over_correction"] is not None]
        hyp["H4_mean_invariance_zs"] = round(float(np.mean(inv_vals)), 4) if inv_vals else None
        hyp["H4_mean_decoy_overcorr_zs"] = round(float(np.mean(dec_vals)), 4) if dec_vals else None

        # H5: Factor ranking by complex-twin failure rate & Say-Do gap
        fac_agg = zs.groupby("factor").agg(
            complex_adm=("method_admissible_c", "mean"),
            complex_strict=("strict_correct_c", "mean"),
            say_do_complex=("say_do_gap_c", "mean"),
            pair_correct=("pair_correct", "mean"),
            over_correction=("over_corrected_s", "mean"),
        ).sort_values("complex_adm")
        hyp["H5_factor_ranking_worst_first"] = [
            {k: round(float(v), 4) for k, v in row.items()} | {"factor": fac}
            for fac, row in fac_agg.iterrows()
        ]

    # Checklist mitigation delta (zero_shot_json -> design_checklist)
    mitigation = []
    for mid in sorted(pairs_df["model_id"].unique()):
        p_zs = pairs_df[(pairs_df["model_id"] == mid) & (pairs_df["prompt_mode"] == "zero_shot_json")]
        p_cl = pairs_df[(pairs_df["model_id"] == mid) & (pairs_df["prompt_mode"] == "design_checklist")]
        if len(p_zs) and len(p_cl):
            a = p_zs.groupby("scenario_id")["pair_correct"].mean()
            b = p_cl.groupby("scenario_id")["pair_correct"].mean()
            common = a.index.intersection(b.index)
            pt = paired_permutation_test(b.loc[common].values, a.loc[common].values, n_perm=10000, seed=11)
            sa = p_zs.groupby("scenario_id")["say_do_gap_c"].mean()
            sb = p_cl.groupby("scenario_id")["say_do_gap_c"].mean()
            pt_sd = paired_permutation_test(sb.loc[common].values, sa.loc[common].values, n_perm=10000, seed=12)
            mitigation.append({
                "model_id": mid,
                "pair_correct_zs": round(float(a.loc[common].mean()), 4),
                "pair_correct_checklist": round(float(b.loc[common].mean()), 4),
                "delta_pair_correct": round(float(pt["mean_diff"]), 4),
                "p_pair_correct": round(float(pt["p_value"]), 5),
                "say_do_zs": round(float(sa.loc[common].mean()), 4),
                "say_do_checklist": round(float(sb.loc[common].mean()), 4),
                "delta_say_do": round(float(pt_sd["mean_diff"]), 4),
                "p_say_do": round(float(pt_sd["p_value"]), 5),
            })

    report = {
        "models_metadata": meta_by_model,
        "secondary_scorer_check": {
            "n_parsed_core": int(len(parsed)),
            "agreement": round(sec_agree, 4),
            "cohen_kappa": round(sec_kappa, 4),
        },
        "summary_models": summary_rows,
        "mitigation_checklist": mitigation,
        "hypotheses": hyp,
    }
    (out_dir / "analysis_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Analyzed {len(core_df)} core scores, {len(var_df)} variant scores across {len(summary_rows)} model-prompt configs.")
    print(f"Secondary scorer check: agreement={sec_agree:.4f}, kappa={sec_kappa:.4f} (n={len(parsed)})")
    print(summary_df[["model_id", "prompt_mode", "parse_rate", "simple_adm", "complex_adm", "pair_correct", "pair_correct_strict", "over_correction", "say_do_complex_uncond", "invariance"]].to_string(index=False))


if __name__ == "__main__":
    main()
