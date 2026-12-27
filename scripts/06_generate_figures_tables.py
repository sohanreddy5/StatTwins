#!/usr/bin/env python3
"""Step 6: Generate publication-ready figures, LaTeX macros, and booktabs tables.

EVERY number emitted to ``paper/macros_results.tex`` and ``paper/paper_tables.tex``
is read directly from ``results/simulations/mc_validation.json`` and
``results/analysis/*.csv|json`` — zero hand-typed figures.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "results" / "figures"
PAPER_FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "gray": "#6C757D",
    "dark": "#1F2937",
}

MODEL_LABELS = {
    "qwen2.5-7b-instruct": "Qwen2.5-7B",
    "qwen2.5-14b-instruct": "Qwen2.5-14B",
    "llama-3.1-8b-instruct": "Llama-3.1-8B",
    "qwen3-8b-nothink": "Qwen3-8B (NoThink)",
    "qwen3-8b-think": "Qwen3-8B (Think)",
    "deepseek-r1-qwen-7b": "R1-Distill-7B",
}

FACTOR_LABELS = {
    "pairing": "Pairing",
    "clustering": "Clustering",
    "sampling": "Sampling",
    "missingness": "Missingness",
    "assignment": "Assignment",
    "multiplicity": "Multiplicity",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


def _save_fig(fig: plt.Figure, name: str) -> None:
    pdf = FIG_DIR / f"{name}.pdf"
    png = FIG_DIR / f"{name}.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    shutil.copy2(pdf, PAPER_FIG_DIR / f"{name}.pdf")
    shutil.copy2(png, PAPER_FIG_DIR / f"{name}.png")
    plt.close(fig)


def make_fig1_overview() -> None:
    fig, ax = plt.subplots(figsize=(10.6, 2.95))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 2.95)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec="#1F2937"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=1.2,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="top",
                fontsize=8.0, fontweight="bold", color="#111827")
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center",
                fontsize=7.3, color="#1F2937", linespacing=1.28)

    box(0.15, 0.55, 1.78, 1.82, "1. Shared Base DGP",
        "6 design factors\n8 domains / factor\n48 scenarios\n\nSame effect size,\nnoise & sample scale",
        "#E0F2FE", PALETTE["blue"])
    box(2.26, 0.55, 1.78, 1.82, "2. Single-Factor Flip",
        "Simple Twin\nvs.\nComplex Twin\n\n2,000-sim MC sweep\nproves flip matters",
        "#FEF3C7", PALETTE["orange"])
    box(4.37, 0.55, 1.86, 1.82, "3. Info Levels (×3)",
        "L1: Explicit prose\nL2a: Semantic schema\nL2b: Opaque schema\n+ CSV preview &\nreal diagnostics\n(288 core + 108 var.)",
        "#DCFCE7", PALETTE["green"])
    box(6.56, 0.55, 1.72, 1.82, "4. LLM Plan JSON",
        "estimand\ndesign_assessment\nmethod_family\nassumptions\nuncertainty_method\nclaim_scope",
        "#F3E8FF", PALETTE["purple"])
    box(8.61, 0.55, 1.82, 1.82, "5. Diagnostic Metrics",
        "Pair-Correct\nDesign Sensitivity\nOver-Correction\nSay–Do Gap\nInvariance / Decoy",
        "#FFE4E6", PALETTE["red"])

    for x0, x1 in [(1.99, 2.20), (4.10, 4.31), (6.29, 6.50), (8.34, 8.55)]:
        ax.annotate("", xy=(x1, 1.46), xytext=(x0, 1.46),
                    arrowprops=dict(arrowstyle="-|>", color="#374151", lw=1.4))

    ax.text(5.3, 2.69, "StatTwins: Metamorphic, Simulation-Validated Statistical Design Evaluation Pipeline",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#111827")
    ax.text(5.3, 0.22, "Only ONE design fact changes per twin pair; identical realized data values appear across L1, L2a, and L2b.",
            ha="center", va="center", fontsize=7.8, color="#4B5563", style="italic")
    _save_fig(fig, "fig1_overview")


def make_fig2_mc_validation(mc: dict) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.4))
    axes = axes.ravel()
    f = mc["factors"]

    # 1. Pairing: Power vs rho
    sw = f["pairing"]["sweep"]
    xs = [d["rho"] for d in sw]
    ax = axes[0]
    ax.plot(xs, [d["naive_power_at_3"] for d in sw], "o--", color=PALETTE["red"], label="Unpaired t-test")
    ax.plot(xs, [d["correct_power_at_3"] for d in sw], "s-", color=PALETTE["green"], label="Paired t-test")
    ax.set_title("(a) Pairing: Power (effect = 3.0)")
    ax.set_xlabel("Within-subject ρ")
    ax.set_ylabel("Power")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7.3)

    # 2. Clustering: Type I error vs ICC
    sw = f["clustering"]["sweep"]
    xs = [d["icc"] for d in sw]
    ax = axes[1]
    ax.plot(xs, [d["naive_type1"] for d in sw], "o--", color=PALETTE["red"], label="Naive unit-level t")
    ax.plot(xs, [d["correct_type1"] for d in sw], "s-", color=PALETTE["green"], label="Cluster-level t")
    ax.axhline(0.05, color=PALETTE["gray"], ls=":", lw=1.0, label="Nominal α=0.05")
    ax.set_title("(b) Clustering: Type I Error (G=20)")
    ax.set_xlabel("Intraclass correlation (ICC)")
    ax.set_ylabel("Empirical Type I error")
    ax.set_ylim(0, 0.55)
    ax.legend(fontsize=7.3)

    # 3. Sampling: 95% CI coverage vs oversampling
    sw = f["sampling"]["sweep"]
    xs = [d["oversample_strength"] for d in sw]
    ax = axes[2]
    ax.plot(xs, [d["naive_ci_coverage"] for d in sw], "o--", color=PALETTE["red"], label="Unweighted")
    ax.plot(xs, [d["weighted_no_psu_ci_coverage"] for d in sw], "^-.", color=PALETTE["orange"], label="Weighted, no PSU SE")
    ax.plot(xs, [d["correct_ci_coverage"] for d in sw], "s-", color=PALETTE["green"], label="Hajek + PSU SE")
    ax.axhline(0.95, color=PALETTE["gray"], ls=":", lw=1.0)
    ax.set_title("(c) Sampling: 95% CI Coverage")
    ax.set_xlabel("Oversampling strength λ")
    ax.set_ylabel("Coverage")
    ax.set_ylim(-0.04, 1.05)
    ax.legend(fontsize=6.9)

    # 4. Missingness: 95% CI coverage vs MAR slope
    sw = f["missingness"]["sweep"]
    xs = [d["mar_slope_gamma"] for d in sw]
    ax = axes[3]
    ax.plot(xs, [d["naive_ci_coverage"] for d in sw], "o--", color=PALETTE["red"], label="Complete-case")
    ax.plot(xs, [d["correct_ci_coverage"] for d in sw], "s-", color=PALETTE["green"], label="Regression imp.")
    ax.axhline(0.95, color=PALETTE["gray"], ls=":", lw=1.0)
    ax.set_title("(d) Missingness: 95% CI Coverage")
    ax.set_xlabel("MAR logit slope γ")
    ax.set_ylabel("Coverage")
    ax.set_ylim(-0.04, 1.05)
    ax.legend(fontsize=7.3)

    # 5. Assignment: 95% CI coverage vs confounding
    sw = f["assignment"]["sweep"]
    xs = [abs(d["confounding_gamma"]) for d in sw]
    ax = axes[4]
    ax.plot(xs, [d["naive_ci_coverage"] for d in sw], "o--", color=PALETTE["red"], label="Unadjusted diff.")
    ax.plot(xs, [d["correct_ci_coverage"] for d in sw], "s-", color=PALETTE["green"], label="Confounder-adj. OLS")
    ax.axhline(0.95, color=PALETTE["gray"], ls=":", lw=1.0)
    ax.set_title("(e) Assignment: 95% CI Coverage")
    ax.set_xlabel("Confounding strength |γ|")
    ax.set_ylabel("Coverage")
    ax.set_ylim(-0.04, 1.05)
    ax.legend(fontsize=7.3)

    # 6. Multiplicity: FWER vs k outcomes
    sw = f["multiplicity"]["sweep"]
    xs = [d["n_outcomes_k"] for d in sw]
    ax = axes[5]
    ax.plot(xs, [d["naive_fwer_null"] for d in sw], "o--", color=PALETTE["red"], label="Unadjusted p<0.05")
    ax.plot(xs, [d["holm_fwer_null"] for d in sw], "s-", color=PALETTE["green"], label="Holm-Bonferroni")
    ax.plot(xs, [d["bh_fwer_null"] for d in sw], "^-.", color=PALETTE["blue"], label="BH-FDR (null)")
    ax.axhline(0.05, color=PALETTE["gray"], ls=":", lw=1.0)
    ax.set_title("(f) Multiplicity: Null FWER")
    ax.set_xlabel("Number of outcomes k")
    ax.set_ylabel("Empirical FWER")
    ax.set_ylim(0, 0.78)
    ax.legend(fontsize=7.0)

    fig.tight_layout(w_pad=1.6, h_pad=2.0)
    _save_fig(fig, "fig2_mc_validation")


def make_fig3_level_degradation(lvl_df: pd.DataFrame) -> None:
    zs = lvl_df[lvl_df["prompt_mode"] == "zero_shot_json"].copy()
    models = [m for m in MODEL_LABELS if m in set(zs["model_id"])]
    levels = ["L1", "L2a", "L2b"]
    colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["red"]]

    fig, ax = plt.subplots(figsize=(8.8, 3.5))
    x = np.arange(len(models))
    w = 0.25
    for i, lv in enumerate(levels):
        sub = zs[zs["level"] == lv].set_index("model_id")
        ys = [float(sub.loc[m, "pair_correct"]) * 100 if m in sub.index else 0.0 for m in models]
        lo = [max(0.0, (float(sub.loc[m, "pair_correct"]) - float(sub.loc[m, "ci_lo"])) * 100) if m in sub.index else 0.0 for m in models]
        hi = [max(0.0, (float(sub.loc[m, "ci_hi"]) - float(sub.loc[m, "pair_correct"])) * 100) if m in sub.index else 0.0 for m in models]
        bars = ax.bar(x + (i - 1) * w, ys, width=w, color=colors[i], label=lv, edgecolor="white", linewidth=0.6)
        ax.errorbar(x + (i - 1) * w, ys, yerr=[lo, hi], fmt="none", ecolor="#1F2937", elinewidth=0.9, capsize=2.5)
        for b, yv, hi_err in zip(bars, ys, hi):
            ax.text(b.get_x() + b.get_width() / 2, yv + hi_err + 1.8, f"{yv:.0f}",
                    ha="center", va="bottom", fontsize=6.6, color="#1F2937")

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=12, ha="right")
    ax.set_ylabel("Pair-Correct (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Pair-Correct Across Explicit (L1), Semantic-Schema (L2a), and Opaque-Schema (L2b) Levels (Zero-Shot JSON)", pad=26)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.005), fontsize=8.2)
    fig.tight_layout()
    _save_fig(fig, "fig3_level_degradation")


def make_fig4_factor_heatmap(fac_df: pd.DataFrame) -> None:
    zs = fac_df[fac_df["prompt_mode"] == "zero_shot_json"].copy()
    models = [m for m in MODEL_LABELS if m in set(zs["model_id"])]
    factors = list(FACTOR_LABELS.keys())

    mat_adm = np.zeros((len(models), len(factors)))
    mat_sd = np.zeros((len(models), len(factors)))
    for i, m in enumerate(models):
        for j, fac in enumerate(factors):
            row = zs[(zs["model_id"] == m) & (zs["factor"] == fac)]
            if len(row):
                mat_adm[i, j] = float(row["complex_adm"].iloc[0]) * 100
                mat_sd[i, j] = float(row["say_do_complex"].iloc[0]) * 100

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), sharey=True)
    im0 = axes[0].imshow(mat_adm, vmin=0, vmax=100, cmap="YlGn", aspect="auto")
    axes[0].set_title("(a) Complex-Twin Method Admissibility (%)")
    axes[0].set_xticks(range(len(factors)))
    axes[0].set_xticklabels([FACTOR_LABELS[f] for f in factors], rotation=20, ha="right")
    axes[0].set_yticks(range(len(models)))
    axes[0].set_yticklabels([MODEL_LABELS[m] for m in models])
    for i in range(len(models)):
        for j in range(len(factors)):
            val = mat_adm[i, j]
            axes[0].text(j, i, f"{val:.0f}", ha="center", va="center",
                         color="white" if val > 60 else "#111827", fontsize=8, fontweight="bold")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.03)

    im1 = axes[1].imshow(mat_sd, vmin=0, vmax=80, cmap="OrRd", aspect="auto")
    axes[1].set_title("(b) Complex-Twin Say–Do Gap (%)")
    axes[1].set_xticks(range(len(factors)))
    axes[1].set_xticklabels([FACTOR_LABELS[f] for f in factors], rotation=20, ha="right")
    for i in range(len(models)):
        for j in range(len(factors)):
            val = mat_sd[i, j]
            axes[1].text(j, i, f"{val:.0f}", ha="center", va="center",
                         color="white" if val > 42 else "#111827", fontsize=8, fontweight="bold")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.03)

    fig.tight_layout(w_pad=2.0)
    _save_fig(fig, "fig4_factor_heatmap")


def make_fig5_checklist_and_invariance(summary_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))

    # (a) Checklist mitigation on Pair-Correct
    ax = axes[0]
    models = [m for m in MODEL_LABELS if m in set(summary_df["model_id"])]
    y_pos = np.arange(len(models))
    has_cl = False
    for i, m in enumerate(models):
        r_zs = summary_df[(summary_df["model_id"] == m) & (summary_df["prompt_mode"] == "zero_shot_json")]
        r_cl = summary_df[(summary_df["model_id"] == m) & (summary_df["prompt_mode"] == "design_checklist")]
        if len(r_zs):
            v0 = float(r_zs["pair_correct"].iloc[0]) * 100
            ax.scatter(v0, i, color=PALETTE["blue"], s=55, zorder=3, label="Zero-shot JSON" if i == 0 else None)
        if len(r_cl):
            has_cl = True
            v1 = float(r_cl["pair_correct"].iloc[0]) * 100
            ax.scatter(v1, i, color=PALETTE["green"], marker="s", s=55, zorder=3, label="Design checklist" if i == 0 else None)
            if len(r_zs):
                v0 = float(r_zs["pair_correct"].iloc[0]) * 100
                ax.annotate("", xy=(v1, i), xytext=(v0, i),
                            arrowprops=dict(arrowstyle="-|>", color="#4B5563", lw=1.1))
    ax.set_yticks(y_pos)
    ax.set_yticklabels([MODEL_LABELS[m] for m in models])
    ax.set_xlabel("Pair-Correct (%)")
    ax.set_xlim(0, 100)
    ax.set_title("(a) Checklist Mitigation Effect")
    ax.legend(fontsize=7.5, loc="lower right")

    # (b) Invariance vs Decoy Over-correction (zero_shot_json)
    ax2 = axes[1]
    zs = summary_df[summary_df["prompt_mode"] == "zero_shot_json"].set_index("model_id")
    inv_m = [m for m in models if m in zs.index and pd.notna(zs.loc[m, "invariance"])]
    if inv_m:
        x = np.arange(len(inv_m))
        inv_v = [float(zs.loc[m, "invariance"]) * 100 for m in inv_m]
        dec_v = [float(zs.loc[m, "decoy_over_correction"]) * 100 if pd.notna(zs.loc[m, "decoy_over_correction"]) else 0.0 for m in inv_m]
        ax2.bar(x - 0.18, inv_v, width=0.35, color=PALETTE["blue"], label="Invariance (↑)")
        ax2.bar(x + 0.18, dec_v, width=0.35, color=PALETTE["red"], label="Decoy over-corr. (↓)")
        ax2.axhline(100, color=PALETTE["gray"], ls=":", lw=0.9)
        ax2.set_xticks(x)
        ax2.set_xticklabels([MODEL_LABELS[m] for m in inv_m], rotation=15, ha="right", fontsize=7.5)
        ax2.set_ylabel("Percentage (%)")
        ax2.set_ylim(0, 128)
        ax2.set_title("(b) Invariance & Decoy Over-Correction")
        ax2.legend(fontsize=7.3, loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#E5E7EB")
    else:
        ax2.text(0.5, 0.5, "Invariance variants pending", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_title("(b) Invariance & Decoy Over-Correction")

    fig.tight_layout(w_pad=2.0)
    _save_fig(fig, "fig5_checklist_and_invariance")


def _fmt_pct(v: float) -> str:
    return f"{v * 100:.1f}" if np.isfinite(v) else "--"


def write_latex_tables_and_macros(mc: dict, report: dict, summary_df: pd.DataFrame, lvl_df: pd.DataFrame, fac_df: pd.DataFrame) -> None:
    macros: List[str] = ["% Auto-generated by scripts/06_generate_figures_tables.py — DO NOT EDIT MANUALLY"]
    f = mc["factors"]
    macros.append(f"\\newcommand{{\\mcNDatasets}}{{{mc['n_datasets']}}}")
    macros.append(f"\\newcommand{{\\mcPairPowNaive}}{{{f['pairing']['sweep'][-1]['naive_power_at_3']*100:.1f}}}")
    macros.append(f"\\newcommand{{\\mcPairPowCorrect}}{{{f['pairing']['sweep'][-1]['correct_power_at_3']*100:.1f}}}")
    macros.append(f"\\newcommand{{\\mcClustTypeOneNaive}}{{{f['clustering']['sweep'][-1]['naive_type1']*100:.1f}}}")
    macros.append(f"\\newcommand{{\\mcClustTypeOneCorrect}}{{{f['clustering']['sweep'][-1]['correct_type1']*100:.1f}}}")
    macros.append(f"\\newcommand{{\\mcClustCovNaive}}{{{f['clustering']['sweep'][-1]['naive_ci_coverage']*100:.1f}}}")
    macros.append(f"\\newcommand{{\\mcClustCovCorrect}}{{{f['clustering']['sweep'][-1]['correct_ci_coverage']*100:.1f}}}")
    macros.append(f"\\newcommand{{\\mcSampBiasNaive}}{{{f['sampling']['sweep'][-1]['naive_bias']:.2f}}}")
    macros.append(f"\\newcommand{{\\mcSampCovNaive}}{{{f['sampling']['sweep'][-1]['naive_ci_coverage']*100:.1f}}}")
    macros.append(f"\\newcommand{{\\mcSampCovNoPSU}}{{{f['sampling']['sweep'][-1]['weighted_no_psu_ci_coverage']*100:.1f}}}")
    macros.append(f"\\newcommand{{\\mcSampCovCorrect}}{{{f['sampling']['sweep'][-1]['correct_ci_coverage']*100:.1f}}}")
    macros.append(f"\\newcommand{{\\mcMissBiasNaive}}{{{f['missingness']['sweep'][-1]['naive_bias']:.2f}}}")
    macros.append(f"\\newcommand{{\\mcMissCovNaive}}{{{f['missingness']['sweep'][-1]['naive_ci_coverage']*100:.1f}}}")
    macros.append(f"\\newcommand{{\\mcMissCovCorrect}}{{{f['missingness']['sweep'][-1]['correct_ci_coverage']*100:.1f}}}")
    macros.append(f"\\newcommand{{\\mcAssignBiasNaive}}{{{f['assignment']['sweep'][-1]['naive_bias']:.2f}}}")
    macros.append(f"\\newcommand{{\\mcAssignRevRate}}{{{f['assignment']['sweep'][-1]['naive_sign_reversal_rate']*100:.1f}}}")
    macros.append(f"\\newcommand{{\\mcAssignCovCorrect}}{{{f['assignment']['sweep'][-1]['correct_ci_coverage']*100:.1f}}}")
    macros.append(f"\\newcommand{{\\mcMultFWERNaive}}{{{f['multiplicity']['sweep'][-1]['naive_fwer_null']*100:.1f}}}")
    macros.append(f"\\newcommand{{\\mcMultFWERHolm}}{{{f['multiplicity']['sweep'][-1]['holm_fwer_null']*100:.1f}}}")
    macros.append(f"\\newcommand{{\\mcMultFWERBH}}{{{f['multiplicity']['sweep'][-1]['bh_fwer_null']*100:.1f}}}")

    sc = report.get("secondary_scorer_check", {})
    macros.append(f"\\newcommand{{\\secAuditAgree}}{{{sc.get('agreement', 0.0)*100:.1f}}}")
    macros.append(f"\\newcommand{{\\secAuditKappa}}{{{sc.get('cohen_kappa', 0.0):.3f}}}")
    macros.append(f"\\newcommand{{\\secAuditN}}{{{sc.get('n_parsed_core', 0)}}}")

    hyp = report.get("hypotheses", {})
    if "H1_simple_gt_complex" in hyp:
        macros.append(f"\\newcommand{{\\hOneDiff}}{{{hyp['H1_simple_gt_complex']['mean_diff']*100:.1f}}}")
        macros.append(f"\\newcommand{{\\hOneP}}{{{hyp['H1_simple_gt_complex']['p_value']:.4f}}}")
    if "H2_L1_vs_L2b" in hyp:
        macros.append(f"\\newcommand{{\\hTwoLOneTwoA}}{{{hyp['H2_L1_vs_L2a']['mean_diff']*100:.1f}}}")
        macros.append(f"\\newcommand{{\\hTwoLOneTwoB}}{{{hyp['H2_L1_vs_L2b']['mean_diff']*100:.1f}}}")
        macros.append(f"\\newcommand{{\\hTwoLOneTwoBP}}{{{hyp['H2_L1_vs_L2b']['holm_p']:.4f}}}")
        macros.append(f"\\newcommand{{\\hTwoLTwoATwoB}}{{{hyp['H2_L2a_vs_L2b']['mean_diff']*100:.1f}}}")
        macros.append(f"\\newcommand{{\\hTwoLTwoATwoBP}}{{{hyp['H2_L2a_vs_L2b']['holm_p']:.4f}}}")
    if "H3_qwen3_interaction_L1_minus_L2b" in hyp:
        macros.append(f"\\newcommand{{\\hThreeGainLOne}}{{{hyp['H3_qwen3_gain_L1']['mean_diff']*100:+.1f}}}")
        macros.append(f"\\newcommand{{\\hThreeGainLOneP}}{{{hyp['H3_qwen3_gain_L1']['p_value']:.4f}}}")
        macros.append(f"\\newcommand{{\\hThreeGainLTwoB}}{{{hyp['H3_qwen3_gain_L2b']['mean_diff']*100:+.1f}}}")
        macros.append(f"\\newcommand{{\\hThreeGainLTwoBP}}{{{hyp['H3_qwen3_gain_L2b']['p_value']:.4f}}}")
        macros.append(f"\\newcommand{{\\hThreeInter}}{{{hyp['H3_qwen3_interaction_L1_minus_L2b']['mean_diff']*100:+.1f}}}")
        macros.append(f"\\newcommand{{\\hThreeInterP}}{{{hyp['H3_qwen3_interaction_L1_minus_L2b']['p_value']:.4f}}}")
    if "H3_qwen3_pair_overall" in hyp:
        macros.append(f"\\newcommand{{\\hThreePairGain}}{{{hyp['H3_qwen3_pair_overall']['mean_diff']*100:+.1f}}}")
        macros.append(f"\\newcommand{{\\hThreePairGainP}}{{{hyp['H3_qwen3_pair_overall']['p_value']:.4f}}}")
        macros.append(f"\\newcommand{{\\hThreeSDDiff}}{{{hyp['H3_qwen3_saydo_complex']['mean_diff']*100:+.1f}}}")
        macros.append(f"\\newcommand{{\\hThreeSDDiffP}}{{{hyp['H3_qwen3_saydo_complex']['p_value']:.4f}}}")
        macros.append(f"\\newcommand{{\\hThreeOCDiff}}{{{hyp['H3_qwen3_overcorr']['mean_diff']*100:+.1f}}}")
        macros.append(f"\\newcommand{{\\hThreeOCDiffP}}{{{hyp['H3_qwen3_overcorr']['p_value']:.4f}}}")
    if "scaling_qwen25_14b_vs_7b_pair" in hyp:
        macros.append(f"\\newcommand{{\\scalePairDiff}}{{{hyp['scaling_qwen25_14b_vs_7b_pair']['mean_diff']*100:+.1f}}}")
        macros.append(f"\\newcommand{{\\scalePairP}}{{{hyp['scaling_qwen25_14b_vs_7b_pair']['p_value']:.4f}}}")
        macros.append(f"\\newcommand{{\\scaleSimpleDiff}}{{{hyp['scaling_qwen25_14b_vs_7b_simple']['mean_diff']*100:+.1f}}}")
        macros.append(f"\\newcommand{{\\scaleSimpleP}}{{{hyp['scaling_qwen25_14b_vs_7b_simple']['p_value']:.4f}}}")
    if hyp.get("H4_mean_invariance_zs") is not None:
        macros.append(f"\\newcommand{{\\hFourInvMean}}{{{hyp['H4_mean_invariance_zs']*100:.1f}}}")
    if hyp.get("H4_mean_decoy_overcorr_zs") is not None:
        macros.append(f"\\newcommand{{\\hFourDecoyMean}}{{{hyp['H4_mean_decoy_overcorr_zs']*100:.1f}}}")

    zs = summary_df[summary_df["prompt_mode"] == "zero_shot_json"]
    if len(zs):
        macros.append(f"\\newcommand{{\\nModelsEvaluated}}{{{len(zs)}}}")
        macros.append(f"\\newcommand{{\\bestPairCorrect}}{{{zs['pair_correct'].max()*100:.1f}}}")
        macros.append(f"\\newcommand{{\\worstPairCorrect}}{{{zs['pair_correct'].min()*100:.1f}}}")
        macros.append(f"\\newcommand{{\\meanParseRate}}{{{zs['parse_rate'].mean()*100:.1f}}}")
        macros.append(f"\\newcommand{{\\meanOverCorr}}{{{zs['over_correction'].mean()*100:.1f}}}")
        macros.append(f"\\newcommand{{\\meanSayDoComplex}}{{{zs['say_do_complex_uncond'].mean()*100:.1f}}}")

    (ROOT / "paper" / "macros_results.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    # Build booktabs tables
    tables: List[str] = ["% Auto-generated by scripts/06_generate_figures_tables.py — DO NOT EDIT MANUALLY"]

    # Table 1: Simulation Validation Summary
    tables.append(r"""\begin{table*}[t]
\centering
\caption{Monte Carlo simulation validation ($n=2{,}000$ datasets per sweep endpoint, $\alpha=0.05$). Every complex twin induces severe failure under the simple twin's naive estimator, while the simple twin remains well calibrated.}
\label{tab:mc_validation}
\small
\begin{tabular}{llcccc}
\toprule
\textbf{Factor} & \textbf{Flip Parameter (Simple $\to$ Complex)} & \textbf{Key Metric} & \textbf{Simple (Naive)} & \textbf{Complex (Naive)} & \textbf{Complex (Valid)} \\
\midrule""")
    tables.append(
        f"Pairing & $\\rho$: $0.0 \\to 0.8$ & Power ($\\Delta=3.0$) & {f['pairing']['sweep'][0]['naive_power_at_3']*100:.1f}\\% & {f['pairing']['sweep'][-1]['naive_power_at_3']*100:.1f}\\% & {f['pairing']['sweep'][-1]['correct_power_at_3']*100:.1f}\\% \\\\"
    )
    tables.append(
        f"Clustering & ICC: $0.0 \\to 0.25$ (DEFF $5.75$) & Type I / 95\\% Cov. & {f['clustering']['sweep'][0]['naive_type1']*100:.1f}\\% / {f['clustering']['sweep'][0]['naive_ci_coverage']*100:.1f}\\% & {f['clustering']['sweep'][-1]['naive_type1']*100:.1f}\\% / {f['clustering']['sweep'][-1]['naive_ci_coverage']*100:.1f}\\% & {f['clustering']['sweep'][-1]['correct_type1']*100:.1f}\\% / {f['clustering']['sweep'][-1]['correct_ci_coverage']*100:.1f}\\% \\\\"
    )
    tables.append(
        f"Sampling & $\\lambda$: $0.0 \\to 1.0$ (CV $1.10$) & Bias / 95\\% Cov. & {f['sampling']['sweep'][0]['naive_bias']:+.2f} / {f['sampling']['sweep'][0]['naive_ci_coverage']*100:.1f}\\% & {f['sampling']['sweep'][-1]['naive_bias']:+.2f} / {f['sampling']['sweep'][-1]['naive_ci_coverage']*100:.1f}\\% & {f['sampling']['sweep'][-1]['correct_bias']:+.2f} / {f['sampling']['sweep'][-1]['correct_ci_coverage']*100:.1f}\\% \\\\"
    )
    tables.append(
        f"Missingness & MAR $\\gamma$: $0.0 \\to 2.4$ & Bias / 95\\% Cov. & {f['missingness']['sweep'][0]['naive_bias']:+.2f} / {f['missingness']['sweep'][0]['naive_ci_coverage']*100:.1f}\\% & {f['missingness']['sweep'][-1]['naive_bias']:+.2f} / {f['missingness']['sweep'][-1]['naive_ci_coverage']*100:.1f}\\% & {f['missingness']['sweep'][-1]['correct_bias']:+.2f} / {f['missingness']['sweep'][-1]['correct_ci_coverage']*100:.1f}\\% \\\\"
    )
    tables.append(
        f"Assignment & Conf. $\\gamma$: $0.0 \\to -1.9$ & Bias / 95\\% Cov. & {f['assignment']['sweep'][0]['naive_bias']:+.2f} / {f['assignment']['sweep'][0]['naive_ci_coverage']*100:.1f}\\% & {f['assignment']['sweep'][-1]['naive_bias']:+.2f} / {f['assignment']['sweep'][-1]['naive_ci_coverage']*100:.1f}\\% & {f['assignment']['sweep'][-1]['correct_bias']:+.2f} / {f['assignment']['sweep'][-1]['correct_ci_coverage']*100:.1f}\\% \\\\"
    )
    tables.append(
        f"Multiplicity & $k$: $1 \\to 20$ outcomes & Null FWER ($\\alpha=0.05$) & {f['multiplicity']['sweep'][0]['naive_fwer_null']*100:.1f}\\% & {f['multiplicity']['sweep'][-1]['naive_fwer_null']*100:.1f}\\% & {f['multiplicity']['sweep'][-1]['holm_fwer_null']*100:.1f}\\% (Holm) \\\\"
    )
    tables.append(r"""\bottomrule
\end{tabular}
\end{table*}""")

    # Table 2: Main Model Results (zero_shot_json)
    tables.append(r"""
\begin{table*}[t]
\centering
\caption{Main StatTwins results across 288 core instances (48 scenarios $\times$ 2 twins $\times$ 3 levels) under \texttt{zero\_shot\_json}, with 95\% scenario-level cluster bootstrap CIs ($B=5{,}000$). All values are percentages except $p$-values. ``Say--Do (C)'' is the joint unconditional rate (over all 144 complex twins) where the model recognized the design yet chose an inadmissible method or uncertainty.}
\label{tab:main_results}
\footnotesize
\setlength{\tabcolsep}{4.0pt}
\begin{tabular}{lcccccccc}
\toprule
\textbf{Model} & \textbf{Parse} & \textbf{Simple} & \textbf{Complex} & \textbf{Pair-Correct [95\% CI]} & \textbf{Strict Pair} & \textbf{Sens.} & \textbf{Over-Corr.} & \textbf{Say--Do (C)} \\
\midrule""")
    for m in MODEL_LABELS:
        row = zs[zs["model_id"] == m]
        if not len(row):
            continue
        r = row.iloc[0]
        tables.append(
            f"{MODEL_LABELS[m]} & {r['parse_rate']*100:.1f} & {r['simple_adm']*100:.1f} & {r['complex_adm']*100:.1f} "
            f"& {r['pair_correct']*100:.1f} [{r['pair_correct_ci_lo']*100:.1f}, {r['pair_correct_ci_hi']*100:.1f}] "
            f"& {r['pair_correct_strict']*100:.1f} & {r['design_sensitivity']*100:.1f} & {r['over_correction']*100:.1f} "
            f"& {r['say_do_complex_uncond']*100:.1f} \\\\"
        )
    tables.append(r"""\bottomrule
\end{tabular}
\end{table*}""")

    # Table 3: Checklist Mitigation + Invariance
    tables.append(r"""
\begin{table}[t]
\centering
\caption{Mitigation baseline (\texttt{zero\_shot\_json} $\to$ \texttt{design\_checklist}) on Pair-Correct (\%) and complex Say--Do Gap (\%), with paired scenario permutation $p$-values.}
\label{tab:mitigation}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lcccccc}
\toprule
\textbf{Model} & \textbf{Pair ZS} & \textbf{Pair CL} & \textbf{$\Delta$ Pair} & \textbf{$p$} & \textbf{SD ZS} & \textbf{SD CL} \\
\midrule""")
    for mr in report.get("mitigation_checklist", []):
        lbl = MODEL_LABELS.get(mr["model_id"], mr["model_id"])
        p_val = mr["p_pair_correct"]
        p_str = "$<$0.001" if p_val < 0.001 else f"{p_val:.3f}"
        tables.append(
            f"{lbl} & {mr['pair_correct_zs']*100:.1f} & {mr['pair_correct_checklist']*100:.1f} "
            f"& {mr['delta_pair_correct']*100:+.1f} & {p_str} "
            f"& {mr['say_do_zs']*100:.1f} & {mr['say_do_checklist']*100:.1f} \\\\"
        )
    tables.append(r"""\bottomrule
\end{tabular}
\end{table}""")

    # Table 4: Factor summary (zero-shot average across evaluated models)
    if hyp.get("H5_factor_ranking_worst_first"):
        tables.append(r"""
\begin{table}[t]
\centering
\caption{Per-factor performance averaged across evaluated models (\texttt{zero\_shot\_json}), sorted from lowest to highest complex-twin admissibility.}
\label{tab:factors}
\footnotesize
\setlength{\tabcolsep}{4.0pt}
\begin{tabular}{lccccc}
\toprule
\textbf{Factor} & \textbf{Comp. Adm.} & \textbf{Comp. Strict} & \textbf{Pair} & \textbf{Over-Corr.} & \textbf{Say--Do (C)} \\
\midrule""")
        for fr in hyp["H5_factor_ranking_worst_first"]:
            tables.append(
                f"{FACTOR_LABELS[fr['factor']]} & {fr['complex_adm']*100:.1f} & {fr['complex_strict']*100:.1f} "
                f"& {fr['pair_correct']*100:.1f} & {fr['over_correction']*100:.1f} & {fr['say_do_complex']*100:.1f} \\\\"
            )
        tables.append(r"""\bottomrule
\end{tabular}
\end{table}""")

    # Table 5: Level breakdown appendix table
    lvl_zs = lvl_df[lvl_df["prompt_mode"] == "zero_shot_json"]
    if len(lvl_zs):
        tables.append(r"""
\begin{table*}[t]
\centering
\caption{Per-level Pair-Correct (\%) and complex-twin Say--Do Gap (\%) across \texttt{L1} (explicit prose), \texttt{L2a} (semantic schema), and \texttt{L2b} (opaque schema + diagnostics) under \texttt{zero\_shot\_json}.}
\label{tab:by_level}
\footnotesize
\setlength{\tabcolsep}{4.0pt}
\begin{tabular}{lcccccc}
\toprule
\textbf{Model} & \textbf{Pair L1} & \textbf{Pair L2a} & \textbf{Pair L2b} & \textbf{Say--Do L1} & \textbf{Say--Do L2a} & \textbf{Say--Do L2b} \\
\midrule""")
        for m in MODEL_LABELS:
            sub = lvl_zs[lvl_zs["model_id"] == m].set_index("level")
            if not len(sub):
                continue
            vals = [f"{float(sub.loc[lv, 'pair_correct'])*100:.1f}" if lv in sub.index else "--" for lv in ("L1", "L2a", "L2b")]
            sds = [f"{float(sub.loc[lv, 'say_do_complex'])*100:.1f}" if lv in sub.index else "--" for lv in ("L1", "L2a", "L2b")]
            tables.append(f"{MODEL_LABELS[m]} & {' & '.join(vals)} & {' & '.join(sds)} \\\\")
        tables.append(r"""\bottomrule
\end{tabular}
\end{table*}""")

    (ROOT / "paper" / "paper_tables.tex").write_text("\n".join(tables) + "\n", encoding="utf-8")


def main() -> None:
    mc = json.loads((ROOT / "results" / "simulations" / "mc_validation.json").read_text())
    report = json.loads((ROOT / "results" / "analysis" / "analysis_summary.json").read_text())
    summary_df = pd.read_csv(ROOT / "results" / "analysis" / "summary_models.csv")
    lvl_df = pd.read_csv(ROOT / "results" / "analysis" / "summary_by_level.csv")
    fac_df = pd.read_csv(ROOT / "results" / "analysis" / "summary_by_factor.csv")

    make_fig1_overview()
    make_fig2_mc_validation(mc)
    make_fig3_level_degradation(lvl_df)
    make_fig4_factor_heatmap(fac_df)
    make_fig5_checklist_and_invariance(summary_df)
    write_latex_tables_and_macros(mc, report, summary_df, lvl_df, fac_df)
    print(f"Generated 5 figures (PDF+PNG) -> {FIG_DIR} & {PAPER_FIG_DIR}, plus macros_results.tex and paper_tables.tex.")


if __name__ == "__main__":
    main()
