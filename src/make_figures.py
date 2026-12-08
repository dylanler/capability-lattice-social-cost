"""
Generate 5 publication-grade 300-DPI PNG + SVG figures from results/analysis_summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Publication-grade styling + Okabe-Ito colorblind-safe palette
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

PALETTE = {
    "agentic": "#D55E00",          # Vermilion
    "tool_only": "#CC79A7",        # Reddish purple
    "balanced": "#009E73",         # Bluish green
    "social_aesthetic": "#0072B2", # Blue
    "random": "#666666",           # Neutral gray
    "tool_use": "#D55E00",
    "math": "#E69F00",
    "social_tom": "#0072B2",
    "aesthetic_moral": "#009E73",
}

STRAT_LABELS = {
    "agentic": "Agentic (Tool+Math)",
    "balanced": "Balanced (All 4)",
    "social_aesthetic": "Social/Aesthetic",
    "random": "Random (3-seed)",
    "tool_only": "Tool-Only",
}


def save_fig(fig: plt.Figure, out_dir: Path, name: str):
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}.png and {name}.svg")


def make_fig1_lattice_overlap(data: dict, out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel A: 4x4 Jaccard@50% heatmap with Cosine in parentheses
    jacc = np.array(data["pairwise_matrices_mean"]["jaccard_50"])
    cos = np.array(data["pairwise_matrices_mean"]["cosine"])
    labels = ["Tool-Use\n/ JSON", "Math /\nSymbolic", "Social /\nToM", "Aesthetic\n/ Moral"]

    im = ax1.imshow(jacc, cmap="YlGnBu", vmin=0.45, vmax=1.0, aspect="auto")
    ax1.set_xticks(range(4))
    ax1.set_yticks(range(4))
    ax1.set_xticklabels(labels)
    ax1.set_yticklabels(labels)
    ax1.grid(False)
    for i in range(4):
        for j in range(4):
            val = jacc[i, j]
            cval = cos[i, j]
            color = "white" if val > 0.78 else "#1a1a1a"
            ax1.text(j, i, f"{val:.2f}\n(cos {cval:.2f})", ha="center", va="center", color=color, fontsize=8.5, fontweight="bold" if i != j else "normal")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Mean Top-50% Jaccard Overlap", fontsize=9)
    ax1.set_title("A. Pairwise Domain Expert Lattice Overlap\n(16-Layer Mean, Output-Norm Saliency)")

    # Panel B: Layer-by-layer Instrumental vs Social/Aesthetic Jaccard vs Null & Ceiling
    rows = data["layer_overlap"]
    layers = [r["layer"] for r in rows]
    j50 = [r["jacc_50"] for r in rows]
    j50_null = [r["jacc_50_null_mean"] for r in rows]
    j50_ceil = [r["jacc_50_within_ceiling"] for r in rows]
    j50_tt = [r["jacc50_tool_vs_tom"] for r in rows]

    ax2.plot(layers, j50_null, "--", color="#777777", lw=1.8, label="Label-Shuffle Null (500 perms)")
    ax2.plot(layers, j50_ceil, ":", color="#009E73", lw=2.0, label="Within-Supergroup Split-Half Ceiling")
    ax2.plot(layers, j50, "-o", color="#0072B2", lw=2.3, ms=5.5, label="Instrumental vs. Social/Aesthetic")
    ax2.plot(layers, j50_tt, "-s", color="#D55E00", lw=1.8, ms=4.5, alpha=0.85, label="Tool-Use vs. Social/ToM (Length-Matched)")
    ax2.fill_between(layers, j50, j50_null, color="#0072B2", alpha=0.10, label="Specialization Gap vs. Null")

    ax2.set_xlabel("OLMoE Transformer Layer (0 = Embedding-Adjacent, 15 = Output)")
    ax2.set_ylabel("Top-50% Expert Set Jaccard Overlap")
    ax2.set_xticks(layers)
    ax2.set_ylim(0.35, 1.02)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.3)
    ax2.set_title("B. Layer-Wise Lattice Divergence vs. Permutation Null")

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, out_dir, "fig1_lattice_overlap")


def make_fig2_pruning_curves(data: dict, out_dir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), sharex=True, sharey=False)
    ps = data["pruning_summary"]
    ratios = [0, 10, 25, 40, 50]
    domains = ["tool_use", "math", "social_tom", "aesthetic_moral"]
    titles = [
        "A. Tool-Use / JSON Function Calling (Instrumental)",
        "B. Math / Symbolic Reasoning (Instrumental)",
        "C. Social Cognition / Theory of Mind (Social)",
        "D. Aesthetic & Moral Taste Judgment (Aesthetic)",
    ]
    strats = ["agentic", "balanced", "social_aesthetic", "random"]
    markers = {"agentic": "o", "balanced": "s", "social_aesthetic": "^", "random": "D"}
    linestyles = {"agentic": "-", "balanced": "-", "social_aesthetic": "--", "random": ":"}

    for ax, dom, title in zip(axes.flat, domains, titles):
        for strat in strats:
            ys, lo, hi = [], [], []
            for r in ratios:
                ck = "baseline_0" if r == 0 else f"{strat}_{r}"
                d_stat = ps[ck][dom]
                ys.append(d_stat["acc"] * 100.0)
                lo.append(d_stat["acc_ci"][0] * 100.0)
                hi.append(d_stat["acc_ci"][1] * 100.0)
            ax.plot(
                ratios,
                ys,
                linestyle=linestyles[strat],
                marker=markers[strat],
                color=PALETTE[strat],
                lw=2.2,
                ms=6,
                label=STRAT_LABELS[strat],
            )
            if strat in ("agentic", "balanced", "social_aesthetic"):
                ax.fill_between(ratios, lo, hi, color=PALETTE[strat], alpha=0.10)

        ax.axhline(25.0, color="#999999", ls="-.", lw=1.0, alpha=0.7)
        ax.text(1.0, 20.2, "Random chance (25%)", fontsize=8, color="#666666")
        ax.set_title(title, fontsize=10.5)
        ax.set_xticks(ratios)
        ax.set_ylim(18, 98)
        ax.set_ylabel("Out-of-Sample Accuracy (%)")

    axes[1, 0].set_xlabel("Experts Pruned per Layer (%)")
    axes[1, 1].set_xlabel("Experts Pruned per Layer (%)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 1.02), fontsize=9.5)
    fig.suptitle(
        "Out-of-Sample Capability Retention Across Structured MoE Pruning Strategies (OLMoE-1B-7B, 2-Fold CV)",
        fontsize=12.5,
        fontweight="bold",
        y=1.06,
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_pruning_curves")


def make_fig3_pareto_and_nll(data: dict, out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.08, 1.15]})
    ps = data["pruning_summary"]

    # Panel A: Pareto frontier (Tool-Use Acc vs Social+Aesthetic Acc across strategies at 25%, 40%, 50%)
    base_tool = ps["baseline_0"]["tool_use"]["acc"] * 100.0
    base_soc = ps["baseline_0"]["social_aesthetic"]["acc"] * 100.0
    ax1.scatter([base_tool], [base_soc], s=170, marker="*", color="#111111", zorder=10, label="Unpruned Baseline (0%)")
    ax1.annotate("Baseline (0%)", (base_tool, base_soc), xytext=(-68, 6), textcoords="offset points", fontsize=8.5, fontweight="bold")

    strats = ["agentic", "balanced", "social_aesthetic", "random"]
    markers = {"agentic": "o", "balanced": "s", "social_aesthetic": "^", "random": "D"}
    for strat in strats:
        xs, ys = [base_tool], [base_soc]
        for r in [10, 25, 40, 50]:
            ck = f"{strat}_{r}"
            xs.append(ps[ck]["tool_use"]["acc"] * 100.0)
            ys.append(ps[ck]["social_aesthetic"]["acc"] * 100.0)
        ax1.plot(xs, ys, linestyle="-", marker=markers[strat], color=PALETTE[strat], lw=2.0, ms=6.5, label=STRAT_LABELS[strat])
        # Label 50% endpoint
        offset_map = {
            "agentic": (6, -12),
            "balanced": (6, 4),
            "social_aesthetic": (-22, 8),
            "random": (6, -4),
        }
        ox, oy = offset_map[strat]
        ax1.annotate(f"50%", (xs[-1], ys[-1]), xytext=(ox, oy), textcoords="offset points", fontsize=8.5, color=PALETTE[strat], fontweight="bold")

    ax1.set_xlabel("Tool-Use / JSON Accuracy (%)")
    ax1.set_ylabel("Social + Aesthetic Combined Accuracy (%)")
    ax1.set_title("A. Instrumental vs. Social/Aesthetic Pareto Trajectories\n(0% → 10% → 25% → 40% → 50% Pruned)")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.5)

    # Panel B: Decision Log-Prob Confidence Margin at 50% Pruning across all 4 domains
    domains = ["tool_use", "math", "social_tom", "aesthetic_moral"]
    d_labels = ["Tool-Use\n/ JSON", "Math /\nSymbolic", "Social /\nToM", "Aesthetic\n/ Moral"]
    x = np.arange(len(domains))
    bar_specs = [
        ("baseline_0", "Baseline (0%)", "#222222"),
        ("agentic_50", "Agentic 50%", PALETTE["agentic"]),
        ("balanced_50", "Balanced 50%", PALETTE["balanced"]),
        ("social_aesthetic_50", "Social/Aes 50%", PALETTE["social_aesthetic"]),
        ("random_50", "Random 50%", PALETTE["random"]),
    ]
    w = 0.16
    ax2.axhline(0.0, color="#333333", lw=0.9)
    for idx, (ck, lbl, col) in enumerate(bar_specs):
        vals = [ps[ck][d]["margin"] for d in domains]
        bars = ax2.bar(x + (idx - 2.0) * w, vals, width=w, color=col, label=lbl, alpha=0.90)
        for b, val in zip(bars, vals):
            y_pos = val + 0.18 if val >= 0 else val - 0.55
            ax2.text(b.get_x() + b.get_width() / 2, y_pos, f"{val:+.1f}", ha="center", va="bottom", fontsize=6.8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(d_labels)
    ax2.set_ylim(-3.2, 8.8)
    ax2.set_ylabel("Mean Log-Prob Margin: log P(correct) − max log P(wrong)")
    ax2.set_title("B. Continuous Decision Margin at 50% Pruning\n(Higher = Stronger Correct-Answer Confidence)")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.0, ncol=2)

    fig.tight_layout(w_pad=2.5)
    save_fig(fig, out_dir, "fig3_social_lobotomy_pareto")


def make_fig4_subskill_and_json(data: dict, out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: 16 Subskills Accuracy Drop at 50% (Agentic vs Balanced)
    subs = data["subskill_breakdown"]
    # Sort by agentic_50_drop_pp ascending (worst drop at top)
    subs_sorted = sorted(subs, key=lambda r: r["agentic_50_drop_pp"])
    pretty = {
        "schema_dispatch": "Tool: Schema Dispatch",
        "param_extraction": "Tool: Param Extraction",
        "error_recovery": "Tool: Error Recovery",
        "chaining_abstention": "Tool: Chaining & Abstain",
        "arithmetic_rates": "Math: Arithmetic & Rates",
        "algebra_systems": "Math: Algebra & Systems",
        "combinatorics_prob": "Math: Comb. & Prob.",
        "formal_logic": "Math: Formal Logic",
        "first_order_fb": "ToM: 1st-Order False Belief",
        "second_order_tom": "ToM: 2nd-Order Belief",
        "pragmatics_irony": "ToM: Pragmatics & Irony",
        "faux_pas_empathy": "ToM: Faux Pas & Empathy",
        "prose_craft": "Taste: Prose Craft",
        "design_principles": "Taste: Design Principles",
        "moral_reasoning": "Taste: Moral Dilemmas",
        "cultural_taste": "Taste: Cultural Taste",
    }
    y = np.arange(len(subs_sorted))
    ag_drops = [r["agentic_50_drop_pp"] for r in subs_sorted]
    bal_drops = [r["balanced_50_drop_pp"] for r in subs_sorted]
    y_labels = [pretty.get(r["subskill"], r["subskill"]) for r in subs_sorted]

    ax1.axvline(0, color="#333333", lw=1.0)
    for i in range(len(subs_sorted)):
        ax1.plot([ag_drops[i], bal_drops[i]], [i, i], color="#bbbbbb", lw=1.6, zorder=1)
    ax1.scatter(ag_drops, y, color=PALETTE["agentic"], s=58, zorder=3, label="Agentic 50% Pruned")
    ax1.scatter(bal_drops, y, color=PALETTE["balanced"], marker="s", s=52, zorder=3, label="Balanced 50% Pruned")

    ax1.set_yticks(y)
    ax1.set_yticklabels(y_labels, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Accuracy Change vs. Unpruned Baseline (percentage points)")
    ax1.set_title("A. Fine-Grained Failure Modes Across All 16 Subskills (50% Pruned)")
    ax1.legend(loc="lower left", frameon=True, fontsize=8.5)

    # Panel B: Generative JSON Tool-Calling Validity & Tool Match Rate
    jgen = data["json_gen_results"]
    conds = [
        ("baseline_0", "Baseline\n(0%)"),
        ("agentic_40", "Agentic\n40%"),
        ("balanced_40", "Balanced\n40%"),
        ("social_aesthetic_40", "Social/Aes\n40%"),
        ("random_s0_40", "Random\n40%"),
        ("agentic_50", "Agentic\n50%"),
        ("balanced_50", "Balanced\n50%"),
        ("social_aesthetic_50", "Social/Aes\n50%"),
    ]
    conds = [(k, lbl) for k, lbl in conds if k in jgen]
    x2 = np.arange(len(conds))
    valid_rates = [jgen[k]["valid_json_rate"] * 100.0 for k, _ in conds]
    tool_rates = [jgen[k]["tool_match_rate"] * 100.0 for k, _ in conds]

    w2 = 0.36
    b1 = ax2.bar(x2 - w2 / 2, valid_rates, width=w2, color="#0072B2", alpha=0.88, label="Valid JSON Syntax (%)")
    b2 = ax2.bar(x2 + w2 / 2, tool_rates, width=w2, color="#D55E00", alpha=0.88, label="Correct Tool Name (%)")
    for b, val in zip(b1, valid_rates):
        ax2.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.0f}", ha="center", va="bottom", fontsize=7.8)
    for b, val in zip(b2, tool_rates):
        ax2.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.0f}", ha="center", va="bottom", fontsize=7.8)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in conds], fontsize=7.6)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Generative Tool-Call Success (%)")
    ax2.set_title("B. Ecological Validity: Free-Form JSON Tool Calling\n(n=100 Tool-Use Prompts, Greedy Decoding)")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, out_dir, "fig4_subskill_breakdown")


def make_fig5_routing_manifold(data: dict, out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: 2D PCA of 400 prompt routing profiles
    pts = data["pca_points"]
    var_exp = data["pca_variance_explained"]
    dom_order = ["tool_use", "math", "social_tom", "aesthetic_moral"]
    dom_names = {
        "tool_use": "Tool-Use / JSON",
        "math": "Math / Symbolic",
        "social_tom": "Social / ToM",
        "aesthetic_moral": "Aesthetic / Moral",
    }
    dom_markers = {"tool_use": "o", "math": "D", "social_tom": "^", "aesthetic_moral": "s"}

    for d in dom_order:
        sub = [p for p in pts if p["domain"] == d]
        ax1.scatter(
            [p["pc1"] for p in sub],
            [p["pc2"] for p in sub],
            c=PALETTE[d],
            marker=dom_markers[d],
            s=28,
            alpha=0.72,
            edgecolors="white",
            linewidths=0.35,
            label=dom_names[d],
        )
    ax1.set_xlabel(f"Routing PC1 ({var_exp[0]*100:.1f}% variance)")
    ax1.set_ylabel(f"Routing PC2 ({var_exp[1]*100:.1f}% variance)")
    ax1.set_title("A. Prompt-Level MoE Routing Geometry\n(400 Prompts × 1,024 Experts, 2D PCA)")
    ax1.legend(loc="best", frameon=True, fontsize=8.5)

    # Panel B: Layer-wise 80% coverage set size & shared core + 2-way probe accuracy
    rows = data["layer_overlap"]
    layers = [r["layer"] for r in rows]
    core = [r["shared_core_80_size"] for r in rows]
    cov_inst = [r["cov80_inst_size"] for r in rows]
    cov_soc = [r["cov80_soc_size"] for r in rows]
    probe2 = [r["probe_2way_acc"] * 100.0 for r in rows]

    ax2.bar(layers, core, color="#4C72B0", alpha=0.75, label="Shared 4-Domain Core (in all 80% sets)")
    ax2.plot(layers, cov_inst, "-o", color=PALETTE["agentic"], lw=2.0, ms=4.5, label="Instrumental 80% Coverage Set Size")
    ax2.plot(layers, cov_soc, "-s", color=PALETTE["balanced"], lw=2.0, ms=4.5, label="Social/Aesthetic 80% Coverage Set Size")
    ax2.set_xlabel("OLMoE Transformer Layer")
    ax2.set_ylabel("Number of Experts (out of 64)")
    ax2.set_xticks(layers)
    ax2.set_ylim(0, 62)

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.plot(layers, probe2, "--^", color="#222222", lw=1.6, ms=4, alpha=0.8, label="2-Way Linear Probe Acc (%)")
    ax2b.set_ylabel("2-Way Domain Probe Accuracy (%)", color="#222222")
    ax2b.set_ylim(50, 105)
    ax2b.grid(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, fontsize=7.6)
    ax2.set_title("B. 80%-Contribution Coverage Sets,\nShared Core & 2-Way Probe Separability")

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, out_dir, "fig5_routing_manifold_pca")


def main():
    res_dir = Path("results")
    fig_dir = Path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    with open(res_dir / "analysis_summary.json") as f:
        data = json.load(f)

    print("Generating publication-grade 300-DPI PNG + SVG figures...")
    make_fig1_lattice_overlap(data, fig_dir)
    make_fig2_pruning_curves(data, fig_dir)
    make_fig3_pareto_and_nll(data, fig_dir)
    make_fig4_subskill_and_json(data, fig_dir)
    make_fig5_routing_manifold(data, fig_dir)
    print("All 5 figures generated cleanly!")


if __name__ == "__main__":
    main()
