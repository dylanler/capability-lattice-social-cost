"""
Statistical analysis pipeline for:
  "Does Capability-Lattice Pruning Lobotomize Social and Aesthetic Cognition?"

Reads:
  - results/benchmark_400.json
  - results/routing_profiles.npz
  - results/experiment_results.json

Outputs:
  - results/analysis_summary.json
  - results/pruning_table.csv
  - results/layer_overlap.csv
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

DOMAINS = ["tool_use", "math", "social_tom", "aesthetic_moral"]
DOMAIN_LABELS = {
    "tool_use": "Tool-Use / JSON",
    "math": "Math / Symbolic",
    "social_tom": "Social / ToM",
    "aesthetic_moral": "Aesthetic / Moral",
}
RATIOS = [10, 25, 40, 50]


def normalize_dist(v: np.ndarray) -> np.ndarray:
    s = np.sum(v, axis=-1, keepdims=True)
    return v / np.clip(s, 1e-12, None)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = normalize_dist(np.asarray(p, dtype=np.float64))
    q = normalize_dist(np.asarray(q, dtype=np.float64))
    m = 0.5 * (p + q)
    eps = 1e-12
    kl_pm = np.sum(p * np.log2(np.clip(p, eps, None) / np.clip(m, eps, None)))
    kl_qm = np.sum(q * np.log2(np.clip(q, eps, None) / np.clip(m, eps, None)))
    return float(0.5 * (kl_pm + kl_qm))


def jaccard_sets(s1: set, s2: set) -> float:
    if not s1 and not s2:
        return 1.0
    return len(s1 & s2) / len(s1 | s2)


def coverage_set(weights: np.ndarray, p: float = 0.80) -> set:
    dist = normalize_dist(weights)
    order = np.argsort(dist)[::-1]
    cum = 0.0
    chosen = set()
    for idx in order:
        chosen.add(int(idx))
        cum += float(dist[idx])
        if cum >= p:
            break
    return chosen


def top_r_set(weights: np.ndarray, retain_frac: float) -> set:
    k = int(round(len(weights) * retain_frac))
    order = np.argsort(weights)[::-1]
    return set(int(i) for i in order[:k])


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 5000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    vals = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(vals))
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boot_means = np.mean(vals[idx], axis=1)
    alpha = (1.0 - ci) / 2.0
    lo = float(np.quantile(boot_means, alpha))
    hi = float(np.quantile(boot_means, 1.0 - alpha))
    return mean, lo, hi


def mcnemar_exact(c1: np.ndarray, c2: np.ndarray) -> Tuple[float, int, int]:
    """Exact two-sided McNemar test on paired binary correctness vectors."""
    c1 = np.asarray(c1, dtype=int)
    c2 = np.asarray(c2, dtype=int)
    n10 = int(np.sum((c1 == 1) & (c2 == 0)))  # c1 right, c2 wrong
    n01 = int(np.sum((c1 == 0) & (c2 == 1)))  # c1 wrong, c2 right
    n_disc = n10 + n01
    if n_disc == 0:
        return 1.0, n10, n01
    p_val = float(stats.binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue)
    return p_val, n10, n01


def paired_wilcoxon(x: np.ndarray, y: np.ndarray) -> float:
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    if np.allclose(diff, 0.0):
        return 1.0
    try:
        res = stats.wilcoxon(diff, alternative="two-sided")
        return float(res.pvalue)
    except Exception:
        return 1.0


def main():
    res_dir = Path("results")
    with open(res_dir / "benchmark_400.json") as f:
        items = json.load(f)
    with open(res_dir / "experiment_results.json") as f:
        exp = json.load(f)
    prof = np.load(res_dir / "routing_profiles.npz")

    routing_weights = prof["routing_weights"]  # (400, 16, 64)
    activation_freq = prof["activation_freq"]  # (400, 16, 64)
    output_norms = prof["output_norms"]        # (400, 16, 64)
    contrib_shares = prof["contrib_shares"]    # (400, 16, 64)
    token_lengths = prof["token_lengths"]      # (400,)

    n_items, n_layers, n_experts = output_norms.shape
    item_domains = np.array([it["domain"] for it in items])
    item_subskills = np.array([it["subskill"] for it in items])
    dom_idx = {d: np.where(item_domains == d)[0] for d in DOMAINS}
    inst_idx = np.concatenate([dom_idx["tool_use"], dom_idx["math"]])
    soc_idx = np.concatenate([dom_idx["social_tom"], dom_idx["aesthetic_moral"]])

    # ------------------------------------------------------------------
    # 1. Domain Mean Profiles & Pairwise Layer-Wise Overlap Matrices
    # ------------------------------------------------------------------
    dom_on = {d: normalize_dist(output_norms[dom_idx[d]].mean(axis=0)) for d in DOMAINS}
    inst_on = normalize_dist(0.5 * dom_on["tool_use"] + 0.5 * dom_on["math"])
    soc_on = normalize_dist(0.5 * dom_on["social_tom"] + 0.5 * dom_on["aesthetic_moral"])

    # Pairwise 4x4 matrices averaged across layers & per-layer
    cos_4x4_per_layer = np.zeros((n_layers, 4, 4))
    js_4x4_per_layer = np.zeros((n_layers, 4, 4))
    jacc50_4x4_per_layer = np.zeros((n_layers, 4, 4))
    jacc75_4x4_per_layer = np.zeros((n_layers, 4, 4))

    for l in range(n_layers):
        for i, d1 in enumerate(DOMAINS):
            for j, d2 in enumerate(DOMAINS):
                cos_4x4_per_layer[l, i, j] = cosine_sim(dom_on[d1][l], dom_on[d2][l])
                js_4x4_per_layer[l, i, j] = js_divergence(dom_on[d1][l], dom_on[d2][l])
                jacc50_4x4_per_layer[l, i, j] = jaccard_sets(
                    top_r_set(dom_on[d1][l], 0.50), top_r_set(dom_on[d2][l], 0.50)
                )
                jacc75_4x4_per_layer[l, i, j] = jaccard_sets(
                    top_r_set(dom_on[d1][l], 0.75), top_r_set(dom_on[d2][l], 0.75)
                )

    # Instrumental vs Social/Aesthetic per-layer metrics + 500-trial Label-Shuffle Null + Split-Half Ceiling
    rng = np.random.default_rng(2026)
    n_perm = 500
    layer_rows = []
    for l in range(n_layers):
        cos_is = cosine_sim(inst_on[l], soc_on[l])
        js_is = js_divergence(inst_on[l], soc_on[l])
        jacc_50 = jaccard_sets(top_r_set(inst_on[l], 0.50), top_r_set(soc_on[l], 0.50))
        jacc_60 = jaccard_sets(top_r_set(inst_on[l], 0.60), top_r_set(soc_on[l], 0.60))
        jacc_75 = jaccard_sets(top_r_set(inst_on[l], 0.75), top_r_set(soc_on[l], 0.75))
        jacc_90 = jaccard_sets(top_r_set(inst_on[l], 0.90), top_r_set(soc_on[l], 0.90))

        # 80% coverage sets & shared core (arXiv:2612.00738 style)
        cov80 = {d: coverage_set(dom_on[d][l], 0.80) for d in DOMAINS}
        shared_core = set.intersection(*cov80.values())
        cov80_inst = coverage_set(inst_on[l], 0.80)
        cov80_soc = coverage_set(soc_on[l], 0.80)
        core_removed_jacc80 = jaccard_sets(cov80_inst - shared_core, cov80_soc - shared_core)

        # Label-shuffle permutation null for Jacc@50% and JS
        null_jacc50 = []
        null_js = []
        all_l = output_norms[:, l, :]  # (400, 64)
        for _ in range(n_perm):
            perm = rng.permutation(n_items)
            p_a = normalize_dist(all_l[perm[:200]].mean(axis=0))
            p_b = normalize_dist(all_l[perm[200:]].mean(axis=0))
            null_jacc50.append(jaccard_sets(top_r_set(p_a, 0.50), top_r_set(p_b, 0.50)))
            null_js.append(js_divergence(p_a, p_b))

        # Within-supergroup split-half ceiling
        within_j50_inst = jaccard_sets(
            top_r_set(normalize_dist(all_l[inst_idx[0::2]].mean(axis=0)), 0.50),
            top_r_set(normalize_dist(all_l[inst_idx[1::2]].mean(axis=0)), 0.50),
        )
        within_j50_soc = jaccard_sets(
            top_r_set(normalize_dist(all_l[soc_idx[0::2]].mean(axis=0)), 0.50),
            top_r_set(normalize_dist(all_l[soc_idx[1::2]].mean(axis=0)), 0.50),
        )

        # Linear probe separability (5-fold CV)
        X_l = StandardScaler().fit_transform(all_l)
        y_4 = item_domains
        y_2 = np.array(["instrumental" if d in ("tool_use", "math") else "social_aesthetic" for d in item_domains])
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        probe_4 = float(cross_val_score(LogisticRegression(max_iter=500, C=1.0), X_l, y_4, cv=cv).mean())
        probe_2 = float(cross_val_score(LogisticRegression(max_iter=500, C=1.0), X_l, y_2, cv=cv).mean())

        # Length-matched Tool-Use vs Social/ToM control (nearly identical word/token lengths)
        js_tool_tom = js_divergence(dom_on["tool_use"][l], dom_on["social_tom"][l])
        jacc50_tool_tom = jaccard_sets(
            top_r_set(dom_on["tool_use"][l], 0.50), top_r_set(dom_on["social_tom"][l], 0.50)
        )

        layer_rows.append({
            "layer": l,
            "cos_inst_vs_soc": round(cos_is, 4),
            "js_inst_vs_soc": round(js_is, 5),
            "js_null_mean": round(float(np.mean(null_js)), 5),
            "js_p_val": round(float((np.sum(np.array(null_js) >= js_is) + 1) / (n_perm + 1)), 4),
            "jacc_50": round(jacc_50, 4),
            "jacc_60": round(jacc_60, 4),
            "jacc_75": round(jacc_75, 4),
            "jacc_90": round(jacc_90, 4),
            "jacc_50_null_mean": round(float(np.mean(null_jacc50)), 4),
            "jacc_50_p_val": round(float((np.sum(np.array(null_jacc50) <= jacc_50) + 1) / (n_perm + 1)), 4),
            "jacc_50_within_ceiling": round(0.5 * (within_j50_inst + within_j50_soc), 4),
            "shared_core_80_size": len(shared_core),
            "cov80_inst_size": len(cov80_inst),
            "cov80_soc_size": len(cov80_soc),
            "core_removed_jacc80": round(core_removed_jacc80, 4),
            "probe_4way_acc": round(probe_4, 4),
            "probe_2way_acc": round(probe_2, 4),
            "js_tool_vs_tom": round(js_tool_tom, 5),
            "jacc50_tool_vs_tom": round(jacc50_tool_tom, 4),
        })

    # 2D PCA over concatenated all-layer normalized prompt routing profiles
    flat_profiles = output_norms.reshape(n_items, -1)
    flat_scaled = StandardScaler().fit_transform(flat_profiles)
    pca = PCA(n_components=2, random_state=42)
    coords_2d = pca.fit_transform(flat_scaled)
    pca_points = [
        {
            "id": items[i]["id"],
            "domain": items[i]["domain"],
            "subskill": items[i]["subskill"],
            "pc1": round(float(coords_2d[i, 0]), 3),
            "pc2": round(float(coords_2d[i, 1]), 3),
            "tok_len": int(token_lengths[i]),
        }
        for i in range(n_items)
    ]

    # ------------------------------------------------------------------
    # 2. Pruning Sweep Summary + Bootstrap CIs + Statistical Tests
    # ------------------------------------------------------------------
    eval_res = exp["eval_results"]

    def summarize_condition(cond_keys: List[str]) -> Dict:
        """Aggregate metrics across 1 condition key (or average across random seeds)."""
        out = {}
        # Build per-item averaged vectors across seeds if multiple keys
        corr_mat = np.array([[r["correct"] for r in eval_res[k]] for k in cond_keys], dtype=np.float64)
        prob_mat = np.array([[r["correct_prob"] for r in eval_res[k]] for k in cond_keys], dtype=np.float64)
        marg_mat = np.array([[r["log_prob_margin"] for r in eval_res[k]] for k in cond_keys], dtype=np.float64)
        nll_mat = np.array([[r["gold_nll"] for r in eval_res[k]] for k in cond_keys], dtype=np.float64)

        item_corr = corr_mat.mean(axis=0)
        item_prob = prob_mat.mean(axis=0)
        item_marg = marg_mat.mean(axis=0)
        item_nll = nll_mat.mean(axis=0)

        groups = {
            **{d: dom_idx[d] for d in DOMAINS},
            "instrumental": inst_idx,
            "social_aesthetic": soc_idx,
            "overall": np.arange(n_items),
        }
        for gname, gidx in groups.items():
            acc_m, acc_lo, acc_hi = bootstrap_ci(item_corr[gidx])
            prob_m, prob_lo, prob_hi = bootstrap_ci(item_prob[gidx])
            marg_m, marg_lo, marg_hi = bootstrap_ci(item_marg[gidx])
            nll_m, nll_lo, nll_hi = bootstrap_ci(item_nll[gidx])
            out[gname] = {
                "acc": round(acc_m, 4),
                "acc_ci": [round(acc_lo, 4), round(acc_hi, 4)],
                "prob": round(prob_m, 4),
                "margin": round(marg_m, 4),
                "margin_ci": [round(marg_lo, 4), round(marg_hi, 4)],
                "gold_nll": round(nll_m, 4),
                "gold_nll_ci": [round(nll_lo, 4), round(nll_hi, 4)],
            }
        return out

    pruning_summary: Dict[str, Dict] = {}
    pruning_summary["baseline_0"] = summarize_condition(["baseline_0"])

    for strat in ["agentic", "tool_only", "balanced", "social_aesthetic"]:
        for r in RATIOS:
            k = f"{strat}_{r}"
            if k in eval_res:
                pruning_summary[k] = summarize_condition([k])

    for r in RATIOS:
        rand_keys = [f"random_s{s}_{r}" for s in range(3) if f"random_s{s}_{r}" in eval_res]
        if rand_keys:
            pruning_summary[f"random_{r}"] = summarize_condition(rand_keys)

    for crit in ["agentic_rw", "agentic_freq"]:
        for r in [25, 40]:
            k = f"{crit}_{r}"
            if k in eval_res:
                pruning_summary[k] = summarize_condition([k])

    # Compute key paired hypothesis tests at 40% and 50%
    def paired_comparison(cond_a: str, cond_b: str, indices: np.ndarray) -> Dict:
        c_a = np.array([eval_res[cond_a][i]["correct"] for i in indices])
        c_b = np.array([eval_res[cond_b][i]["correct"] for i in indices])
        m_a = np.array([eval_res[cond_a][i]["log_prob_margin"] for i in indices])
        m_b = np.array([eval_res[cond_b][i]["log_prob_margin"] for i in indices])
        n_a = np.array([eval_res[cond_a][i]["gold_nll"] for i in indices])
        n_b = np.array([eval_res[cond_b][i]["gold_nll"] for i in indices])
        p_mc, n10, n01 = mcnemar_exact(c_a, c_b)
        p_marg = paired_wilcoxon(m_a, m_b)
        p_nll = paired_wilcoxon(n_a, n_b)
        return {
            "acc_a": round(float(c_a.mean()), 4),
            "acc_b": round(float(c_b.mean()), 4),
            "acc_diff_pp": round(float((c_a.mean() - c_b.mean()) * 100.0), 2),
            "mcnemar_p": round(p_mc, 5),
            "discordant_a_only": n10,
            "discordant_b_only": n01,
            "margin_diff": round(float((m_a - m_b).mean()), 4),
            "wilcoxon_margin_p": round(p_marg, 6),
            "nll_diff": round(float((n_a - n_b).mean()), 4),
            "wilcoxon_nll_p": round(p_nll, 6),
        }

    hypothesis_tests = {}
    for r in [25, 40, 50]:
        hypothesis_tests[f"social_aesthetic_domain_balanced_vs_agentic_{r}"] = paired_comparison(
            f"balanced_{r}", f"agentic_{r}", soc_idx
        )
        hypothesis_tests[f"social_aesthetic_domain_socoracle_vs_agentic_{r}"] = paired_comparison(
            f"social_aesthetic_{r}", f"agentic_{r}", soc_idx
        )
        hypothesis_tests[f"social_tom_only_socoracle_vs_agentic_{r}"] = paired_comparison(
            f"social_aesthetic_{r}", f"agentic_{r}", dom_idx["social_tom"]
        )
        hypothesis_tests[f"social_aesthetic_domain_baseline_vs_agentic_{r}"] = paired_comparison(
            "baseline_0", f"agentic_{r}", soc_idx
        )
        hypothesis_tests[f"tool_use_agentic_vs_socoracle_{r}"] = paired_comparison(
            f"agentic_{r}", f"social_aesthetic_{r}", dom_idx["tool_use"]
        )
        hypothesis_tests[f"tool_use_balanced_vs_agentic_{r}"] = paired_comparison(
            f"balanced_{r}", f"agentic_{r}", dom_idx["tool_use"]
        )

    # Sub-skill breakdown at baseline, agentic_40, agentic_50, balanced_50, social_aesthetic_50
    subskill_rows = []
    seen_subs = []
    for it in items:
        pair = (it["domain"], it["subskill"])
        if pair not in seen_subs:
            seen_subs.append(pair)
    for dom, sub in seen_subs:
        sidx = np.where((item_domains == dom) & (item_subskills == sub))[0]
        row = {"domain": dom, "subskill": sub, "n": int(len(sidx))}
        for ck in ["baseline_0", "agentic_25", "agentic_40", "agentic_50", "balanced_50", "social_aesthetic_50"]:
            if ck in eval_res:
                row[f"{ck}_acc"] = round(float(np.mean([eval_res[ck][i]["correct"] for i in sidx])), 4)
                row[f"{ck}_nll"] = round(float(np.mean([eval_res[ck][i]["gold_nll"] for i in sidx])), 4)
        row["agentic_50_drop_pp"] = round((row["agentic_50_acc"] - row["baseline_0_acc"]) * 100.0, 1)
        row["balanced_50_drop_pp"] = round((row["balanced_50_acc"] - row["baseline_0_acc"]) * 100.0, 1)
        subskill_rows.append(row)

    # Top domain-specialized experts (contrastive score: Instrumental - Social/Aesthetic)
    specialist_summary = []
    for l in range(n_layers):
        diff = inst_on[l] - soc_on[l]
        top_inst_e = int(np.argmax(diff))
        top_soc_e = int(np.argmin(diff))
        specialist_summary.append({
            "layer": l,
            "top_instrumental_expert": top_inst_e,
            "inst_share": round(float(inst_on[l, top_inst_e]), 4),
            "soc_share_of_inst_expert": round(float(soc_on[l, top_inst_e]), 4),
            "top_social_expert": top_soc_e,
            "soc_share": round(float(soc_on[l, top_soc_e]), 4),
            "inst_share_of_soc_expert": round(float(inst_on[l, top_soc_e]), 4),
        })

    # Write CSVs
    with open(res_dir / "layer_overlap.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(layer_rows[0].keys()))
        writer.writeheader()
        writer.writerows(layer_rows)

    flat_table = []
    for cond_key, gdict in pruning_summary.items():
        for dom in ["tool_use", "math", "social_tom", "aesthetic_moral", "instrumental", "social_aesthetic", "overall"]:
            flat_table.append({
                "condition": cond_key,
                "domain": dom,
                "acc": gdict[dom]["acc"],
                "acc_ci_lo": gdict[dom]["acc_ci"][0],
                "acc_ci_hi": gdict[dom]["acc_ci"][1],
                "margin": gdict[dom]["margin"],
                "gold_nll": gdict[dom]["gold_nll"],
            })
    with open(res_dir / "pruning_table.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat_table[0].keys()))
        writer.writeheader()
        writer.writerows(flat_table)

    summary = {
        "metadata": exp["metadata"],
        "domains": DOMAINS,
        "domain_labels": DOMAIN_LABELS,
        "token_length_stats": {
            d: {
                "mean": round(float(np.mean(token_lengths[dom_idx[d]])), 1),
                "std": round(float(np.std(token_lengths[dom_idx[d]])), 1),
            }
            for d in DOMAINS
        },
        "pairwise_matrices_mean": {
            "cosine": np.round(cos_4x4_per_layer.mean(axis=0), 4).tolist(),
            "js_divergence": np.round(js_4x4_per_layer.mean(axis=0), 5).tolist(),
            "jaccard_50": np.round(jacc50_4x4_per_layer.mean(axis=0), 4).tolist(),
            "jaccard_75": np.round(jacc75_4x4_per_layer.mean(axis=0), 4).tolist(),
        },
        "layer_overlap": layer_rows,
        "pca_variance_explained": [round(float(x), 4) for x in pca.explained_variance_ratio_],
        "pca_points": pca_points,
        "pruning_summary": pruning_summary,
        "hypothesis_tests": hypothesis_tests,
        "subskill_breakdown": subskill_rows,
        "json_gen_results": exp["json_gen_results"],
        "specialist_summary": specialist_summary,
    }

    with open(res_dir / "analysis_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Print key headline stats
    print("=== ANALYSIS SUMMARY ===")
    print(f"Mean Jaccard@50% (Inst vs Soc): {np.mean([r['jacc_50'] for r in layer_rows]):.4f} "
          f"(null={np.mean([r['jacc_50_null_mean'] for r in layer_rows]):.4f}, "
          f"within-ceiling={np.mean([r['jacc_50_within_ceiling'] for r in layer_rows]):.4f})")
    print(f"Mean Core-Removed Jaccard@80%:  {np.mean([r['core_removed_jacc80'] for r in layer_rows]):.4f} "
          f"(mean shared core={np.mean([r['shared_core_80_size'] for r in layer_rows]):.1f}/64 experts)")
    print(f"Mean JS Divergence (Inst vs Soc): {np.mean([r['js_inst_vs_soc'] for r in layer_rows]):.5f} "
          f"(null={np.mean([r['js_null_mean'] for r in layer_rows]):.5f})")
    print(f"Linear probe 4-way peak acc: {max(r['probe_4way_acc'] for r in layer_rows):.3f}, "
          f"2-way peak acc: {max(r['probe_2way_acc'] for r in layer_rows):.3f}")
    print("\nKey Paired Tests at 50% Pruning:")
    for k in [
        "social_aesthetic_domain_baseline_vs_agentic_50",
        "social_aesthetic_domain_balanced_vs_agentic_50",
        "social_aesthetic_domain_socoracle_vs_agentic_50",
        "social_tom_only_socoracle_vs_agentic_50",
        "tool_use_agentic_vs_socoracle_50",
    ]:
        t = hypothesis_tests[k]
        print(f"  {k}: diff={t['acc_diff_pp']:+.1f}pp (McNemar p={t['mcnemar_p']:.5f}, "
              f"margin_diff={t['margin_diff']:+.3f} p={t['wilcoxon_margin_p']:.5f}, "
              f"nll_diff={t['nll_diff']:+.3f} p={t['wilcoxon_nll_p']:.5f})")


if __name__ == "__main__":
    main()
