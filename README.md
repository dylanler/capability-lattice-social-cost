# Does Capability-Lattice Pruning Lobotomize Social and Aesthetic Cognition?

Empirical investigation of Mixture-of-Experts (MoE) routing overlap between **instrumental** tasks (Tool-Use / JSON Function Calling, Symbolic Math) and **social / aesthetic** tasks (Theory of Mind, Moral & Aesthetic Taste) on [`allenai/OLMoE-1B-7B-0924-Instruct`](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct) (16 layers, 64 experts/layer, top-8 routing, 1,024 total experts).

- **Research Paper:** [`paper/main.pdf`](paper/main.pdf) ([LaTeX source](paper/main.tex))
- **Interactive Research Blog (Vercel-ready):** [`blog/`](blog/) (set Vercel Root Directory to `blog/` or deploy from repo root via [`vercel.json`](vercel.json))
- **Raw Data & Analysis:** [`results/analysis_summary.json`](results/analysis_summary.json), [`results/pruning_table.csv`](results/pruning_table.csv), [`results/layer_overlap.csv`](results/layer_overlap.csv)

---

## Headline Findings

1. **Disjoint routing geometry with 51% capacity asymmetry:** Across all 16 layers (400 prompts, 100/domain), Instrumental and Social/Aesthetic routing lattices share a top-50% Jaccard overlap of **0.631** vs. **0.961** under a 500-trial label-shuffle null (core-removed 80%-coverage Jaccard **0.186**; 5-fold linear probe **100.0%** 2-way / **99.8%** 4-way). Social/Aesthetic prompts require **34.2 experts/layer** to cover 80% of output-norm contribution vs. **22.6 experts/layer** for Instrumental prompts.
2. **A statistically significant "social lobotomy tax":** Under strict 2-fold out-of-sample CV, pruning **50%** of experts using an **Agentic (Tool+Math)** lattice drops Social+Aesthetic accuracy by **−14.0 pp** (75.5% → 61.5%, exact McNemar $p = 0.00018$) and collapses Social/ToM log-probability margin from $+3.87 \to +0.06$ (Wilcoxon $p < 10^{-5}$). Hardest hit: **Pragmatics & Irony (−40 pp)**, **Prose Craft (−24 pp)**, **Design Principles (−20 pp)**, and **Faux Pas & Empathy (−16 pp)**.
3. **Balanced 4-domain pruning Pareto-dominates Agentic pruning:** At 50% compression, **Balanced** pruning recovers **+7.5 pp** on Social+Aesthetic (69.0% vs. 61.5%, McNemar $p = 0.0135$) while **matching or beating** Agentic pruning on both MC Tool-Use (38.0% vs. 35.0%) and free-form JSON validity (80% vs. 76%).
4. **Bidirectional double dissociation:** Reverse **Social/Aesthetic 50%** pruning retains Theory of Mind losslessly (64% → 64%, $+14.0$ pp vs. Agentic 50%, $p = 0.0201$) but catastrophically collapses free-form JSON generation (**84% → 6%** valid JSON, **57% → 0%** tool-name match).

---

## Summary Results Table (2-Fold Out-of-Sample CV, $n=400$)

| Condition | Tool-Use (MC) | Math (MC) | Social/ToM | Aesthetic | Soc+Aes Avg | ToM Margin | Free-Form Valid JSON / Tool Match |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (0%)** | 54.0% | 29.0% | 64.0% | 87.0% | 75.5% | +3.87 | 84% / 57% |
| Agentic 25% (Out-Norm) | 47.0% | 26.0% | 62.0% | 88.0% | 75.0% | +3.12 | 83% / 56% |
| Balanced 25% (All 4) | 46.0% | 27.0% | 65.0% | 87.0% | 76.0% | +3.46 | **88% / 61%** |
| Social/Aes 25% (Reverse) | 42.0% | 28.0% | 67.0% | 86.0% | 76.5% | +3.44 | 60% / 32% |
| Random 25% (3-seed) | 32.0% | 26.7% | 54.3% | 70.3% | 62.3% | +0.37 | 90% / 43% |
| Agentic 40% (Out-Norm) | 39.0% | 32.0% | 55.0% | 83.0% | 69.0% | +1.05 | 84% / **57%** |
| Balanced 40% (All 4) | 41.0% | 27.0% | 62.0% | 86.0% | 74.0% | +1.79 | **85%** / 56% |
| Social/Aes 40% (Reverse) | 37.0% | 33.0% | 62.0% | 86.0% | 74.0% | +2.20 | 27% / 8% |
| Random 40% (3-seed) | 29.0% | 26.3% | 38.0% | 44.7% | 41.3% | −1.03 | 18% / 4% |
| Agentic 50% (Out-Norm) | 35.0% | 32.0% | 50.0% | 73.0% | 61.5% | +0.06 | 76% / 51% |
| **Balanced 50% (All 4)** | **38.0%** | 28.0% | 58.0% | **80.0%** | **69.0%** | +0.86 | **80%** / 50% |
| Social/Aes 50% (Reverse) | 31.0% | 31.0% | **64.0%** | **80.0%** | **72.0%** | +1.21 | 6% / 0% |
| Random 50% (3-seed) | 25.3% | 28.3% | 25.3% | 33.0% | 29.2% | −2.26 | 0% / 0% |

---

## Key Visualizations

![Pairwise domain overlap and layer-wise lattice divergence](figures/fig1_lattice_overlap.png)
![Out-of-sample pruning curves across all 4 domains](figures/fig2_pruning_curves.png)
![Pareto frontier and continuous decision margins](figures/fig3_social_lobotomy_pareto.png)
![16-subskill failure modes and free-form JSON generation](figures/fig4_subskill_breakdown.png)
![2D PCA routing manifold and 80% coverage capacity asymmetry](figures/fig5_routing_manifold_pca.png)

---

## Reproduction

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Verify the 400-prompt benchmark integrity
python src/dataset.py

# 3. Run the full Modal A100-40GB profiling + pruning experiment (~19 min, ephemeral)
modal run modal_run.py

# 4. Compute statistical analysis (permutation nulls, bootstrap CIs, McNemar/Wilcoxon tests)
python src/analysis.py

# 5. Regenerate all 5 publication-grade 300-DPI PNG + SVG figures
python src/make_figures.py

# 6. Build the interactive research blog
cd blog && npm install && npm run build

# 7. Compile the LaTeX paper
cd ../paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
