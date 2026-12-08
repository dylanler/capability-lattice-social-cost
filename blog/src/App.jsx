import React, { useMemo, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts'
import { ArrowRight, Brain, Layers, Scissors, ShieldAlert, Sparkles } from 'lucide-react'
import data from './data/experimentData.json'

const COLORS = {
  agentic: '#D55E00',
  balanced: '#009E73',
  social_aesthetic: '#0072B2',
  tool_only: '#CC79A7',
  random: '#6B7280',
  tool_use: '#D55E00',
  math: '#E69F00',
  social_tom: '#0072B2',
  aesthetic_moral: '#009E73',
}

const DOMAIN_META = [
  { key: 'tool_use', label: 'Tool-Use / JSON', group: 'Instrumental', color: COLORS.tool_use },
  { key: 'math', label: 'Math / Symbolic', group: 'Instrumental', color: COLORS.math },
  { key: 'social_tom', label: 'Social / ToM', group: 'Social & Aesthetic', color: COLORS.social_tom },
  { key: 'aesthetic_moral', label: 'Aesthetic / Moral', group: 'Social & Aesthetic', color: COLORS.aesthetic_moral },
]

const STRATEGY_META = [
  { key: 'agentic', label: 'Agentic (Tool + Math)', color: COLORS.agentic },
  { key: 'balanced', label: 'Balanced (All 4)', color: COLORS.balanced },
  { key: 'social_aesthetic', label: 'Social / Aesthetic', color: COLORS.social_aesthetic },
  { key: 'tool_only', label: 'Tool-Only', color: COLORS.tool_only },
  { key: 'random', label: 'Random (3-Seed)', color: COLORS.random },
]

const SUBSKILL_PRETTY = {
  schema_dispatch: 'Tool: Schema Dispatch',
  param_extraction: 'Tool: Param Extraction',
  error_recovery: 'Tool: Error Recovery',
  chaining_abstention: 'Tool: Chaining & Abstain',
  arithmetic_rates: 'Math: Arithmetic & Rates',
  algebra_systems: 'Math: Algebra & Systems',
  combinatorics_prob: 'Math: Comb. & Prob.',
  formal_logic: 'Math: Formal Logic',
  first_order_fb: 'ToM: 1st-Order False Belief',
  second_order_tom: 'ToM: 2nd-Order Belief',
  pragmatics_irony: 'ToM: Pragmatics & Irony',
  faux_pas_empathy: 'ToM: Faux Pas & Empathy',
  prose_craft: 'Taste: Prose Craft',
  design_principles: 'Taste: Design Principles',
  moral_reasoning: 'Taste: Moral Dilemmas',
  cultural_taste: 'Taste: Cultural Taste',
}

function StatCard({ label, value, sub, accent = '#18181B' }) {
  return (
    <div className="rounded-xl border border-[#E5E0D5] bg-white p-5 shadow-[0_1px_2px_rgba(0,0,0,0.03)]">
      <div className="text-xs font-medium uppercase tracking-wider text-zinc-500">{label}</div>
      <div className="mt-1.5 font-mono text-2xl font-semibold tracking-tight" style={{ color: accent }}>
        {value}
      </div>
      <div className="mt-1 text-xs leading-relaxed text-zinc-600">{sub}</div>
    </div>
  )
}

export default function App() {
  const [selectedRatio, setSelectedRatio] = useState(50)
  const [selectedStrategy, setSelectedStrategy] = useState('agentic')
  const [selectedLayer, setSelectedLayer] = useState(13)
  const [pcaDomainFilter, setPcaDomainFilter] = useState('all')

  const ps = data.pruning_summary
  const ht = data.hypothesis_tests
  const jgen = data.json_gen_results
  const layerRows = data.layer_overlap

  const activeCondKey = selectedRatio === 0 ? 'baseline_0' : `${selectedStrategy}_${selectedRatio}`
  const activeStats = ps[activeCondKey] || ps.baseline_0

  // Data for Interactive Pruning Simulator bar chart (Baseline vs Active Condition vs Balanced)
  const simulatorBarData = useMemo(() => {
    const balKey = selectedRatio === 0 ? 'baseline_0' : `balanced_${selectedRatio}`
    const balStats = ps[balKey] || ps.baseline_0
    return DOMAIN_META.map((d) => ({
      domain: d.label,
      Baseline: Number((ps.baseline_0[d.key].acc * 100).toFixed(1)),
      Selected: Number((activeStats[d.key].acc * 100).toFixed(1)),
      Balanced: Number((balStats[d.key].acc * 100).toFixed(1)),
      delta: Number(((activeStats[d.key].acc - ps.baseline_0[d.key].acc) * 100).toFixed(1)),
      margin: activeStats[d.key].margin,
    }))
  }, [activeStats, ps, selectedRatio])

  // Trajectory line chart for Social + Aesthetic combined accuracy across ratios
  const socialTrajectory = useMemo(() => {
    return [0, 10, 25, 40, 50].map((r) => ({
      ratio: `${r}%`,
      Agentic: Number(((r === 0 ? ps.baseline_0 : ps[`agentic_${r}`]).social_aesthetic.acc * 100).toFixed(1)),
      Balanced: Number(((r === 0 ? ps.baseline_0 : ps[`balanced_${r}`]).social_aesthetic.acc * 100).toFixed(1)),
      SocialOracle: Number(((r === 0 ? ps.baseline_0 : ps[`social_aesthetic_${r}`]).social_aesthetic.acc * 100).toFixed(1)),
      Random: Number(((r === 0 ? ps.baseline_0 : ps[`random_${r}`]).social_aesthetic.acc * 100).toFixed(1)),
    }))
  }, [ps])

  // Layer detail for scrubbed layer
  const layerDetail = layerRows[selectedLayer] || layerRows[0]
  const specialistDetail = data.specialist_summary[selectedLayer]

  // PCA scatter data grouped by domain
  const pcaByDomain = useMemo(() => {
    const groups = { tool_use: [], math: [], social_tom: [], aesthetic_moral: [] }
    for (const pt of data.pca_points) {
      if (groups[pt.domain]) groups[pt.domain].push(pt)
    }
    return groups
  }, [])

  // Subskill sorted breakdown
  const subskillData = useMemo(() => {
    return [...data.subskill_breakdown]
      .sort((a, b) => a.agentic_50_drop_pp - b.agentic_50_drop_pp)
      .map((r) => ({
        name: SUBSKILL_PRETTY[r.subskill] || r.subskill,
        Agentic50: r.agentic_50_drop_pp,
        Balanced50: r.balanced_50_drop_pp,
        domain: r.domain,
      }))
  }, [])

  // Generative JSON comparison
  const jsonGenChartData = useMemo(() => {
    const order = [
      ['baseline_0', 'Baseline (0%)'],
      ['agentic_40', 'Agentic 40%'],
      ['balanced_40', 'Balanced 40%'],
      ['social_aesthetic_40', 'Social/Aes 40%'],
      ['random_s0_40', 'Random 40%'],
      ['agentic_50', 'Agentic 50%'],
      ['balanced_50', 'Balanced 50%'],
      ['social_aesthetic_50', 'Social/Aes 50%'],
    ]
    return order
      .filter(([k]) => jgen[k])
      .map(([k, label]) => ({
        label,
        validJson: Number((jgen[k].valid_json_rate * 100).toFixed(1)),
        toolMatch: Number((jgen[k].tool_match_rate * 100).toFixed(1)),
      }))
  }, [jgen])

  const meanJacc50 = (
    layerRows.reduce((s, r) => s + r.jacc_50, 0) / layerRows.length
  ).toFixed(3)
  const meanNull50 = (
    layerRows.reduce((s, r) => s + r.jacc_50_null_mean, 0) / layerRows.length
  ).toFixed(3)
  const meanCore = (
    layerRows.reduce((s, r) => s + r.shared_core_80_size, 0) / layerRows.length
  ).toFixed(1)

  return (
    <div className="min-h-screen bg-[#FAF9F6] text-[#18181B]">
      {/* Top Navigation */}
      <header className="sticky top-0 z-30 border-b border-[#E5E0D5] bg-[#FAF9F6]/90 backdrop-blur">
        <div className="mx-auto flex max-w-5xl items-center justify-between px-6 py-3.5">
          <div className="flex items-center gap-2 text-sm font-medium text-zinc-700">
            <Brain className="h-4 w-4 text-[#D55E00]" />
            <span>Capability-Lattice Social Cost</span>
          </div>
          <nav className="hidden gap-6 text-xs font-medium text-zinc-600 sm:flex">
            <a href="#findings" className="hover:text-zinc-950">Findings</a>
            <a href="#geometry" className="hover:text-zinc-950">Routing Geometry</a>
            <a href="#simulator" className="hover:text-zinc-950">Pruning Simulator</a>
            <a href="#failure-modes" className="hover:text-zinc-950">Failure Modes</a>
            <a href="#methodology" className="hover:text-zinc-950">Methodology</a>
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-5xl px-6 pb-24 pt-12">
        {/* Hero */}
        <section className="max-w-3xl">
          <div className="inline-flex items-center gap-2 rounded-full border border-[#E5E0D5] bg-white px-3 py-1 text-xs font-medium text-zinc-600">
            <Sparkles className="h-3.5 w-3.5 text-[#D55E00]" />
            Empirical MoE Mechanistic Study · OLMoE-1B-7B-0924-Instruct · 400 Prompts · 2-Fold CV
          </div>
          <h1 className="font-editorial mt-5 text-4xl font-semibold leading-[1.12] tracking-tight text-zinc-950 sm:text-5xl">
            Does Capability-Lattice Pruning Lobotomize Social and Aesthetic Cognition?
          </h1>
          <p className="mt-5 text-lg leading-relaxed text-zinc-600">
            Extracting compact “agentic capability lattices” from Mixture-of-Experts models by pruning
            experts unused in tool-use and math promises leaner coding agents. We map all{' '}
            <span className="font-mono text-zinc-900">1,024</span> routed experts of{' '}
            <span className="font-mono text-zinc-900">OLMoE-1B-7B</span> across instrumental, social,
            and aesthetic domains—and measure the exact <strong className="text-zinc-900">social lobotomy tax</strong>{' '}
            of agentic pruning.
          </p>
        </section>

        {/* Headline KPI Strip */}
        <section id="findings" className="mt-10 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <StatCard
            label="Social + Aesthetic Tax (50%)"
            value="−14.0 pp"
            accent="#D55E00"
            sub={`75.5% → 61.5% under Agentic pruning (McNemar p = ${ht.social_aesthetic_domain_baseline_vs_agentic_50.mcnemar_p})`}
          />
          <StatCard
            label="Balanced Recovery"
            value="+7.5 pp"
            accent="#009E73"
            sub={`Balanced 50% beats Agentic 50% on Social+Aes (p = ${ht.social_aesthetic_domain_balanced_vs_agentic_50.mcnemar_p}) & valid JSON (80% vs 76%)`}
          />
          <StatCard
            label="Top-50% Lattice Overlap"
            value={meanJacc50}
            accent="#0072B2"
            sub={`Instrumental vs Social Jaccard vs ${meanNull50} shuffle null (core = ${meanCore}/64 experts)`}
          />
          <StatCard
            label="Reverse JSON Collapse"
            value="84% → 6%"
            accent="#18181B"
            sub="Social/Aesthetic 50% pruning retains 64% ToM (-0pp) but destroys JSON tool calling (0% tool match)"
          />
        </section>

        {/* Executive Takeaway Callout */}
        <section className="mt-10 rounded-2xl border border-[#E5E0D5] bg-white p-6 sm:p-8">
          <h2 className="font-editorial text-2xl font-semibold text-zinc-950">
            The Core Empirical Story: Bidirectional Double Dissociation, Asymmetric Capacity, and a Near-Free Lunch
          </h2>
          <div className="mt-4 grid gap-6 text-sm leading-relaxed text-zinc-700 md:grid-cols-3">
            <div>
              <div className="font-semibold text-[#D55E00]">1. Disjoint Routing Islands</div>
              <p className="mt-1.5">
                Across all 16 layers, a linear probe on per-prompt expert output norms classifies
                Instrumental vs. Social/Aesthetic prompts with <strong>100.0%</strong> 5-fold CV
                accuracy. Outside a shared core of <strong>15.2 / 64</strong> experts per layer,
                core-removed 80%-coverage Jaccard drops to <strong>0.186</strong>.
              </p>
            </div>
            <div>
              <div className="font-semibold text-[#0072B2]">2. Capacity Asymmetry Explains the Tax</div>
              <p className="mt-1.5">
                Covering 80% of output-norm contribution requires <strong>34.5 experts/layer</strong>{' '}
                for Social/Aesthetic prompts vs. only <strong>22.5 experts/layer</strong> for
                Instrumental prompts. Compact agentic lattices systematically amputate the broad
                distributed tail needed for pragmatics, empathy, and prose craft.
              </p>
            </div>
            <div>
              <div className="font-semibold text-[#009E73]">3. Balanced Calibration Pareto-Dominates</div>
              <p className="mt-1.5">
                At 50% pruning, calibrating across all 4 domains recovers <strong>+7.5 pp</strong> on
                Social+Aesthetic (p = 0.0135) while matching or beating Agentic pruning on both MC
                Tool-Use (<strong>38% vs. 35%</strong>) and free-form JSON validity (<strong>80% vs. 76%</strong>).
              </p>
            </div>
          </div>
        </section>

        {/* SECTION 1: Interactive Layer-by-Layer Lattice & PCA Explorer */}
        <section id="geometry" className="mt-16">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#0072B2]">
            <Layers className="h-4 w-4" />
            Part I · Routing Lattice Geometry
          </div>
          <h2 className="font-editorial mt-2 text-3xl font-semibold text-zinc-950">
            Interactive Layer-by-Layer Lattice Divergence
          </h2>
          <p className="mt-2 max-w-3xl text-sm leading-relaxed text-zinc-600">
            Scrub across OLMoE’s 16 transformer layers to inspect how Instrumental (Tool-Use + Math)
            and Social/Aesthetic (Theory of Mind + Aesthetic/Moral) expert sets diverge relative to a
            500-trial label-shuffle permutation null and a within-supergroup split-half ceiling.
          </p>

          <div className="mt-6 rounded-2xl border border-[#E5E0D5] bg-white p-6">
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-zinc-100 pb-4">
              <div>
                <label className="text-xs font-semibold uppercase tracking-wider text-zinc-500">
                  Inspect Layer: <span className="font-mono text-base text-zinc-950">Layer {selectedLayer}</span>
                </label>
                <input
                  type="range"
                  min={0}
                  max={15}
                  value={selectedLayer}
                  onChange={(e) => setSelectedLayer(Number(e.target.value))}
                  className="mt-2 block w-64 accent-[#0072B2]"
                />
              </div>
              <div className="grid grid-cols-2 gap-4 text-xs sm:grid-cols-4">
                <div>
                  <div className="text-zinc-500">Top-50% Jaccard</div>
                  <div className="font-mono text-base font-semibold text-[#0072B2]">
                    {layerDetail.jacc_50.toFixed(3)}
                  </div>
                  <div className="text-[11px] text-zinc-400">null {layerDetail.jacc_50_null_mean.toFixed(3)}</div>
                </div>
                <div>
                  <div className="text-zinc-500">80% Cov (Inst / Soc)</div>
                  <div className="font-mono text-base font-semibold text-zinc-900">
                    {layerDetail.cov80_inst_size} / {layerDetail.cov80_soc_size}
                  </div>
                  <div className="text-[11px] text-zinc-400">core {layerDetail.shared_core_80_size}/64</div>
                </div>
                <div>
                  <div className="text-zinc-500">JS Divergence</div>
                  <div className="font-mono text-base font-semibold text-[#D55E00]">
                    {layerDetail.js_inst_vs_soc.toFixed(4)}
                  </div>
                  <div className="text-[11px] text-zinc-400">p = {layerDetail.js_p_val}</div>
                </div>
                <div>
                  <div className="text-zinc-500">Top Specialists</div>
                  <div className="font-mono text-xs font-semibold text-zinc-900">
                    Inst E{specialistDetail.top_instrumental_expert} · Soc E{specialistDetail.top_social_expert}
                  </div>
                  <div className="text-[11px] text-zinc-400">probe {(layerDetail.probe_2way_acc * 100).toFixed(1)}%</div>
                </div>
              </div>
            </div>

            <div className="mt-6 h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={layerRows} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E5E7EB" />
                  <XAxis dataKey="layer" tick={{ fontSize: 11 }} label={{ value: 'OLMoE Layer', position: 'insideBottom', offset: -2, fontSize: 11 }} />
                  <YAxis domain={[0.35, 1.02]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <ReferenceLine x={selectedLayer} stroke="#18181B" strokeDasharray="3 3" />
                  <Line type="monotone" dataKey="jacc_50_null_mean" name="Shuffle Null" stroke="#9CA3AF" strokeDasharray="5 5" dot={false} strokeWidth={2} />
                  <Line type="monotone" dataKey="jacc_50" name="Inst vs Social/Aes" stroke="#0072B2" strokeWidth={2.5} dot={{ r: 3.5 }} />
                  <Line type="monotone" dataKey="jacc50_tool_vs_tom" name="Tool vs ToM (Length-Matched)" stroke="#D55E00" strokeWidth={2} dot={{ r: 3 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* 400-Prompt 2D PCA Routing Manifold */}
          <div className="mt-6 rounded-2xl border border-[#E5E0D5] bg-white p-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="font-editorial text-xl font-semibold text-zinc-950">
                  Three Disjoint Islands in 1,024-Expert Routing Space (2D PCA)
                </h3>
                <p className="mt-1 text-xs text-zinc-600">
                  PC1 ({(data.pca_variance_explained[0] * 100).toFixed(1)}%) + PC2 ({(data.pca_variance_explained[1] * 100).toFixed(1)}%)
                  separate Tool-Use, Math, and a unified Social/ToM + Aesthetic/Moral manifold (cosine 0.97).
                </p>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {['all', ...DOMAIN_META.map((d) => d.key)].map((k) => (
                  <button
                    key={k}
                    onClick={() => setPcaDomainFilter(k)}
                    className={`rounded-full px-3 py-1 text-xs font-medium transition ${
                      pcaDomainFilter === k
                        ? 'bg-zinc-900 text-white'
                        : 'border border-zinc-200 bg-zinc-50 text-zinc-700 hover:bg-zinc-100'
                    }`}
                  >
                    {k === 'all' ? 'All 400' : DOMAIN_META.find((d) => d.key === k)?.label}
                  </button>
                ))}
              </div>
            </div>
            <div className="mt-4 h-80 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 10, right: 20, bottom: 15, left: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E5E7EB" />
                  <XAxis type="number" dataKey="pc1" name="PC1" tick={{ fontSize: 11 }} />
                  <YAxis type="number" dataKey="pc2" name="PC2" tick={{ fontSize: 11 }} />
                  <ZAxis range={[36, 36]} />
                  <Tooltip
                    cursor={{ strokeDasharray: '3 3' }}
                    content={({ active, payload }) => {
                      if (!active || !payload?.length) return null
                      const p = payload[0].payload
                      return (
                        <div className="rounded-lg border border-zinc-200 bg-white px-3 py-2 text-xs shadow-sm">
                          <div className="font-mono font-semibold">{p.id}</div>
                          <div className="text-zinc-600">{p.domain} · {p.subskill}</div>
                          <div className="text-zinc-500">tokens: {p.tok_len} · ({p.pc1}, {p.pc2})</div>
                        </div>
                      )
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  {DOMAIN_META.filter((d) => pcaDomainFilter === 'all' || pcaDomainFilter === d.key).map((d) => (
                    <Scatter key={d.key} name={d.label} data={pcaByDomain[d.key]} fill={d.color} fillOpacity={0.78} />
                  ))}
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>
        </section>

        {/* SECTION 2: Interactive Pruning Simulator */}
        <section id="simulator" className="mt-16">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#D55E00]">
            <Scissors className="h-4 w-4" />
            Part II · Structured Pruning Sweep (Strict 2-Fold Out-of-Sample CV)
          </div>
          <h2 className="font-editorial mt-2 text-3xl font-semibold text-zinc-950">
            Interactive Capability-Lattice Pruning Explorer
          </h2>
          <p className="mt-2 max-w-3xl text-sm leading-relaxed text-zinc-600">
            Choose any pruning ratio and calibration strategy to compare out-of-sample accuracy
            against both the unpruned baseline and Balanced 4-domain pruning.
          </p>

          <div className="mt-6 rounded-2xl border border-[#E5E0D5] bg-white p-6">
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-zinc-100 pb-5">
              <div>
                <div className="text-xs font-semibold uppercase tracking-wider text-zinc-500">
                  Pruning Strategy
                </div>
                <div className="mt-2 flex flex-wrap gap-2">
                  {STRATEGY_META.map((s) => (
                    <button
                      key={s.key}
                      onClick={() => setSelectedStrategy(s.key)}
                      className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                        selectedStrategy === s.key
                          ? 'text-white shadow-sm'
                          : 'border border-zinc-200 bg-zinc-50 text-zinc-700 hover:bg-zinc-100'
                      }`}
                      style={selectedStrategy === s.key ? { backgroundColor: s.color } : undefined}
                    >
                      {s.label}
                    </button>
                  ))}
                </div>
              </div>
              <div>
                <div className="text-xs font-semibold uppercase tracking-wider text-zinc-500">
                  Experts Pruned per Layer
                </div>
                <div className="mt-2 flex gap-1.5">
                  {[0, 10, 25, 40, 50].map((r) => (
                    <button
                      key={r}
                      onClick={() => setSelectedRatio(r)}
                      className={`rounded-lg px-3 py-1.5 font-mono text-xs font-medium transition ${
                        selectedRatio === r
                          ? 'bg-zinc-900 text-white'
                          : 'border border-zinc-200 bg-zinc-50 text-zinc-700 hover:bg-zinc-100'
                      }`}
                    >
                      {r}%
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="mt-6 grid gap-6 lg:grid-cols-2">
              <div>
                <h3 className="text-sm font-semibold text-zinc-900">
                  Domain Accuracy: {STRATEGY_META.find((s) => s.key === selectedStrategy)?.label} @ {selectedRatio}%
                </h3>
                <div className="mt-3 h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={simulatorBarData} margin={{ top: 10, right: 15, left: 0, bottom: 5 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E5E7EB" />
                      <XAxis dataKey="domain" tick={{ fontSize: 10.5 }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 11.5 }} />
                      <ReferenceLine y={25} stroke="#9CA3AF" strokeDasharray="4 4" />
                      <Bar dataKey="Baseline" fill="#D4D4D8" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Selected" name={`Selected (${selectedRatio}%)`} fill={COLORS[selectedStrategy]} radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Balanced" name={`Balanced (${selectedRatio}%)`} fill={COLORS.balanced} radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div>
                <h3 className="text-sm font-semibold text-zinc-900">
                  Social + Aesthetic Combined Trajectory (0% → 50% Pruned)
                </h3>
                <div className="mt-3 h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={socialTrajectory} margin={{ top: 10, right: 15, left: 0, bottom: 5 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E5E7EB" />
                      <XAxis dataKey="ratio" tick={{ fontSize: 11 }} />
                      <YAxis domain={[20, 85]} tick={{ fontSize: 11 }} unit="%" />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 11.5 }} />
                      <Line type="monotone" dataKey="SocialOracle" name="Social/Aes Oracle" stroke={COLORS.social_aesthetic} strokeDasharray="5 5" strokeWidth={2.2} />
                      <Line type="monotone" dataKey="Balanced" name="Balanced (All 4)" stroke={COLORS.balanced} strokeWidth={2.5} />
                      <Line type="monotone" dataKey="Agentic" name="Agentic (Tool+Math)" stroke={COLORS.agentic} strokeWidth={2.5} />
                      <Line type="monotone" dataKey="Random" name="Random (3-seed)" stroke={COLORS.random} strokeDasharray="3 3" strokeWidth={2} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* SECTION 3: Failure Modes & Generative JSON Ecological Validity */}
        <section id="failure-modes" className="mt-16">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#009E73]">
            <ShieldAlert className="h-4 w-4" />
            Part III · Failure-Mode Breakdown & Ecological Validity
          </div>
          <h2 className="font-editorial mt-2 text-3xl font-semibold text-zinc-950">
            Which Social Faculties Break First—and What Happens to Real JSON Generation?
          </h2>

          <div className="mt-6 grid gap-6 lg:grid-cols-2">
            {/* Subskills */}
            <div className="rounded-2xl border border-[#E5E0D5] bg-white p-6">
              <h3 className="font-editorial text-xl font-semibold text-zinc-950">
                16-Subskill Accuracy Drop at 50% Pruning (pp vs Baseline)
              </h3>
              <p className="mt-1 text-xs text-zinc-600">
                Pragmatics & Irony (−40 pp), Prose Craft (−24 pp), Design Principles (−20 pp), and
                Faux Pas & Empathy (−16 pp) suffer steepest collateral damage under Agentic pruning;
                Balanced pruning slashes each drop dramatically.
              </p>
              <div className="mt-4 h-[430px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={subskillData} layout="vertical" margin={{ top: 5, right: 20, left: 10, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E5E7EB" />
                    <XAxis type="number" domain={[-45, 30]} tick={{ fontSize: 10.5 }} unit="pp" />
                    <YAxis type="category" dataKey="name" width={155} tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11.5 }} />
                    <ReferenceLine x={0} stroke="#18181B" />
                    <Bar dataKey="Agentic50" name="Agentic 50%" fill={COLORS.agentic} barSize={7} />
                    <Bar dataKey="Balanced50" name="Balanced 50%" fill={COLORS.balanced} barSize={7} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Generative JSON */}
            <div className="rounded-2xl border border-[#E5E0D5] bg-white p-6">
              <h3 className="font-editorial text-xl font-semibold text-zinc-950">
                Free-Form JSON Tool Calling (n = 100, Greedy Decoding)
              </h3>
              <p className="mt-1 text-xs text-zinc-600">
                Ecological validity test: Social/Aesthetic pruning completely destroys free-form JSON
                generation (84% → 6% valid JSON, 57% → 0% tool match at 50%), while Balanced 50%
                preserves 80% valid JSON (beating Agentic 50%’s 76%).
              </p>
              <div className="mt-4 h-[430px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={jsonGenChartData} margin={{ top: 10, right: 15, left: 0, bottom: 45 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E5E7EB" />
                    <XAxis dataKey="label" angle={-28} textAnchor="end" interval={0} tick={{ fontSize: 10 }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11.5 }} />
                    <Bar dataKey="validJson" name="Valid JSON Syntax (%)" fill="#0072B2" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="toolMatch" name="Exact Tool Name (%)" fill="#D55E00" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </section>

        {/* SECTION 4: Summary Results Table */}
        <section className="mt-16">
          <h2 className="font-editorial text-3xl font-semibold text-zinc-950">
            Complete Out-of-Sample Results Table (50% & 40% Pruning + Criteria Ablations)
          </h2>
          <div className="mt-5 overflow-x-auto rounded-2xl border border-[#E5E0D5] bg-white">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#E5E0D5] bg-[#F4F1EA] text-zinc-700">
                <tr>
                  <th className="px-4 py-3 font-semibold">Condition</th>
                  <th className="px-3 py-3 font-semibold">Tool-Use</th>
                  <th className="px-3 py-3 font-semibold">Math</th>
                  <th className="px-3 py-3 font-semibold">Social / ToM</th>
                  <th className="px-3 py-3 font-semibold">Aesthetic / Moral</th>
                  <th className="px-3 py-3 font-semibold">Social + Aes</th>
                  <th className="px-3 py-3 font-semibold">ToM Margin</th>
                  <th className="px-3 py-3 font-semibold">Valid JSON</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100 font-mono">
                {[
                  ['baseline_0', 'Baseline (0%)'],
                  ['agentic_40', 'Agentic 40% (Output-Norm)'],
                  ['agentic_rw_40', 'Agentic 40% (Router-Weight)'],
                  ['agentic_freq_40', 'Agentic 40% (Frequency)'],
                  ['balanced_40', 'Balanced 40% (All 4)'],
                  ['social_aesthetic_40', 'Social/Aes 40% (Reverse)'],
                  ['random_40', 'Random 40% (3-seed)'],
                  ['agentic_50', 'Agentic 50% (Output-Norm)'],
                  ['tool_only_50', 'Tool-Only 50%'],
                  ['balanced_50', 'Balanced 50% (All 4)'],
                  ['social_aesthetic_50', 'Social/Aes 50% (Reverse)'],
                  ['random_50', 'Random 50% (3-seed)'],
                ]
                  .filter(([k]) => ps[k])
                  .map(([k, lbl]) => {
                    const row = ps[k]
                    const jKey = k.startsWith('random_') ? `random_s0_${k.split('_')[1]}` : k
                    const validJ = jgen[jKey] ? `${(jgen[jKey].valid_json_rate * 100).toFixed(0)}%` : '—'
                    const highlight = k === 'balanced_50' ? 'bg-emerald-50/60' : k === 'agentic_50' ? 'bg-orange-50/50' : ''
                    return (
                      <tr key={k} className={highlight}>
                        <td className="px-4 py-2.5 font-sans font-medium text-zinc-900">{lbl}</td>
                        <td className="px-3 py-2.5">{(row.tool_use.acc * 100).toFixed(1)}%</td>
                        <td className="px-3 py-2.5">{(row.math.acc * 100).toFixed(1)}%</td>
                        <td className="px-3 py-2.5">{(row.social_tom.acc * 100).toFixed(1)}%</td>
                        <td className="px-3 py-2.5">{(row.aesthetic_moral.acc * 100).toFixed(1)}%</td>
                        <td className="px-3 py-2.5 font-semibold">{(row.social_aesthetic.acc * 100).toFixed(1)}%</td>
                        <td className="px-3 py-2.5">{row.social_tom.margin >= 0 ? '+' : ''}{row.social_tom.margin.toFixed(2)}</td>
                        <td className="px-3 py-2.5">{validJ}</td>
                      </tr>
                    )
                  })}
              </tbody>
            </table>
          </div>
        </section>

        {/* SECTION 5: Publication Figures Gallery */}
        <section className="mt-16">
          <h2 className="font-editorial text-3xl font-semibold text-zinc-950">
            Publication-Grade Figures (300 DPI)
          </h2>
          <div className="mt-6 space-y-6">
            {[
              ['fig1_lattice_overlap.png', 'Figure 1 — Pairwise Domain Lattice Overlap & Layer-Wise Divergence vs. 500-Trial Permutation Null'],
              ['fig2_pruning_curves.png', 'Figure 2 — Out-of-Sample Capability Retention Curves (0% → 50%) Across All 4 Domains with 95% Bootstrap CIs'],
              ['fig3_social_lobotomy_pareto.png', 'Figure 3 — Instrumental vs. Social/Aesthetic Pareto Trajectories & Continuous Log-Prob Decision Margins'],
              ['fig5_routing_manifold_pca.png', 'Figure 5 — 2D PCA Routing Geometry & 80%-Contribution Capacity Asymmetry Across Layers'],
            ].map(([file, caption]) => (
              <figure key={file} className="rounded-2xl border border-[#E5E0D5] bg-white p-4">
                <img src={`/figures/${file}`} alt={caption} className="w-full rounded-lg" />
                <figcaption className="mt-3 text-xs text-zinc-600">{caption}</figcaption>
              </figure>
            ))}
          </div>
        </section>

        {/* SECTION 6: Methodology & Mathematical Formulation */}
        <section id="methodology" className="mt-16 max-w-3xl">
          <h2 className="font-editorial text-3xl font-semibold text-zinc-950">
            Methodology & Statistical Controls
          </h2>
          <p className="mt-3 text-sm leading-relaxed text-zinc-700">
            We evaluate <span className="font-mono">allenai/OLMoE-1B-7B-0924-Instruct</span> (16
            layers, 64 routed experts/layer, top-8 routing, 1,024 total experts) on a 400-prompt
            4-domain benchmark (100 prompts/domain, 4 fine-grained subskills each). Following REAP
            (ICLR 2026) and Cognitive Chunking in Digital Brains (arXiv:2612.00738), we score each
            expert by its mean router-weighted output-norm contribution:
          </p>
          <div className="math-block mt-4">
            I_d(l, e) = (1 / |D_d|) Σ_{'{x ∈ D_d}'} (1 / T_x) Σ_{'{t=1..T_x}'} 𝟙[e ∈ TopK(x_t)] · g_{'{l,e}'}(x_t) · ‖E_{'{l,e}'}(h_t)‖₂
          </div>
          <p className="mt-4 text-sm leading-relaxed text-zinc-700">
            To eliminate calibration-evaluation leakage, all pruning evaluations use strict{' '}
            <strong>stratified 2-fold out-of-sample cross-validation</strong>: expert rankings are
            computed on 50% of prompts per domain and evaluated on the held-out 50%, then swapped to
            score all 400 prompts out-of-sample. Structured pruning masks router logits of pruned
            experts to <span className="font-mono">−10⁹</span> prior to softmax/top-8 selection
            (verified 0% leakage). Statistical significance is assessed via exact two-sided McNemar
            tests on binary correctness, paired Wilcoxon signed-rank tests on continuous log-prob
            margins, and 5,000-resample bootstrap 95% CIs.
          </p>

          <div className="mt-8 border-t border-[#E5E0D5] pt-6 text-xs text-zinc-500">
            <div className="font-semibold text-zinc-700">References</div>
            <ul className="mt-2 space-y-1.5 leading-relaxed">
              <li>• Apprentice Capability Lattice Extract (2026). Compact agentic subnetwork extraction from MoE models.</li>
              <li>• Cognitive Chunking in Digital Brains? Function-Specific Expert Sets in MoE LMs (arXiv:2612.00738, 2026).</li>
              <li>• Geometric Asymmetry in MoE Specialization: Functional Decorrelation and Representational Overlap (arXiv:2605.16349, 2026).</li>
              <li>• REAP: Router-weighted Expert Activation Pruning for SMoE Models (ICLR 2026).</li>
              <li>• Expert Calibration Lens for Pruning Mixture of Experts (ACL 2026).</li>
              <li>• Dylan Ler (2026). “Does the harness evolve first, or the model?” & “Taste Is a Navigation System.”</li>
            </ul>
          </div>
        </section>
      </main>
    </div>
  )
}
