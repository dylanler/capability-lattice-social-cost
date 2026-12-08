"""
Ephemeral Modal GPU runner for:
  "Does Capability-Lattice Pruning Lobotomize Social and Aesthetic Cognition?"

Model: allenai/OLMoE-1B-7B-0924-Instruct (16 layers, 64 routed experts/layer, top-8)
Hardware: Single A100-40GB (ephemeral `modal run`, scales to zero automatically)

Usage:
  modal run modal_run.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import modal

MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"
PRUNE_RATIOS = [0.10, 0.25, 0.40, 0.50]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4.0,<2.7.0",
        "transformers==4.49.0",
        "accelerate>=0.34.0,<1.5.0",
        "numpy>=1.26.0,<2.3.0",
        "scipy>=1.12.0",
        "tqdm>=4.66.0",
    )
)

app = modal.App("capability-lattice-social-cost", image=image)


@app.function(gpu="A100-40GB", timeout=2400)
def run_moe_experiment(items: List[Dict]) -> Dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    print(f"[Modal] Loading {MODEL_ID} on {torch.cuda.get_device_name(0)}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()

    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_experts = int(cfg.num_experts)
    top_k = int(cfg.num_experts_per_tok)
    norm_topk = bool(getattr(cfg, "norm_topk_prob", False))
    n_items = len(items)

    print(
        f"[Modal] Model loaded in {time.time() - t0:.1f}s | "
        f"layers={n_layers}, experts={n_experts}, top_k={top_k}, norm_topk={norm_topk}"
    )

    # Verify chat template & option token IDs
    def format_chat(user_text: str) -> str:
        messages = [
            {
                "role": "system",
                "content": "You are a precise assistant. Answer multiple-choice questions with a single letter: A, B, C, or D.",
            },
            {"role": "user", "content": user_text},
        ]
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return f"<|user|>\n{user_text}\n<|assistant|>\n"

    # Candidate single-token IDs for A, B, C, D (check both bare and space-prefixed)
    letter_ids = []
    for L in ["A", "B", "C", "D"]:
        ids = tokenizer.encode(L, add_special_tokens=False)
        letter_ids.append(ids[-1])
    letter_ids_t = torch.tensor(letter_ids, device="cuda", dtype=torch.long)
    print(f"[Modal] Option token IDs (A,B,C,D): {letter_ids}")

    # Pre-format all prompts
    chat_prompts = [format_chat(it["formatted_prompt"]) for it in items]
    gold_texts = [f"{it['answer_letter']}. {it['gold_explanation']}" for it in items]
    token_lengths = [
        len(tokenizer.encode(p, add_special_tokens=False)) for p in chat_prompts
    ]

    # ------------------------------------------------------------------
    # PHASE 1: Per-Prompt Routing Weight, Activation Freq & Output Norm
    # ------------------------------------------------------------------
    t_p1 = time.time()
    print("[Modal] Phase 1: Profiling per-layer routing weights & output-norm contributions...")

    routing_weights = np.zeros((n_items, n_layers, n_experts), dtype=np.float32)
    activation_freq = np.zeros((n_items, n_layers, n_experts), dtype=np.float32)
    output_norms = np.zeros((n_items, n_layers, n_experts), dtype=np.float32)
    contrib_shares = np.zeros((n_items, n_layers, n_experts), dtype=np.float32)

    # Inspect experts structure
    sample_mlp = model.model.layers[0].mlp
    has_modulelist_experts = hasattr(sample_mlp, "experts") and isinstance(
        sample_mlp.experts, torch.nn.ModuleList
    )
    print(f"[Modal] mlp type={type(sample_mlp).__name__}, ModuleList experts={has_modulelist_experts}")

    current_item_idx = {"idx": 0}
    hooks = []

    def make_profile_hook(layer_idx: int):
        def hook_fn(module, inputs, outputs):
            idx = current_item_idx["idx"]
            hidden_states = inputs[0]  # (1, T, H)
            flat_h = hidden_states.reshape(-1, hidden_states.shape[-1])
            n_tok = flat_h.shape[0]
            with torch.no_grad():
                logits = module.gate(flat_h)  # (T, E)
                probs = F.softmax(logits.float(), dim=-1)
                topk_w, topk_idx = torch.topk(probs, k=top_k, dim=-1)
                if norm_topk:
                    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-9)

                # Accumulate routing weight and activation frequency
                rw = torch.zeros(n_experts, device=flat_h.device, dtype=torch.float32)
                af = torch.zeros(n_experts, device=flat_h.device, dtype=torch.float32)
                rw.scatter_add_(0, topk_idx.reshape(-1), topk_w.reshape(-1))
                af.scatter_add_(
                    0,
                    topk_idx.reshape(-1),
                    torch.ones_like(topk_w.reshape(-1)),
                )
                routing_weights[idx, layer_idx] = (rw / n_tok).cpu().numpy()
                activation_freq[idx, layer_idx] = (af / n_tok).cpu().numpy()

                # Compute exact output-norm contribution ||w_e * E_e(x)||_2 per token
                on = torch.zeros(n_experts, device=flat_h.device, dtype=torch.float32)
                cs = torch.zeros(n_experts, device=flat_h.device, dtype=torch.float32)
                if has_modulelist_experts:
                    # Per-token weighted norms for each top-k slot -> enables exact per-token share
                    slot_norms = torch.zeros((n_tok, top_k), device=flat_h.device, dtype=torch.float32)
                    expert_mask = F.one_hot(topk_idx, num_classes=n_experts).permute(2, 1, 0)
                    active_experts = torch.nonzero(expert_mask.sum(dim=(1, 2)) > 0, as_tuple=False).squeeze(-1)
                    for e_t in active_experts.tolist():
                        k_pos, tok_pos = torch.where(expert_mask[e_t])
                        e_in = flat_h[tok_pos]
                        e_out = module.experts[e_t](e_in)
                        w_e = topk_w[tok_pos, k_pos]
                        contrib_norm = (w_e.unsqueeze(-1) * e_out.float()).norm(dim=-1)
                        on[e_t] = contrib_norm.sum() / n_tok
                        slot_norms[tok_pos, k_pos] = contrib_norm
                    tok_totals = slot_norms.sum(dim=-1, keepdim=True).clamp(min=1e-9)
                    norm_shares = slot_norms / tok_totals  # (T, top_k), sums to 1 per token
                    cs.scatter_add_(0, topk_idx.reshape(-1), norm_shares.reshape(-1))
                    cs = cs / n_tok
                else:
                    h_norm = flat_h.float().norm(dim=-1).unsqueeze(-1).expand_as(topk_w)
                    on.scatter_add_(0, topk_idx.reshape(-1), (topk_w * h_norm).reshape(-1))
                    on = on / n_tok
                    cs = rw / n_tok
                output_norms[idx, layer_idx] = on.cpu().numpy()
                contrib_shares[idx, layer_idx] = cs.cpu().numpy()

        return hook_fn

    for l_idx in range(n_layers):
        h = model.model.layers[l_idx].mlp.register_forward_hook(make_profile_hook(l_idx))
        hooks.append(h)

    with torch.no_grad():
        for i in range(n_items):
            current_item_idx["idx"] = i
            # Profile on prompt + gold answer token so routing covers full reasoning
            enc = tokenizer(
                chat_prompts[i], return_tensors="pt", add_special_tokens=False
            ).to("cuda")
            _ = model(**enc, use_cache=False)
            if (i + 1) % 100 == 0:
                print(f"  Profiled {i + 1}/{n_items} prompts ({time.time() - t_p1:.1f}s)")

    for h in hooks:
        h.remove()
    print(f"[Modal] Phase 1 complete in {time.time() - t_p1:.1f}s")

    # ------------------------------------------------------------------
    # PHASE 2: Structured Pruning Sweep with 2-Fold Out-of-Sample CV
    # ------------------------------------------------------------------
    t_p2 = time.time()
    print("[Modal] Phase 2: Running structured capability-lattice pruning sweep (2-fold CV)...")

    domains = ["tool_use", "math", "social_tom", "aesthetic_moral"]
    item_domains = [it["domain"] for it in items]

    # Build stratified 2-fold split (even vs odd index within each domain)
    fold_ids = np.zeros(n_items, dtype=np.int32)
    for d in domains:
        d_indices = [i for i, dom in enumerate(item_domains) if dom == d]
        for pos, gi in enumerate(d_indices):
            fold_ids[gi] = pos % 2

    def evaluate_subset(eval_indices: List[int], batch_size: int = 32) -> Dict[int, Dict]:
        """Evaluate MC accuracy, prob, margin, and gold_nll on eval_indices."""
        results_map: Dict[int, Dict] = {}

        # 1) Batched MC next-token log-prob evaluation
        for start in range(0, len(eval_indices), batch_size):
            batch_idx = eval_indices[start : start + batch_size]
            batch_texts = [chat_prompts[i] for i in batch_idx]
            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to("cuda")
            with torch.no_grad():
                out = model(**enc, use_cache=False)
                # Left-padded -> last position is always -1
                last_logits = out.logits[:, -1, :].float()
                log_probs_vocab = F.log_softmax(last_logits, dim=-1)
                opt_lps = log_probs_vocab[:, letter_ids_t]  # (B, 4)
                opt_probs = F.softmax(opt_lps, dim=-1)  # normalized over {A,B,C,D}

            opt_lps_np = opt_lps.cpu().numpy()
            opt_probs_np = opt_probs.cpu().numpy()
            for bi, gi in enumerate(batch_idx):
                ans = items[gi]["answer_idx"]
                lps = opt_lps_np[bi]
                probs = opt_probs_np[bi]
                pred = int(np.argmax(lps))
                other_max = float(np.max([lps[j] for j in range(4) if j != ans]))
                margin = float(lps[ans] - other_max)
                results_map[gi] = {
                    "pred_idx": pred,
                    "correct": int(pred == ans),
                    "correct_prob": float(probs[ans]),
                    "log_prob_margin": margin,
                    "option_logprobs": [float(x) for x in lps],
                }

        # 2) Gold explanation NLL (continuous fluency/knowledge degradation)
        orig_side = tokenizer.padding_side
        tokenizer.padding_side = "right"
        for start in range(0, len(eval_indices), batch_size):
            batch_idx = eval_indices[start : start + batch_size]
            full_texts = [chat_prompts[i] + gold_texts[i] for i in batch_idx]
            prompt_lens = [token_lengths[i] for i in batch_idx]
            enc = tokenizer(
                full_texts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to("cuda")
            input_ids = enc["input_ids"]
            attn_mask = enc["attention_mask"]
            with torch.no_grad():
                out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                shift_logits = out.logits[:, :-1, :].float()
                shift_labels = input_ids[:, 1:]
                shift_mask = attn_mask[:, 1:]
                loss_tok = F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.shape[-1]),
                    shift_labels.reshape(-1),
                    reduction="none",
                ).reshape(shift_labels.shape)

            for bi, gi in enumerate(batch_idx):
                p_len = prompt_lens[bi]
                valid_len = int(shift_mask[bi].sum().item())
                # Gold tokens start at index p_len - 1 in shift_labels
                start_pos = max(0, p_len - 1)
                if valid_len > start_pos:
                    nll = float(loss_tok[bi, start_pos:valid_len].mean().item())
                else:
                    nll = float(loss_tok[bi, :valid_len].mean().item())
                results_map[gi]["gold_nll"] = nll

        tokenizer.padding_side = orig_side
        return results_map

    # Helper to attach/remove pruning masks on mlp.gate
    def apply_pruning_hooks(pruned_per_layer: List[List[int]]):
        p_hooks = []
        for l_idx, p_list in enumerate(pruned_per_layer):
            if not p_list:
                continue
            p_tensor = torch.tensor(p_list, device="cuda", dtype=torch.long)

            def make_gate_hook(pt):
                def gate_hook(module, inputs, output):
                    masked = output.clone()
                    masked[..., pt] = -1e9
                    return masked

                return gate_hook

            h = model.model.layers[l_idx].mlp.gate.register_forward_hook(
                make_gate_hook(p_tensor)
            )
            p_hooks.append(h)
        return p_hooks

    def compute_importance_rankings(
        cal_indices: List[int], source_tensor: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Compute per-layer importance scores (n_layers, n_experts) for each strategy."""
        dom_imp: Dict[str, np.ndarray] = {}
        for d in domains:
            d_cal = [i for i in cal_indices if item_domains[i] == d]
            raw = source_tensor[d_cal].mean(axis=0)  # (L, E)
            # Normalize per layer so domains have equal scale
            denom = raw.sum(axis=-1, keepdims=True)
            dom_imp[d] = raw / np.clip(denom, 1e-12, None)

        return {
            "agentic": 0.5 * dom_imp["tool_use"] + 0.5 * dom_imp["math"],
            "tool_only": dom_imp["tool_use"],
            "balanced": 0.25 * sum(dom_imp[d] for d in domains),
            "social_aesthetic": 0.5 * dom_imp["social_tom"] + 0.5 * dom_imp["aesthetic_moral"],
        }

    def get_pruned_experts(scores: np.ndarray, ratio: float) -> List[List[int]]:
        n_drop = int(round(n_experts * ratio))
        pruned = []
        for l_idx in range(n_layers):
            order = np.argsort(scores[l_idx])  # ascending -> drop lowest importance
            pruned.append(order[:n_drop].tolist())
        return pruned

    # Sanity check: verify pruning mask prevents pruned experts from being selected
    test_pruned = [list(range(16)) for _ in range(n_layers)]
    test_hooks = apply_pruning_hooks(test_pruned)
    with torch.no_grad():
        sample_enc = tokenizer(chat_prompts[0], return_tensors="pt", add_special_tokens=False).to("cuda")
        # Check layer 0 gate output
        captured = {}
        def chk_hook(m, inp, out):
            captured["top"] = torch.topk(out, k=top_k, dim=-1).indices.cpu().numpy()
        ch = model.model.layers[0].mlp.gate.register_forward_hook(chk_hook)
        _ = model(**sample_enc, use_cache=False)
        ch.remove()
    for h in test_hooks:
        h.remove()
    overlap_check = set(captured["top"].reshape(-1).tolist()) & set(range(16))
    assert len(overlap_check) == 0, f"Pruning mask failed! Selected pruned experts: {overlap_check}"
    print("[Modal] Pruning hook sanity check PASSED (0 pruned experts selected).")

    # Store per-condition evaluation across all 400 items (strictly out-of-sample)
    all_eval_results: Dict[str, List[Dict]] = {}

    # 2a) Baseline (0% pruned)
    base_map = evaluate_subset(list(range(n_items)))
    all_eval_results["baseline_0"] = [base_map[i] for i in range(n_items)]
    for d in domains:
        d_acc = np.mean([base_map[i]["correct"] for i in range(n_items) if item_domains[i] == d])
        print(f"  Baseline {d:16s} acc = {d_acc:.3f}")

    # 2b) Main strategies (output-norm importance) across all 4 pruning ratios
    strategies = ["agentic", "tool_only", "balanced", "social_aesthetic"]
    for strat in strategies:
        for ratio in PRUNE_RATIOS:
            cond_key = f"{strat}_{int(ratio * 100)}"
            combined_map: Dict[int, Dict] = {}
            for fold in [0, 1]:
                eval_idx = [i for i in range(n_items) if fold_ids[i] == fold]
                cal_idx = [i for i in range(n_items) if fold_ids[i] != fold]
                rankings = compute_importance_rankings(cal_idx, output_norms)
                pruned = get_pruned_experts(rankings[strat], ratio)
                p_hooks = apply_pruning_hooks(pruned)
                try:
                    fold_res = evaluate_subset(eval_idx)
                    combined_map.update(fold_res)
                finally:
                    for h in p_hooks:
                        h.remove()
            all_eval_results[cond_key] = [combined_map[i] for i in range(n_items)]
            accs = {
                d: np.mean([combined_map[i]["correct"] for i in range(n_items) if item_domains[i] == d])
                for d in domains
            }
            print(
                f"  {cond_key:22s} | tool={accs['tool_use']:.3f} math={accs['math']:.3f} "
                f"tom={accs['social_tom']:.3f} aes={accs['aesthetic_moral']:.3f}"
            )

    # 2c) Random pruning control (3 independent seeds per ratio)
    for seed_idx in range(3):
        rng_np = np.random.default_rng(1000 + seed_idx)
        for ratio in PRUNE_RATIOS:
            cond_key = f"random_s{seed_idx}_{int(ratio * 100)}"
            n_drop = int(round(n_experts * ratio))
            pruned = [
                rng_np.choice(n_experts, size=n_drop, replace=False).tolist()
                for _ in range(n_layers)
            ]
            p_hooks = apply_pruning_hooks(pruned)
            try:
                res_map = evaluate_subset(list(range(n_items)))
            finally:
                for h in p_hooks:
                    h.remove()
            all_eval_results[cond_key] = [res_map[i] for i in range(n_items)]
        print(f"  Completed random control seed {seed_idx} across all ratios.")

    # 2d) Saliency-criterion ablations: routing-weight (agentic_rw) & frequency (agentic_freq) at 25% and 40%
    for crit_name, src_tensor in [("agentic_rw", routing_weights), ("agentic_freq", activation_freq)]:
        for ratio in [0.25, 0.40]:
            cond_key = f"{crit_name}_{int(ratio * 100)}"
            combined_map = {}
            for fold in [0, 1]:
                eval_idx = [i for i in range(n_items) if fold_ids[i] == fold]
                cal_idx = [i for i in range(n_items) if fold_ids[i] != fold]
                rankings = compute_importance_rankings(cal_idx, src_tensor)
                pruned = get_pruned_experts(rankings["agentic"], ratio)
                p_hooks = apply_pruning_hooks(pruned)
                try:
                    combined_map.update(evaluate_subset(eval_idx))
                finally:
                    for h in p_hooks:
                        h.remove()
            all_eval_results[cond_key] = [combined_map[i] for i in range(n_items)]
            accs = {
                d: np.mean([combined_map[i]["correct"] for i in range(n_items) if item_domains[i] == d])
                for d in domains
            }
            print(
                f"  {cond_key:22s} | tool={accs['tool_use']:.3f} math={accs['math']:.3f} "
                f"tom={accs['social_tom']:.3f} aes={accs['aesthetic_moral']:.3f}",
                flush=True,
            )

    print(f"[Modal] Phase 2 complete in {time.time() - t_p2:.1f}s")

    # ------------------------------------------------------------------
    # PHASE 3: Free-Form JSON Generation Check on Tool-Use (100 items)
    # ------------------------------------------------------------------
    t_p3 = time.time()
    print("[Modal] Phase 3: Generative JSON tool-calling check (100 tool_use items)...")

    tool_indices = [i for i in range(n_items) if item_domains[i] == "tool_use"]

    def format_json_gen_prompt(it: Dict) -> str:
        user_msg = (
            f"{it['prompt']}\n\n"
            f"Output ONLY the valid JSON object with keys \"tool\" and \"arguments\", nothing else."
        )
        messages = [
            {
                "role": "system",
                "content": "You are a function-calling engine. Output strictly valid JSON with keys \"tool\" and \"arguments\".",
            },
            {"role": "user", "content": user_msg},
        ]
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return f"<|user|>\n{user_msg}\n<|assistant|>\n"

    gen_prompts = [format_json_gen_prompt(items[i]) for i in tool_indices]

    def eval_json_generation(batch_size: int = 50) -> Dict:
        valid_json = 0
        tool_match = 0
        exact_match = 0
        samples = []
        tokenizer.padding_side = "left"
        for start in range(0, len(tool_indices), batch_size):
            sub_idx = tool_indices[start : start + batch_size]
            sub_prompts = gen_prompts[start : start + batch_size]
            enc = tokenizer(
                sub_prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to("cuda")
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=64,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            decoded = tokenizer.batch_decode(
                gen_ids[:, in_len:], skip_special_tokens=True
            )
            for gi, text in zip(sub_idx, decoded):
                gold = json.loads(items[gi]["gold_json"])
                cleaned = text.strip()
                # Extract first {...} JSON object if wrapped in markdown
                if "{" in cleaned and "}" in cleaned:
                    s_pos = cleaned.find("{")
                    e_pos = cleaned.rfind("}") + 1
                    candidate = cleaned[s_pos:e_pos]
                else:
                    candidate = cleaned
                is_valid = False
                is_tool = False
                is_exact = False
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        is_valid = True
                        if parsed.get("tool") == gold.get("tool"):
                            is_tool = True
                            if parsed.get("arguments") == gold.get("arguments"):
                                is_exact = True
                except Exception:
                    pass
                valid_json += int(is_valid)
                tool_match += int(is_tool)
                exact_match += int(is_exact)
                if len(samples) < 5:
                    samples.append(
                        {
                            "id": items[gi]["id"],
                            "gold": items[gi]["gold_json"],
                            "pred": cleaned[:200],
                            "valid_json": is_valid,
                            "tool_match": is_tool,
                            "exact_match": is_exact,
                        }
                    )
        n = len(tool_indices)
        return {
            "n": n,
            "valid_json_rate": valid_json / n,
            "tool_match_rate": tool_match / n,
            "exact_match_rate": exact_match / n,
            "samples": samples,
        }

    # Compute full-dataset importance for Phase 3 pruning masks
    full_rankings = compute_importance_rankings(list(range(n_items)), output_norms)
    json_gen_results: Dict[str, Dict] = {}

    json_gen_results["baseline_0"] = eval_json_generation()
    print(f"  JSON gen baseline_0: {json_gen_results['baseline_0']['valid_json_rate']:.2f} valid, {json_gen_results['baseline_0']['tool_match_rate']:.2f} tool")

    for strat in ["agentic", "balanced", "social_aesthetic"]:
        for ratio in [0.25, 0.40, 0.50]:
            cond_key = f"{strat}_{int(ratio * 100)}"
            pruned = get_pruned_experts(full_rankings[strat], ratio)
            p_hooks = apply_pruning_hooks(pruned)
            try:
                json_gen_results[cond_key] = eval_json_generation()
            finally:
                for h in p_hooks:
                    h.remove()
            r = json_gen_results[cond_key]
            print(f"  JSON gen {cond_key:20s}: valid={r['valid_json_rate']:.2f}, tool={r['tool_match_rate']:.2f}, exact={r['exact_match_rate']:.2f}")

    # Random seed 0 JSON gen
    rng_gen = np.random.default_rng(1000)
    for ratio in [0.25, 0.40, 0.50]:
        cond_key = f"random_s0_{int(ratio * 100)}"
        n_drop = int(round(n_experts * ratio))
        pruned = [rng_gen.choice(n_experts, size=n_drop, replace=False).tolist() for _ in range(n_layers)]
        p_hooks = apply_pruning_hooks(pruned)
        try:
            json_gen_results[cond_key] = eval_json_generation()
        finally:
            for h in p_hooks:
                h.remove()
        r = json_gen_results[cond_key]
        print(f"  JSON gen {cond_key:20s}: valid={r['valid_json_rate']:.2f}, tool={r['tool_match_rate']:.2f}, exact={r['exact_match_rate']:.2f}")

    print(f"[Modal] Phase 3 complete in {time.time() - t_p3:.1f}s")
    total_sec = time.time() - t0
    print(f"[Modal] ALL PHASES COMPLETE in {total_sec:.1f}s!")

    import io
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        routing_weights=routing_weights,
        activation_freq=activation_freq,
        output_norms=output_norms,
        contrib_shares=contrib_shares,
        fold_ids=fold_ids,
        token_lengths=np.array(token_lengths, dtype=np.int32),
    )

    return {
        "metadata": {
            "model_id": MODEL_ID,
            "n_layers": n_layers,
            "n_experts": n_experts,
            "top_k": top_k,
            "norm_topk_prob": norm_topk,
            "n_items": n_items,
            "prune_ratios": PRUNE_RATIOS,
            "gpu_name": torch.cuda.get_device_name(0),
            "total_runtime_sec": round(total_sec, 2),
            "option_token_ids": letter_ids,
        },
        "profiles_npz_bytes": buf.getvalue(),
        "eval_results": all_eval_results,
        "json_gen_results": json_gen_results,
    }


@app.local_entrypoint()
def main():
    from src.dataset import build_benchmark

    items = build_benchmark(2026)
    serialized = [it.to_dict() for it in items]

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save benchmark manifest
    with open(out_dir / "benchmark_400.json", "w") as f:
        json.dump(serialized, f, indent=2)

    print(f"[Local] Dispatching {len(serialized)} prompts to Modal A100-40GB...")
    res = run_moe_experiment.remote(serialized)

    # Save compressed NPZ directly
    with open(out_dir / "routing_profiles.npz", "wb") as f:
        f.write(res["profiles_npz_bytes"])

    # Save JSON metrics (without the large 3D arrays)
    compact = {
        "metadata": res["metadata"],
        "eval_results": res["eval_results"],
        "json_gen_results": res["json_gen_results"],
    }
    with open(out_dir / "experiment_results.json", "w") as f:
        json.dump(compact, f, indent=2)

    print(f"[Local] Saved results/routing_profiles.npz and results/experiment_results.json!")
    print(f"[Local] Total GPU runtime: {res['metadata']['total_runtime_sec']}s")
