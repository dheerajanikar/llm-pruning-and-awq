
#!/usr/bin/env python
"""Memory vs computation ablation study on Qwen/Qwen2.5-1.5B-Instruct.

Scoring: single forward pass; next-token logits for " A"," B"," C"," D" after a prompt
ending in "Answer:"; prediction = argmax over the 4; normalized prob = softmax over the 4.
All conditions are evaluated on the same 96 prompts; original weights are restored
(and restoration is verified) before every condition.
"""
import json, time, copy, sys, platform
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
RESULTS_DIR.mkdir(exist_ok=True)

torch.set_num_threads(8)
torch.manual_seed(0)
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LOG = open(HERE / "experiment.log", "w")

def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n"); LOG.flush()

tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).eval()
bench = json.load(open(HERE / "benchmark.json"))

INSTR = "Answer the following multiple-choice question. Reply with only the letter of the correct option.\n\n"
def fmt(it):
    return (INSTR + it["question"].rstrip("\n") + "\n"
            + "\n".join(f"{L}. {it['choices'][L]}" for L in "ABCD") + "\nAnswer:")

PROMPTS = [fmt(it) for it in bench]
CAND = [tok.encode(" " + L, add_special_tokens=False) for L in "ABCD"]
assert all(len(c) == 1 for c in CAND)
CAND = torch.tensor([c[0] for c in CAND])
GOLD = torch.tensor(["ABCD".index(it["answer"]) for it in bench])
TRACKS = {t: [i for i, it in enumerate(bench) if it["track"] == t] for t in ["memory", "computation"]}
CATS = sorted(set(it["category"] for it in bench))

@torch.inference_mode()
def evaluate(bs=8):
    probs = []
    for i in range(0, len(PROMPTS), bs):
        enc = tok(PROMPTS[i:i+bs], return_tensors="pt", padding=True, add_special_tokens=False)
        logits = model(**enc).logits[:, -1, :].float()
        probs.append(torch.softmax(logits[:, CAND], dim=-1))
    p = torch.cat(probs)
    pred = p.argmax(-1)
    correct = pred == GOLD
    pc = p[torch.arange(len(GOLD)), GOLD]
    out = {"predictions": ["ABCD"[k] for k in pred.tolist()]}
    for t, idx in TRACKS.items():
        idx = torch.tensor(idx)
        out[t] = {"accuracy": round(correct[idx].float().mean().item() * 100, 2),
                  "mean_p_correct": round(pc[idx].mean().item(), 4),
                  "n_correct": int(correct[idx].sum())}
    out["by_category"] = {}
    for c in CATS:
        idx = torch.tensor([i for i, it in enumerate(bench) if it["category"] == c])
        out["by_category"][c] = {"accuracy": round(correct[idx].float().mean().item() * 100, 2),
                                 "mean_p_correct": round(pc[idx].mean().item(), 4), "n": len(idx)}
    return out

# ---------------- weight bookkeeping ----------------
ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
layers = model.model.layers
N_LAYERS = len(layers)
named = dict(model.named_parameters())

def group_params(kinds, layer_ids=None):
    ids = range(N_LAYERS) if layer_ids is None else layer_ids
    res = []
    for li in ids:
        for k in kinds:
            mod = getattr(layers[li].self_attn, k, None) if k in ATTN else getattr(layers[li].mlp, k)
            res.append((f"layers.{li}.{k}", mod.weight))
    return res

attn_params = group_params(ATTN)
mlp_params = group_params(MLP)
# bands: 28 layers -> 9 / 9 / 10 (as equal as possible)
b1, b2 = N_LAYERS // 3, 2 * (N_LAYERS // 3)
BANDS = {"early": list(range(0, b1)), "middle": list(range(b1, b2)), "late": list(range(b2, N_LAYERS))}

total_params = sum(p.numel() for p in model.parameters())
# tied embeddings counted once by named_parameters
embed_params = model.model.embed_tokens.weight.numel()
n_attn = sum(p.numel() for _, p in attn_params)
n_mlp = sum(p.numel() for _, p in mlp_params)
attn_bias = sum(getattr(layers[li].self_attn, k).bias.numel() for li in range(N_LAYERS) for k in ATTN
                if getattr(layers[li].self_attn, k).bias is not None)

ORIG = {n: p.detach().clone() for n, p in named.items()}

def restore():
    with torch.no_grad():
        for n, p in named.items():
            p.copy_(ORIG[n])

def verify_restored():
    return all(torch.equal(p, ORIG[n]) for n, p in named.items())

@torch.no_grad()
def prune(params, sparsity):
    """Global unstructured magnitude pruning over the given weight tensors.
    Threshold found exactly via a histogram over bf16 bit patterns (all magnitudes >= 0,
    so bf16 bit order == numeric order), avoiding a multi-GB concatenated copy."""
    hist = torch.zeros(1 << 16, dtype=torch.int64)
    total = 0
    for _, p in params:
        assert p.dtype == torch.bfloat16
        bits = p.detach().abs().view(torch.int16).flatten().to(torch.int64)
        hist += torch.bincount(bits, minlength=1 << 16)
        total += p.numel()
    k = int(round(sparsity * total))
    cum = torch.cumsum(hist, 0)
    # threshold bin = smallest bin index t such that cum[t] >= k
    t = int(torch.searchsorted(cum, torch.tensor(k, dtype=torch.int64)).item())
    below = int(cum[t - 1].item()) if t > 0 else 0
    need_from_ties = k - below  # how many weights equal to threshold must be zeroed
    zeroed = 0
    for _, p in params:
        bits = p.detach().abs().view(torch.int16).to(torch.int64)
        lt = bits < t
        p[lt] = 0
        zeroed += int(lt.sum())
        if need_from_ties > 0:
            eq_idx = (bits == t).flatten().nonzero().flatten()
            take = min(need_from_ties, eq_idx.numel())
            if take > 0:
                flat = p.view(-1)
                flat[eq_idx[:take]] = 0
                need_from_ties -= take
                zeroed += take
    thr = torch.tensor(t, dtype=torch.int16).view(torch.bfloat16).item()
    return {"target_sparsity": sparsity, "achieved_sparsity": round(zeroed / total, 4),
            "weights_in_group": int(total), "weights_zeroed": zeroed, "magnitude_threshold": thr}

@torch.no_grad()
def quantize(params, mode):
    """Per-output-row symmetric post-training quantization (weights stored dequantized in bf16)."""
    rel_err_num, rel_err_den = 0.0, 0.0
    for _, p in params:
        w = p.detach().float()
        if mode == "int4":
            scale = w.abs().amax(dim=1, keepdim=True) / 7.0
            scale = torch.where(scale == 0, torch.ones_like(scale), scale)
            q = torch.clamp(torch.round(w / scale), -7, 7)
            deq = q * scale
        elif mode == "ternary":
            scale = w.abs().mean(dim=1, keepdim=True)  # BitNet b1.58 absmean, per row
            scale = torch.where(scale == 0, torch.ones_like(scale), scale)
            q = torch.clamp(torch.round(w / scale), -1, 1)
            deq = q * scale
        else:
            raise ValueError(mode)
        rel_err_num += ((deq - w) ** 2).sum().item()
        rel_err_den += (w ** 2).sum().item()
        p.copy_(deq.to(p.dtype))
    return {"relative_weight_mse": round(rel_err_num / rel_err_den, 5)}

results = {
    "model": MODEL,
    "dtype": "bfloat16",
    "device": "cpu",
    "threads": 8,
    "torch_version": torch.__version__,
    "scoring": "single forward pass; prompt ends with 'Answer:'; candidates ' A',' B',' C',' D' (each one token); accuracy = argmax over 4; mean_p_correct = softmax over the 4 choices at the correct letter",
    "prompt_example": PROMPTS[0],
    "architecture": {
        "layers": N_LAYERS, "hidden_size": model.config.hidden_size,
        "intermediate_size": model.config.intermediate_size,
        "attention_heads": model.config.num_attention_heads,
        "kv_heads": model.config.num_key_value_heads,
        "total_params": total_params,
        "embedding_params_tied": embed_params,
        "attention_linear_weights": n_attn,
        "attention_biases": attn_bias,
        "mlp_linear_weights": n_mlp,
        "attention_pct_of_total": round(100 * n_attn / total_params, 2),
        "mlp_pct_of_total": round(100 * n_mlp / total_params, 2),
        "mlp_to_attention_ratio": round(n_mlp / n_attn, 3),
        "layer_bands": {k: [v[0], v[-1]] for k, v in BANDS.items()},
        "layer_band_sizes": {k: len(v) for k, v in BANDS.items()},
    },
    "conditions": [],
}

def run_condition(name, experiment, apply_fn=None, meta=None):
    restore()
    assert verify_restored(), "restore failed"
    info = apply_fn() if apply_fn else {}
    t = time.time()
    ev = evaluate()
    ev_time = time.time() - t
    restore()
    assert verify_restored(), "restore failed after condition"
    rec = {"name": name, "experiment": experiment, **(meta or {}), **(info or {}),
           "memory": ev["memory"], "computation": ev["computation"],
           "by_category": ev["by_category"], "predictions": ev["predictions"],
           "eval_seconds": round(ev_time, 1)}
    results["conditions"].append(rec)
    m, c = ev["memory"], ev["computation"]
    log(f"{name:<44} | MEM acc {m['accuracy']:6.2f}  p {m['mean_p_correct']:.4f} | COMP acc {c['accuracy']:6.2f}  p {c['mean_p_correct']:.4f} | {ev_time:.1f}s"
        + (f" | {info}" if info else ""))
    json.dump(results, open(RESULTS_DIR / "results.json", "w"), indent=2)
    return rec

log(f"Model {MODEL} | layers {N_LAYERS} | total params {total_params:,}")
log(f"Attention linear weights {n_attn:,} ({100*n_attn/total_params:.2f}%) | MLP linear weights {n_mlp:,} ({100*n_mlp/total_params:.2f}%) | ratio MLP/Attn {n_mlp/n_attn:.2f}")
log(f"Embedding (tied) {embed_params:,} | attention biases {attn_bias:,}")
log(f"Bands: " + ", ".join(f"{k}={v[0]}-{v[-1]} ({len(v)} layers)" for k, v in BANDS.items()))
log("")
base = run_condition("baseline", "baseline")

log("\n== Experiment 1: global magnitude pruning, MLP-only vs Attention-only ==")
for s in [0.20, 0.35, 0.50, 0.60]:
    run_condition(f"prune_mlp_{int(s*100)}", "exp1_global_pruning",
                  lambda s=s: prune(mlp_params, s), {"target": "mlp", "sparsity": s})
for s in [0.20, 0.35, 0.50, 0.60]:
    run_condition(f"prune_attention_{int(s*100)}", "exp1_global_pruning",
                  lambda s=s: prune(attn_params, s), {"target": "attention", "sparsity": s})

log("\n== Experiment 2: layer-band MLP pruning ==")
for s in [0.50, 0.70]:
    for band, ids in BANDS.items():
        params = group_params(MLP, ids)
        run_condition(f"prune_mlp_{band}_{int(s*100)}", "exp2_band_pruning",
                      lambda params=params, s=s: prune(params, s),
                      {"band": band, "layers": [ids[0], ids[-1]], "sparsity": s,
                       "band_mlp_weights": sum(p.numel() for _, p in params)})

log("\n== Experiment 3: post-training quantization (per-output-row symmetric) ==")
for mode in ["int4", "ternary"]:
    for tgt, params in [("mlp", mlp_params), ("attention", attn_params), ("both", mlp_params + attn_params)]:
        run_condition(f"quant_{mode}_{tgt}", "exp3_quantization",
                      lambda params=params, mode=mode: quantize(params, mode),
                      {"target": tgt, "format": mode, "weights_quantized": sum(p.numel() for _, p in params)})

# deltas vs baseline
bm, bc = base["memory"], base["computation"]
log("\n== Summary: change vs baseline (negative = degradation) ==")
log(f"{'condition':<44} | {'dMemAcc':>8} {'dMemP':>8} | {'dCompAcc':>8} {'dCompP':>8} | {'gap dMemP-dCompP':>16}")
for r in results["conditions"]:
    dm_a = r["memory"]["accuracy"] - bm["accuracy"]; dm_p = r["memory"]["mean_p_correct"] - bm["mean_p_correct"]
    dc_a = r["computation"]["accuracy"] - bc["accuracy"]; dc_p = r["computation"]["mean_p_correct"] - bc["mean_p_correct"]
    r["delta_vs_baseline"] = {"memory_accuracy": round(dm_a, 2), "memory_p": round(dm_p, 4),
                              "computation_accuracy": round(dc_a, 2), "computation_p": round(dc_p, 4)}
    log(f"{r['name']:<44} | {dm_a:8.2f} {dm_p:8.4f} | {dc_a:8.2f} {dc_p:8.4f} | {dm_p-dc_p:16.4f}")
json.dump(results, open(RESULTS_DIR / "results.json", "w"), indent=2)
log("\nDone. results.json written.")
LOG.close()
