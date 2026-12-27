#!/usr/bin/env python
"""Mixed-precision group quantization (g=128) on Qwen2.5-1.5B-Instruct, same 180 public items as mlp-band-validation."""
import json, time, os, random
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.set_num_threads(8)
os.environ["HF_HUB_OFFLINE"] = "1"
DIR = Path(__file__).resolve().parent
SRC = DIR.parent / "02_mlp_band_validation"
RESULTS_DIR = DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)
LOG = open(DIR / "run.log", "w")
T0 = time.time()

def log(*a):
    s = f"[{time.time()-T0:6.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n"); LOG.flush()

M = "Qwen/Qwen2.5-1.5B-Instruct"
BENCHES = ["mmlu_memory", "mmlu_computation", "arc_challenge"]
INSTR = "Answer the following multiple-choice question. Reply with only the letter of the correct option.\n\n"
def fmt(it):
    return (INSTR + it["question"].rstrip("\n") + "\n"
            + "\n".join(f"{L}. {it['choices'][L]}" for L in "ABCD") + "\nAnswer:")

# ---- identical deterministic selection as run_validation.py ----
allitems = json.load(open(SRC / "benchmarks.json"))["items"]
for i, it in enumerate(allitems):
    it["_idx"] = i
    it["_len"] = len(fmt(it))
selected = []
sel_idx = {}
for b in BENCHES:
    pool = [it for it in allitems if it["benchmark"] == b]
    subs = sorted(set(it["subject"] for it in pool))
    per = 60 // len(subs)
    chosen = []
    for s in subs:
        sp = sorted([it for it in pool if it["subject"] == s], key=lambda it: (it["_len"], it["_idx"]))
        chosen += sp[:per]
    rest = sorted([it for it in pool if it not in chosen], key=lambda it: (it["_len"], it["_idx"]))
    chosen += rest[:60 - len(chosen)]
    assert len(chosen) == 60
    selected += chosen
    sel_idx[b] = [it["_idx"] for it in chosen]

prev = json.load(open(SRC / "results" / "results.json"))
for b in BENCHES:
    assert sel_idx[b] == prev["selection"]["per_benchmark"][b]["source_indices"], b
log("item selection verified identical to mlp-band-validation results.json (180 items)")
prev_base = prev["models"][M]["conditions"]["baseline"]

PROMPTS = [fmt(it) for it in selected]
GOLD = torch.tensor(["ABCD".index(it["answer"]) for it in selected])
BIDX = {b: torch.tensor([i for i, it in enumerate(selected) if it["benchmark"] == b]) for b in BENCHES}

tok = AutoTokenizer.from_pretrained(M)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
CAND = torch.tensor([tok.encode(" " + L, add_special_tokens=False)[0] for L in "ABCD"])
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32).eval()
assert next(model.parameters()).dtype == torch.float32
layers = model.model.layers
N = len(layers)
assert N == 28
BANDS = {"early": list(range(0, 9)), "middle": list(range(9, 18)), "late": list(range(18, 28))}
ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")

# classify every parameter
groups = {"attn": [], "early": [], "middle": [], "late": []}  # quantizable linear weights
kept = []  # 16-bit kept: embeddings, norms, biases
for n, p in model.named_parameters():
    if n.startswith("model.layers.") and n.endswith(".weight"):
        li = int(n.split(".")[2]); sub = n.split(".")[3]; nm = n.split(".")[4]
        if sub == "self_attn" and nm in ATTN:
            groups["attn"].append((n, p)); continue
        if sub == "mlp" and nm in MLP:
            band = next(k for k, v in BANDS.items() if li in v)
            groups[band].append((n, p)); continue
    kept.append((n, p))
cnt = {k: sum(p.numel() for _, p in v) for k, v in groups.items()}
kept_n = sum(p.numel() for _, p in kept)
TOTAL = sum(p.numel() for p in model.parameters())
assert sum(cnt.values()) + kept_n == TOTAL
assert all(p.shape[1] % 128 == 0 for v in groups.values() for _, p in v)
log(f"params total {TOTAL:,}; attn {cnt['attn']:,} ({cnt['attn']/TOTAL:.2%}); MLP early {cnt['early']:,}, middle {cnt['middle']:,}, late {cnt['late']:,} "
    f"(MLP total {sum(cnt[b] for b in BANDS)/TOTAL:.2%}); BF16-kept (embeddings/norms/biases) {kept_n:,} ({kept_n/TOTAL:.2%})")
ORIG = {n: p.detach().clone() for v in groups.values() for n, p in v}

G = 128
def quantize_(p, bits):
    """In-place fake quantization of p [out, in], groups of 128 along input dim. Returns dict of storage bits."""
    w = p.detach().float().view(p.shape[0], -1, G)
    ng = w.shape[0] * w.shape[1]
    if bits == 2:  # asymmetric 2-bit, 4 levels
        wmin = w.amin(-1, keepdim=True); wmax = w.amax(-1, keepdim=True)
        scale = ((wmax - wmin) / 3).half().float()
        zero = wmin.half().float()
        s = torch.where(scale > 0, scale, torch.ones_like(scale))
        q = torch.clamp(torch.round((w - zero) / s), 0, 3)
        deq = q * scale + zero
        meta_bits = 32 * ng
    else:
        qmax = 2 ** (bits - 1) - 1
        scale = (w.abs().amax(-1, keepdim=True) / qmax).half().float()
        s = torch.where(scale > 0, scale, torch.ones_like(scale))
        q = torch.clamp(torch.round(w / s), -qmax, qmax)
        deq = q * scale
        meta_bits = 16 * ng
    err = (deq - w).pow(2).sum().item()
    ref = w.pow(2).sum().item()
    p.copy_(deq.view(p.shape).to(p.dtype))
    return {"weights": p.numel(), "weight_bits": bits * p.numel(), "meta_bits": meta_bits, "groups": ng,
            "sq_err": err, "sq_ref": ref}

def restore():
    with torch.no_grad():
        for v in groups.values():
            for n, p in v:
                p.copy_(ORIG[n])

def verify_restored():
    return all(torch.equal(p, ORIG[n]) for v in groups.values() for n, p in v)

order = sorted(range(len(PROMPTS)), key=lambda i: len(PROMPTS[i]))

@torch.inference_mode()
def evaluate():
    probs = [None] * len(PROMPTS)
    for b in range(0, len(order), 8):
        ii = order[b:b+8]
        enc = tok([PROMPTS[i] for i in ii], return_tensors="pt", padding=True, add_special_tokens=False)
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
        p = torch.softmax(logits[:, CAND], dim=-1)
        for j, i in enumerate(ii):
            probs[i] = p[j]
    p = torch.stack(probs)
    pred = p.argmax(-1)
    correct = pred == GOLD
    pc = p[torch.arange(len(GOLD)), GOLD]
    out = {}
    for bname, idx in BIDX.items():
        out[bname] = {"accuracy": round(correct[idx].float().mean().item() * 100, 2),
                      "n_correct": int(correct[idx].sum()), "n": len(idx),
                      "mean_p_correct": round(pc[idx].mean().item(), 4)}
    out["_predictions"] = ["ABCD"[k] for k in pred.tolist()]
    out["_pc"] = pc
    return out

CONDS = [
    ("bf16_baseline", {}),
    ("uniform_int8", {"attn": 8, "early": 8, "middle": 8, "late": 8}),
    ("uniform_int4", {"attn": 4, "early": 4, "middle": 4, "late": 4}),
    ("uniform_int3", {"attn": 3, "early": 3, "middle": 3, "late": 3}),
    ("uniform_int2", {"attn": 2, "early": 2, "middle": 2, "late": 2}),
    ("mixed_late2_mid4_early4_attn8", {"attn": 8, "early": 4, "middle": 4, "late": 2}),
    ("mixed_late2_mid3_early4_attn8", {"attn": 8, "early": 4, "middle": 3, "late": 2}),
    ("mixed_late2_mid2_early4_attn8", {"attn": 8, "early": 4, "middle": 2, "late": 2}),
    ("control_reversed_early2_mid3_late4_attn8", {"attn": 8, "early": 2, "middle": 3, "late": 4}),
]

results = {
    "experiment": "Mixed-precision group quantization (group_size=128 along input dim) on Qwen2.5-1.5B-Instruct, public benchmarks",
    "model": M, "n_layers": N, "bands": {k: [v[0], v[-1]] for k, v in BANDS.items()},
    "items": {"source": str(SRC / "benchmarks.json"), "selection": "identical to mlp-band-validation (verified source indices)", "source_indices": sel_idx},
    "scoring": prev["scoring"],
    "quantization": {
        "group_size": G, "group_axis": "input dimension (columns)",
        "int8_int4_int3": "symmetric, q in [-qmax, qmax], qmax=2^(b-1)-1 (127/7/3), scale = max|w|/qmax stored as FP16 per group",
        "int2": "asymmetric, q in {0,1,2,3}, scale=(max-min)/3, zero=min, both stored as FP16 per group",
        "kept_bf16": "tied embeddings, all LayerNorm/RMSNorm weights, all biases",
        "method": "fake quantization: weights dequantized back to the FP32 inference dtype; size is the packed storage size",
        "size_units": "MB = bytes / 1e6 (decimal); MiB = bytes / 2^20 also reported",
    },
    "param_counts": {"total": TOTAL, **cnt, "bf16_kept": kept_n},
    "dtype": "float32 inference (weights are the original BF16 values exactly; BF16 CPU inference was nondeterministic run-to-run)", "device": "cpu", "threads": 8, "batch_size": 8,
    "conditions": {},
}
def save():
    json.dump(results, open(RESULTS_DIR / "results.json", "w"), indent=1)

base = None
for name, alloc in CONDS:
    restore()
    assert verify_restored()
    tq = time.time()
    bits_total = 16 * kept_n
    qinfo = {}
    with torch.no_grad():
        for g, b in alloc.items():
            agg = {"bits": b, "weights": 0, "weight_bits": 0, "meta_bits": 0, "sq_err": 0.0, "sq_ref": 0.0}
            for n, p in groups[g]:
                r = quantize_(p, b)
                for k in ("weights", "weight_bits", "meta_bits", "sq_err", "sq_ref"):
                    agg[k] += r[k]
            bits_total += agg["weight_bits"] + agg["meta_bits"]
            agg["rel_mse"] = round(agg["sq_err"] / agg["sq_ref"], 6)
            del agg["sq_err"], agg["sq_ref"]
            qinfo[g] = agg
    for g in groups:
        if g not in alloc:
            bits_total += 16 * cnt[g]
    nbytes = bits_total / 8
    tq = time.time() - tq
    t = time.time()
    ev = evaluate()
    dt = time.time() - t
    preds = ev.pop("_predictions"); pc = ev.pop("_pc")
    if base is None:
        base = ev; base_preds = preds
        same = sum(a == b for a, b in zip(preds, prev_base["predictions"]))
        ok = all(ev[b]["n_correct"] == prev_base["benchmarks"][b]["n_correct"] for b in BENCHES)
        log(f"baseline check vs mlp-band-validation: counts match={ok}; identical predictions {same}/180")
        results["baseline_reproduction"] = {"counts_match": ok, "identical_predictions": same}
    row = {"bits_allocation": {g: alloc.get(g, 16) for g in ("attn", "early", "middle", "late")},
           "size_bytes": int(round(nbytes)), "size_MB": round(nbytes / 1e6, 1), "size_MiB": round(nbytes / 2**20, 1),
           "avg_bpw": round(bits_total / TOTAL, 3), "quant_info": qinfo, "quant_seconds": round(tq, 1),
           "eval_seconds": round(dt, 1), "benchmarks": {}}
    accs, ps = [], []
    parts = []
    for bname in BENCHES:
        e = dict(ev[bname])
        e["delta_accuracy"] = round(e["accuracy"] - base[bname]["accuracy"], 2)
        accs.append(e["accuracy"]); ps.append(e["mean_p_correct"])
        row["benchmarks"][bname] = e
        parts.append(f"{bname}: {e['accuracy']:5.1f}% ({e['delta_accuracy']:+5.1f}) p={e['mean_p_correct']:.3f}")
    row["overall_avg_accuracy"] = round(sum(accs) / 3, 2)
    row["overall_delta_accuracy"] = round(row["overall_avg_accuracy"] - sum(base[b]["accuracy"] for b in BENCHES) / 3, 2)
    row["overall_total_correct"] = sum(ev[b]["n_correct"] for b in BENCHES)
    row["overall_mean_p_correct"] = round(pc.mean().item(), 4)
    row["predictions_changed_vs_baseline"] = sum(a != b for a, b in zip(preds, base_preds))
    row["predictions"] = preds
    results["conditions"][name] = row
    log(f"{name:42s} {row['size_MB']:7.1f} MB {row['avg_bpw']:5.2f} bpw | " + " | ".join(parts)
        + f" | avg {row['overall_avg_accuracy']:.1f}% ({row['overall_delta_accuracy']:+.1f}) p={row['overall_mean_p_correct']:.3f} | {dt:.1f}s")
    save()
restore()
assert verify_restored()
results["total_seconds"] = round(time.time() - T0, 1)
save()
log(f"ALL DONE in {time.time()-T0:.1f}s")
