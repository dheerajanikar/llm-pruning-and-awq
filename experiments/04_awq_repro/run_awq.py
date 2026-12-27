#!/usr/bin/env python
"""Scaling-only AWQ (Lin et al., MLSys 2024) reproduction on Qwen2.5-1.5B-Instruct, FP32 CPU.

This run searches a per-linear alpha, folds 1/s into the fake-quantized weight,
skips auto-clip, and does not share scales across q/k/v or gate/up.
"""
import json, time, os, math
from pathlib import Path
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

torch.set_num_threads(8)
os.environ["HF_HUB_OFFLINE"] = "0"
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

# ---- identical deterministic selection as mixed-precision / mlp-band-validation ----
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
NL = len(layers)
assert NL == 28
LIN = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
       "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
def get_lin(layer, name):
    m = layer
    for p in name.split("."):
        m = getattr(m, p)
    return m

# originals on disk (avoid doubling RAM)
ORIG_PATH = DIR / "orig_linears.pt"
orig = {f"{i}.{n}": get_lin(layers[i], n).weight.detach().clone() for i in range(NL) for n in LIN}
torch.save(orig, ORIG_PATH)
NLIN_PARAMS = sum(v.numel() for v in orig.values())
del orig
log(f"saved originals of {NL*len(LIN)} linear weights ({NLIN_PARAMS:,} params) to disk")

def restore():
    o = torch.load(ORIG_PATH, mmap=True)
    with torch.no_grad():
        for k, v in o.items():
            i, n = k.split(".", 1)
            get_lin(layers[int(i)], n).weight.copy_(v)
    del o

# ---------------- calibration data ----------------
NS, SL = 32, 128
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
texts = [t for t in ds["text"] if t.strip()]
calib_text = "\n\n".join(texts)
ids = tok(calib_text[:20000], return_tensors="pt", add_special_tokens=False).input_ids[0]
calib = ids[: NS * SL].view(NS, SL)
assert calib.shape == (NS, SL)
# leakage check: calibration text vs benchmark questions (exact substring of question text)
bench_qs = [it["question"].strip() for it in selected]
leak = [q for q in bench_qs if len(q) > 40 and q in calib_text]
calib_decoded = tok.decode(calib.flatten())
log(f"calibration: wikitext-2-raw-v1 train, {len(ds)} rows, {len(texts)} non-empty; {NS}x{SL}={NS*SL} tokens; "
    f"benchmark questions found verbatim in calib text: {len(leak)}")

# ---------------- capture layer-0 inputs + kwargs ----------------
class Catcher(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
    def forward(self, inp, **kwargs):
        CAP["inp"] = inp.detach().clone()
        CAP["kwargs"] = kwargs
        raise ValueError
CAP = {}
layers[0] = Catcher(layers[0])
try:
    with torch.inference_mode():
        model(calib)
except ValueError:
    pass
layers[0] = layers[0].module
inps = CAP["inp"]
lkw = {k: v for k, v in CAP["kwargs"].items() if k in ("attention_mask", "position_ids", "position_embeddings", "cache_position")}
lkw = {k: (tuple(t.detach() for t in v) if isinstance(v, tuple) else (v.detach() if torch.is_tensor(v) else v)) for k, v in lkw.items()}
log(f"captured layer-0 input {tuple(inps.shape)}; kwargs: " + ", ".join(f"{k}:{tuple(v.shape) if torch.is_tensor(v) else type(v).__name__}" for k, v in lkw.items()))

# ---------------- quantizer: group-128 asymmetric (AWQ pseudo_quantize_tensor) ----------------
G = 128
def q_asym(w, bits):
    org = w.shape
    x = w.reshape(-1, G)
    mx = x.amax(1, keepdim=True); mn = x.amin(1, keepdim=True)
    max_int = 2 ** bits - 1
    scale = (mx - mn).clamp(min=1e-5) / max_int
    zero = (-torch.round(mn / scale)).clamp_(0, max_int)
    q = (torch.clamp(torch.round(x / scale) + zero, 0, max_int) - zero) * scale
    return q.reshape(org)

ALPHAS = [round(0.1 * i, 1) for i in range(11)]
N_SUB = 512
gen = torch.Generator().manual_seed(0)

def awq_search(W, X, bits):
    """W [out,in], X [tokens,in]. Returns best alpha, W_eff, mse list."""
    s_X = X.abs().mean(0).clamp(min=1e-6)
    idx = torch.randperm(X.shape[0], generator=gen)[:N_SUB]
    Xs = X[idx]
    mses = []
    best = (float("inf"), None, None)
    for a in ALPHAS:
        sc = s_X.pow(a)
        sc = sc / (sc.max() * sc.min()).sqrt()
        Wq = q_asym(W * sc.unsqueeze(0), bits) / sc.unsqueeze(0)
        mse = ((Wq - W) @ Xs.T).pow(2).mean().item()
        mses.append(mse)
        if mse < best[0]:
            best = (mse, a, Wq)
    return best[1], best[2], mses, s_X

def salient_oracle(W, bits, s_X, frac, mode, seed):
    Wq = q_asym(W, bits)
    k = max(1, int(round(frac * W.shape[1])))
    if mode == "top":
        cols = torch.topk(s_X, k).indices
    else:
        cols = torch.randperm(W.shape[1], generator=torch.Generator().manual_seed(seed))[:k]
    Wq[:, cols] = W[:, cols]
    return Wq, k

CONDS = ["rtn_asym_int4", "awq_asym_int4", "rtn_asym_int3", "salient1pct_int3", "random1pct_int3", "awq_asym_int3"]
for c in CONDS:
    os.makedirs(DIR / f"weights_{c}", exist_ok=True)
stats = {"per_linear": []}
tcal = time.time()
hs = inps
with torch.inference_mode():
    for i in range(NL):
        layer = layers[i]
        feats = {}
        handles = []
        for n in LIN:
            def hook(m, x, y, n=n):
                feats[n] = x[0].detach().reshape(-1, x[0].shape[-1]).float()
            handles.append(get_lin(layer, n).register_forward_hook(hook))
        out = layer(hs, **lkw)
        hs = (out[0] if isinstance(out, tuple) else out).detach()
        for h in handles:
            h.remove()
        pend = {c: {} for c in CONDS}
        for n in LIN:
            W = get_lin(layer, n).weight.detach().float()
            X = feats[n]
            key = f"{i}.{n}"
            rec = {"layer": i, "linear": n, "in_features": W.shape[1], "out_features": W.shape[0]}
            a4, W4, m4, s_X = awq_search(W, X, 4)
            a3, W3, m3, _ = awq_search(W, X, 3)
            layer_out = {}
            layer_out["awq_asym_int4"] = W4
            layer_out["awq_asym_int3"] = W3
            layer_out["rtn_asym_int4"] = q_asym(W, 4)
            Wrtn3 = q_asym(W, 3)
            layer_out["rtn_asym_int3"] = Wrtn3
            # alpha=0 must equal RTN
            if a4 == 0.0:
                assert torch.equal(W4, layer_out["rtn_asym_int4"])
            if a3 == 0.0:
                assert torch.equal(W3, Wrtn3)
            Ws, k = salient_oracle(W, 3, s_X, 0.01, "top", 0)
            Wr, _ = salient_oracle(W, 3, s_X, 0.01, "random", seed=1000 * i + LIN.index(n))
            layer_out["salient1pct_int3"] = Ws
            layer_out["random1pct_int3"] = Wr
            srt = s_X.sort(descending=True).values
            top1 = srt[:k].mean().item()
            med = s_X.median().item()
            rec.update({
                "alpha_int4": a4, "alpha_int3": a3,
                "mse_grid_int4": m4, "mse_grid_int3": m3,
                "mse_rtn_int4": m4[0], "mse_awq_int4": min(m4),
                "mse_rtn_int3": m3[0], "mse_awq_int3": min(m3),
                "act_top1pct_mean": top1, "act_median": med, "act_max": srt[0].item(),
                "outlier_ratio_top1pct_over_median": top1 / med,
                "outlier_ratio_max_over_median": srt[0].item() / med,
                "salient_k_channels": k,
            })
            stats["per_linear"].append(rec)
            for c in CONDS:
                pend[c][key] = layer_out[c].clone()
        for c in CONDS:
            torch.save(pend[c], DIR / f"weights_{c}" / f"layer_{i}.pt")
        del pend, layer_out
        log(f"layer {i:2d} calibrated | alpha4 " + " ".join(f"{r['alpha_int4']:.1f}" for r in stats['per_linear'][-7:])
            + " | alpha3 " + " ".join(f"{r['alpha_int3']:.1f}" for r in stats['per_linear'][-7:]))
        del feats
calib_seconds = time.time() - tcal
log(f"calibration + AWQ search done in {calib_seconds:.1f}s")

# save quantized weights to disk per condition (RAM)

pl = stats["per_linear"]
def dist(key):
    d = {}
    for r in pl:
        d[f"{r[key]:.1f}"] = d.get(f"{r[key]:.1f}", 0) + 1
    return dict(sorted(d.items()))
ratios = sorted(r["outlier_ratio_top1pct_over_median"] for r in pl)
maxr = sorted(r["outlier_ratio_max_over_median"] for r in pl)
def pct(v, q):
    return v[min(len(v) - 1, int(q * len(v)))]
summary = {
    "n_linears": len(pl),
    "alpha_int4_mean": sum(r["alpha_int4"] for r in pl) / len(pl),
    "alpha_int3_mean": sum(r["alpha_int3"] for r in pl) / len(pl),
    "alpha_int4_distribution": dist("alpha_int4"),
    "alpha_int3_distribution": dist("alpha_int3"),
    "alpha_int4_zero_count": sum(r["alpha_int4"] == 0 for r in pl),
    "alpha_int3_zero_count": sum(r["alpha_int3"] == 0 for r in pl),
    "outlier_ratio_top1pct_over_median": {"mean": sum(ratios) / len(ratios), "median": pct(ratios, 0.5), "min": ratios[0], "max": ratios[-1]},
    "outlier_ratio_max_over_median": {"mean": sum(maxr) / len(maxr), "median": pct(maxr, 0.5), "min": maxr[0], "max": maxr[-1]},
    "calib_output_mse_reduction": {
        "int4": 1 - sum(r["mse_awq_int4"] for r in pl) / sum(r["mse_rtn_int4"] for r in pl),
        "int3": 1 - sum(r["mse_awq_int3"] for r in pl) / sum(r["mse_rtn_int3"] for r in pl),
    },
    "by_linear_type": {},
}
for n in LIN:
    rs = [r for r in pl if r["linear"] == n]
    summary["by_linear_type"][n] = {
        "alpha_int4_mean": sum(r["alpha_int4"] for r in rs) / len(rs),
        "alpha_int3_mean": sum(r["alpha_int3"] for r in rs) / len(rs),
        "outlier_ratio_top1pct_over_median_mean": sum(r["outlier_ratio_top1pct_over_median"] for r in rs) / len(rs),
    }
stats["summary"] = summary
log("alpha INT4 mean %.3f dist %s" % (summary["alpha_int4_mean"], summary["alpha_int4_distribution"]))
log("alpha INT3 mean %.3f dist %s" % (summary["alpha_int3_mean"], summary["alpha_int3_distribution"]))
log("outlier ratio top1%%/median: mean %.2f median %.2f min %.2f max %.2f" % tuple(summary["outlier_ratio_top1pct_over_median"][k] for k in ("mean", "median", "min", "max")))
log("calib output MSE reduction AWQ vs RTN: int4 %.1f%% int3 %.1f%%" % (100 * summary["calib_output_mse_reduction"]["int4"], 100 * summary["calib_output_mse_reduction"]["int3"]))

# ---------------- evaluation ----------------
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

results = {
    "experiment": "AWQ (Lin et al., MLSys 2024) from-scratch reproduction on Qwen2.5-1.5B-Instruct, group-128 asymmetric",
    "model": M, "n_layers": NL, "dtype": "float32 (BF16 checkpoint cast to FP32)", "device": "cpu", "threads": 8, "batch_size": 8,
    "items": {"source": str(SRC / "benchmarks.json"), "selection": "identical to mlp-band-validation / mixed-precision (verified source indices)", "source_indices": sel_idx},
    "scoring": prev.get("scoring"),
    "quantization": {
        "scheme": "group-128 asymmetric, groups along input dim; scale=(max-min)/(2^b-1) clamped>=1e-5; integer zero=-round(min/scale) clamped to [0,2^b-1]; matches llm-awq pseudo_quantize_tensor",
        "quantized": "all 7 Linear weights per decoder layer (q,k,v,o,gate,up,down); embeddings, lm_head, RMSNorm, biases untouched (FP32)",
        "awq": "per-linear grid search alpha in {0.0..1.0 step 0.1}; s=s_X^alpha / sqrt(max(s)*min(s)); W_eff = Q(W*s)/s; objective = output MSE on 512 random calibration tokens",
        "deviations_from_official_llm_awq": [
            "official shares one scale across q/k/v and across gate/up and scores the whole attention/MLP block output; here each Linear is searched on its own output MSE (as specified)",
            "official skips o_proj scaling for GQA models (v_proj out dim != o_proj in dim); here o_proj is scaled too, valid because fake-quant folds 1/s into the weight",
            "official grid has 20 ratios (0..0.95 step 0.05); here 11 ratios (0..1.0 step 0.1) as specified",
            "official default also applies MSE-based weight clipping (auto_clip); not applied here",
            "official calibration is 128x512 Pile samples; here 32x128 WikiText-2 train tokens as specified",
        ],
    },
    "calibration": {
        "dataset": "Salesforce/wikitext, wikitext-2-raw-v1, train split",
        "construction": "non-empty rows joined with blank lines, tokenized without special tokens, first 4096 tokens -> 32 contiguous sequences of 128",
        "n_sequences": NS, "seq_len": SL, "n_tokens": NS * SL,
        "benchmark_questions_verbatim_in_calib_text": len(leak),
        "decoded_preview": calib_decoded[:300],
        "seconds": round(calib_seconds, 1),
        "stats": stats,
    },
    "conditions": {},
}
def save():
    json.dump(results, open(RESULTS_DIR / "results.json", "w"), indent=1)
save()

base = None
for name in ["fp32_baseline"] + CONDS:
    restore()
    if name != "fp32_baseline":
        with torch.no_grad():
            for li in range(NL):
                wq = torch.load(DIR / f"weights_{name}" / f"layer_{li}.pt")
                for k, v in wq.items():
                    i, n = k.split(".", 1)
                    get_lin(layers[int(i)], n).weight.copy_(v)
                del wq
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
    row = {"eval_seconds": round(dt, 1), "benchmarks": {}}
    accs, parts = [], []
    for bname in BENCHES:
        e = dict(ev[bname])
        e["delta_accuracy"] = round(e["accuracy"] - base[bname]["accuracy"], 2)
        accs.append(e["accuracy"])
        row["benchmarks"][bname] = e
        parts.append(f"{bname}: {e['accuracy']:5.1f}% ({e['delta_accuracy']:+5.1f}) p={e['mean_p_correct']:.3f}")
    row["overall_avg_accuracy"] = round(sum(accs) / 3, 2)
    row["overall_delta_accuracy"] = round(row["overall_avg_accuracy"] - sum(base[b]["accuracy"] for b in BENCHES) / 3, 2)
    row["overall_total_correct"] = sum(ev[b]["n_correct"] for b in BENCHES)
    row["overall_mean_p_correct"] = round(pc.mean().item(), 4)
    row["predictions_changed_vs_baseline"] = sum(a != b for a, b in zip(preds, base_preds))
    row["predictions"] = preds
    results["conditions"][name] = row
    log(f"{name:20s} | " + " | ".join(parts) + f" | avg {row['overall_avg_accuracy']:.1f}% ({row['overall_delta_accuracy']:+.1f}) p={row['overall_mean_p_correct']:.3f} | {dt:.1f}s")
    save()
restore()
results["total_seconds"] = round(time.time() - T0, 1)
save()
log(f"ALL DONE in {time.time()-T0:.1f}s")
