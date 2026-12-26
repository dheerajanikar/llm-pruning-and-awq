#!/usr/bin/env python
"""3-model MLP layer-band pruning validation on public benchmarks (MMLU memory, MMLU computation, ARC-Challenge)."""
import json, time, gc, random, sys, os
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.set_num_threads(8)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
DIR = Path(__file__).resolve().parent
RESULTS_DIR = DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)
LOG = open(DIR / "run.log", "w")
T0 = time.time()

def log(*a):
    s = " ".join(str(x) for x in a)
    s = f"[{time.time()-T0:6.1f}s] " + s
    print(s, flush=True)
    LOG.write(s + "\n"); LOG.flush()

MODELS = ["Qwen/Qwen2.5-1.5B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "allenai/OLMo-2-0425-1B-Instruct"]
BENCHES = ["mmlu_memory", "mmlu_computation", "arc_challenge"]
INSTR = "Answer the following multiple-choice question. Reply with only the letter of the correct option.\n\n"
def fmt(it):
    return (INSTR + it["question"].rstrip("\n") + "\n"
            + "\n".join(f"{L}. {it['choices'][L]}" for L in "ABCD") + "\nAnswer:")

# ---------------- item selection (deterministic, seed 42) ----------------
allitems = json.load(open(DIR / "benchmarks.json"))["items"]
for i, it in enumerate(allitems):
    it["_idx"] = i
    it["_len"] = len(fmt(it))
rng = random.Random(42)
selected = []
selection_detail = {}
for b in BENCHES:
    pool = [it for it in allitems if it["benchmark"] == b]
    subs = sorted(set(it["subject"] for it in pool))
    per = 60 // len(subs)
    chosen = []
    for s in subs:
        sp = sorted([it for it in pool if it["subject"] == s], key=lambda it: (it["_len"], it["_idx"]))
        chosen += sp[:per]
    # top up to 60 with the shortest remaining items of this benchmark (ARC has one subject)
    rest = sorted([it for it in pool if it not in chosen], key=lambda it: (it["_len"], it["_idx"]))
    chosen += rest[:60 - len(chosen)]
    assert len(chosen) == 60
    selected += chosen
    from collections import Counter
    selection_detail[b] = {
        "n": len(chosen),
        "subjects": dict(Counter(it["subject"] for it in chosen)),
        "answers": dict(Counter(it["answer"] for it in chosen)),
        "prompt_chars_min_max": [min(it["_len"] for it in chosen), max(it["_len"] for it in chosen)],
        "n_over_900_chars": sum(it["_len"] > 900 for it in chosen),
        "source_indices": [it["_idx"] for it in chosen],
    }
FILTER_RULE = ("60 items per benchmark (180 total). MMLU memory and MMLU computation: the 20 shortest formatted "
               "prompts (character length, ties by original index) within each of the 3 subjects, so subjects stay "
               "balanced (only 41 of 100 memory items are <=900 chars, 33 of them geography, so a pure <=900 filter "
               "would have made memory ~80% geography). ARC-Challenge: the 60 shortest of 100 (all <=900 chars). "
               "No truncation. Deterministic; source benchmark itself was sampled with seed 42.")
log("selection:", json.dumps({b: {k: v for k, v in d.items() if k != "source_indices"} for b, d in selection_detail.items()}))

PROMPTS = [fmt(it) for it in selected]
GOLD = torch.tensor(["ABCD".index(it["answer"]) for it in selected])
BIDX = {b: torch.tensor([i for i, it in enumerate(selected) if it["benchmark"] == b]) for b in BENCHES}

results = {
    "experiment": "MLP layer-band magnitude pruning: early vs middle vs late, 3 models, public benchmarks",
    "selection": {"filter_rule": FILTER_RULE, "seed": 42, "total_items": len(selected), "per_benchmark": selection_detail},
    "scoring": ("single forward pass on raw prompt 'instruction + Question + A./B./C./D. + \\nAnswer:'; next-token logits "
                "for the 4 choice tokens; prediction = argmax over the 4; mean_p_correct = softmax over the 4 choices at the correct letter"),
    "prompt_example": PROMPTS[0],
    "pruning": "global unstructured magnitude pruning over the gate_proj/up_proj/down_proj weights of the layers in the band; exact original weights restored (verified) before every condition",
    "dtype": "bfloat16", "device": "cpu", "threads": 8, "batch_size": 8,
    "models": {},
}

def save():
    json.dump(results, open(RESULTS_DIR / "results.json", "w"), indent=1)

save()

MLP = ("gate_proj", "up_proj", "down_proj")
CONDS = [("baseline", None, 0.0)] + [(f"{band}_{int(s*100)}", band, s) for s in (0.5, 0.7) for band in ("early", "middle", "late")]

for M in MODELS:
    tm = time.time()
    tok = AutoTokenizer.from_pretrained(M)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    sp = [tok.encode(" " + L, add_special_tokens=False) for L in "ABCD"]
    ns = [tok.encode(L, add_special_tokens=False) for L in "ABCD"]
    if all(len(x) == 1 for x in sp):
        cand_kind, cand = "space-prefixed (' A'..' D')", sp
    else:
        assert all(len(x) == 1 for x in ns), (M, sp, ns)
        cand_kind, cand = "bare ('A'..'D')", ns
    CAND = torch.tensor([c[0] for c in cand])
    model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16).eval()
    assert next(model.parameters()).dtype == torch.bfloat16
    layers = model.model.layers
    N = len(layers)
    l0 = [n for n, _ in layers[0].mlp.named_parameters()]
    assert all(hasattr(layers[0].mlp, k) for k in MLP), l0
    b1, b2 = N // 3, 2 * (N // 3)
    BANDS = {"early": list(range(0, b1)), "middle": list(range(b1, b2)), "late": list(range(b2, N))}
    mlp_w = {(li, k): getattr(layers[li].mlp, k).weight for li in range(N) for k in MLP}
    ORIG = {key: p.detach().clone() for key, p in mlp_w.items()}
    log(f"=== {M}: {N} layers, bands " + ", ".join(f"{k} {v[0]}-{v[-1]}" for k, v in BANDS.items())
        + f"; layer0 mlp params {l0}; choice tokens {cand_kind} {CAND.tolist()}; loaded in {time.time()-tm:.1f}s")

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
        return out

    def restore():
        with torch.no_grad():
            for key, p in mlp_w.items():
                p.copy_(ORIG[key])

    def verify_restored():
        return all(torch.equal(p, ORIG[key]) for key, p in mlp_w.items())

    @torch.no_grad()
    def prune(params, sparsity):
        hist = torch.zeros(1 << 16, dtype=torch.int64)
        total = 0
        for p in params:
            bits = p.detach().abs().view(torch.int16).flatten().to(torch.int64)
            hist += torch.bincount(bits, minlength=1 << 16)
            total += p.numel()
        k = int(round(sparsity * total))
        cum = torch.cumsum(hist, 0)
        t = int(torch.searchsorted(cum, torch.tensor(k, dtype=torch.int64)).item())
        below = int(cum[t - 1].item()) if t > 0 else 0
        need = k - below
        zeroed = 0
        for p in params:
            bits = p.detach().abs().view(torch.int16).to(torch.int64)
            lt = bits < t
            p[lt] = 0
            zeroed += int(lt.sum())
            if need > 0:
                eq_idx = (bits == t).flatten().nonzero().flatten()
                take = min(need, eq_idx.numel())
                if take > 0:
                    p.view(-1)[eq_idx[:take]] = 0
                    need -= take
                    zeroed += take
        return {"target_sparsity": sparsity, "achieved_sparsity": round(zeroed / total, 4),
                "weights_in_band_mlp": int(total), "weights_zeroed": zeroed}

    mres = {"n_layers": N, "bands": {k: [v[0], v[-1]] for k, v in BANDS.items()},
            "mlp_param_names_layer0": l0, "choice_tokens": cand_kind, "choice_token_ids": CAND.tolist(),
            "total_params": sum(p.numel() for p in model.parameters()), "conditions": {}}
    results["models"][M] = mres
    base = None
    for name, band, s in CONDS:
        restore()
        assert verify_restored()
        info = {}
        if band is not None:
            info = prune([mlp_w[(li, k)] for li in BANDS[band] for k in MLP], s)
            info["layers"] = [BANDS[band][0], BANDS[band][-1]]
        t = time.time()
        ev = evaluate()
        dt = time.time() - t
        preds = ev.pop("_predictions")
        if base is None:
            base = ev
        row = {"pruning": info, "eval_seconds": round(dt, 1), "benchmarks": {}}
        parts = []
        for bname in BENCHES:
            e = dict(ev[bname])
            e["delta_accuracy"] = round(e["accuracy"] - base[bname]["accuracy"], 2)
            e["delta_mean_p_correct"] = round(e["mean_p_correct"] - base[bname]["mean_p_correct"], 4)
            row["benchmarks"][bname] = e
            parts.append(f"{bname}: {e['accuracy']:5.1f}% ({e['delta_accuracy']:+5.1f}) p={e['mean_p_correct']:.3f}")
        row["predictions"] = preds
        mres["conditions"][name] = row
        log(f"{M.split('/')[-1]:24s} {name:10s} " + " | ".join(parts) + f" | {dt:.1f}s"
            + (f" | sparsity {info['achieved_sparsity']}" if info else ""))
        save()
    restore()
    mres["model_seconds"] = round(time.time() - tm, 1)
    save()
    del model, mlp_w, ORIG, tok
    gc.collect()
    log(f"=== {M} done in {time.time()-tm:.1f}s")

results["total_seconds"] = round(time.time() - T0, 1)
save()
log(f"ALL DONE in {time.time()-T0:.1f}s")
