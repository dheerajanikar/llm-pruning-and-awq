
import json, random
from pathlib import Path
from datasets import load_dataset

HERE = Path(__file__).resolve().parent
random.seed(42)
out = {"seed": 42, "items": []}
def add_mmlu(track, subjects, per):
    for s in subjects:
        ds = load_dataset("cais/mmlu", s, split="test")
        idx = list(range(len(ds)))
        random.shuffle(idx)
        picked = []
        for i in idx:
            r = ds[i]
            if len(r["choices"]) != 4: continue
            picked.append(r)
            if len(picked) == per: break
        assert len(picked) == per, (s, len(picked))
        for r in picked:
            out["items"].append({"benchmark": track, "subject": s, "question": r["question"],
                "choices": {L: c for L, c in zip("ABCD", r["choices"])}, "answer": "ABCD"[r["answer"]]})
        print(s, len(ds), "picked", len(picked))
# 100 balanced across 3 subjects: 34, 33, 33
add_mmlu("mmlu_memory", ["high_school_world_history", "high_school_us_history", "high_school_geography"], 0) if False else None
def add_mmlu_counts(track, pairs):
    for s, per in pairs:
        ds = load_dataset("cais/mmlu", s, split="test")
        idx = list(range(len(ds)))
        random.shuffle(idx)
        picked = [ds[i] for i in idx if len(ds[i]["choices"]) == 4][:per]
        assert len(picked) == per
        for r in picked:
            out["items"].append({"benchmark": track, "subject": s, "question": r["question"],
                "choices": {L: c for L, c in zip("ABCD", r["choices"])}, "answer": "ABCD"[r["answer"]]})
        print(track, s, "test size", len(ds), "picked", len(picked))
add_mmlu_counts("mmlu_memory", [("high_school_world_history", 34), ("high_school_us_history", 33), ("high_school_geography", 33)])
add_mmlu_counts("mmlu_computation", [("high_school_mathematics", 34), ("college_computer_science", 33), ("formal_logic", 33)])
ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
idx = list(range(len(ds))); random.shuffle(idx)
n = 0; skipped = 0
for i in idx:
    r = ds[i]
    labels = list(r["choices"]["label"]); texts = list(r["choices"]["text"])
    if len(labels) != 4: skipped += 1; continue
    if labels == ["1","2","3","4"]: labels = ["A","B","C","D"]
    if labels != ["A","B","C","D"]: skipped += 1; continue
    if r["answerKey"] not in "ABCD" or len(r["answerKey"]) != 1: skipped += 1; continue
    out["items"].append({"benchmark": "arc_challenge", "subject": "ARC-Challenge", "id": r["id"], "question": r["question"],
        "choices": dict(zip(labels, texts)), "answer": r["answerKey"]})
    n += 1
    if n == 100: break
print("arc", len(ds), "picked", n, "skipped", skipped)
from collections import Counter
print(Counter(it["benchmark"] for it in out["items"]))
for b in ["mmlu_memory","mmlu_computation","arc_challenge"]:
    print(b, Counter(it["answer"] for it in out["items"] if it["benchmark"]==b))
json.dump(out, open(HERE / "benchmarks.json","w"), indent=1, ensure_ascii=False)
