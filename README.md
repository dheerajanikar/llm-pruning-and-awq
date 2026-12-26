# LLM pruning and AWQ

This repository records a failed attempt to strip factual memory out of a small LLM while leaving computation intact, plus the quantization follow-ups that came after that result.

The starting hypothesis was that a transformer stores "useless" factual memory in some weights, especially MLP blocks, and stores reusable computation in others. If that split existed, magnitude pruning or mixed-precision quantization could drop the memory weights and keep reasoning. The experiments below did not find that split.

A longer write-up is on Substack: [https://modelsandagents.substack.com](https://modelsandagents.substack.com).

## What was tested

Four experiments, all scored as 4-choice multiple choice. The prompt ends in `Answer:`. The prediction is the argmax over the next-token logits for the four choice letters.

1. **Memory vs computation pruning** on `Qwen/Qwen2.5-1.5B-Instruct`. Custom 96-item set: 48 factual memory questions and 48 computation questions (Python, math, logic). Global MLP vs attention pruning, layer-band MLP pruning, and per-row INT4 / ternary quantization.
2. **Public-benchmark band validation.** 180 items: 60 MMLU History/Geography, 60 MMLU Math/CS/Logic, 60 ARC-Challenge. Same early / middle / late MLP pruning on three models: `Qwen/Qwen2.5-1.5B-Instruct`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`, `allenai/OLMo-2-0425-1B-Instruct`.
3. **Mixed-precision RTN sweep** on Qwen2.5-1.5B-Instruct. Uniform INT8/4/3/2 vs coarse layer-band bit allocations, group size 128. The committed main sweep is the FP32 rerun. An earlier BF16 CPU sweep is kept because BF16 CPU eval was nondeterministic.
4. **AWQ reproduction** (Lin et al., MLSys 2024), scaling only, pure PyTorch, FP32, calibrated on 32 x 128 = 4,096 WikiText-2 train tokens.

Layer bands split each model into three contiguous groups. Qwen2.5-1.5B has 28 layers: early 0-8, middle 9-17, late 18-27.

## Results

Every number below is taken from the committed `results/*.json` files.

### 1. Custom memory vs computation set (Qwen2.5-1.5B, BF16 CPU)

Baseline: memory 87.5% (42/48), computation 79.17% (38/48). Mean probability on the correct letter: memory 0.8746, computation 0.7437.

The model has 1,543,714,304 parameters. MLP linear weights are 1,156,055,040 (74.89%). Attention linear weights are 154,140,672 (9.99%). MLP / attention ratio is 7.5.

| Condition | Memory acc | Comp acc | Memory p | Comp p | dMem acc | dComp acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 87.5 | 79.17 | 0.8746 | 0.7437 | 0.0 | 0.0 |
| prune MLP 20% | 93.75 | 77.08 | 0.9133 | 0.7172 | 6.25 | -2.09 |
| prune MLP 35% | 79.17 | 62.5 | 0.7700 | 0.5740 | -8.33 | -16.67 |
| prune MLP 50% | 50.0 | 35.42 | 0.4906 | 0.3499 | -37.5 | -43.75 |
| prune MLP 60% | 25.0 | 25.0 | 0.2522 | 0.2206 | -62.5 | -54.17 |
| prune attention 20% | 87.5 | 79.17 | 0.8550 | 0.7343 | 0.0 | 0.0 |
| prune attention 35% | 83.33 | 60.42 | 0.8339 | 0.5679 | -4.17 | -18.75 |
| prune attention 50% | 56.25 | 33.33 | 0.4491 | 0.2730 | -31.25 | -45.84 |
| prune attention 60% | 20.83 | 25.0 | 0.2570 | 0.2419 | -66.67 | -54.17 |
| prune MLP early 50% | 50.0 | 39.58 | 0.5070 | 0.4262 | -37.5 | -39.59 |
| prune MLP middle 50% | 85.42 | 58.33 | 0.8156 | 0.5363 | -2.08 | -20.84 |
| prune MLP late 50% | 87.5 | 77.08 | 0.8579 | 0.7311 | 0.0 | -2.09 |
| prune MLP early 70% | 20.83 | 25.0 | 0.2492 | 0.2487 | -66.67 | -54.17 |
| prune MLP middle 70% | 77.08 | 31.25 | 0.6755 | 0.2858 | -10.42 | -47.92 |
| prune MLP late 70% | 87.5 | 66.67 | 0.8487 | 0.6499 | 0.0 | -12.5 |
| INT4 MLP | 77.08 | 47.92 | 0.7641 | 0.4755 | -10.42 | -31.25 |
| INT4 attention | 83.33 | 72.92 | 0.8272 | 0.6789 | -4.17 | -6.25 |
| INT4 both | 75.0 | 37.5 | 0.6893 | 0.3753 | -12.5 | -41.67 |
| ternary MLP | 25.0 | 25.0 | 0.2400 | 0.2517 | -62.5 | -54.17 |
| ternary attention | 25.0 | 16.67 | 0.2773 | 0.1731 | -62.5 | -62.5 |
| ternary both | 25.0 | 25.0 | 0.2536 | 0.2523 | -62.5 | -54.17 |

On this custom set, middle-MLP 50% pruning looked like a split: memory fell 2.08 points, computation fell 20.84 points. Late-MLP 50% pruning was almost free (memory 0.0, computation -2.09). That pattern is what motivated the public-benchmark check.

The evaluated items are in `experiments/01_memory_vs_reasoning/benchmark.json`. Re-running `build_benchmark.py` writes a different 96-item file than the one used for these scores: 4 memory items differ in category, question text, or choices. Use the committed JSON to match the table.

### 2. Public 180-item band validation (BF16 CPU)

Selection is deterministic. Each MMLU track keeps the 20 shortest formatted prompts in each of 3 subjects. ARC-Challenge keeps the 60 shortest of 100 sampled items. Seed 42.

**Qwen/Qwen2.5-1.5B-Instruct** (28 layers)

| Condition | MMLU memory | MMLU computation | ARC-Challenge |
| --- | ---: | ---: | ---: |
| baseline | 81.67 (49/60) | 56.67 (34/60) | 70.0 (42/60) |
| early 50% | 61.67 (-20.0) | 33.33 (-23.34) | 56.67 (-13.33) |
| middle 50% | 73.33 (-8.34) | 48.33 (-8.34) | 63.33 (-6.67) |
| late 50% | 75.00 (-6.67) | 48.33 (-8.34) | 65.00 (-5.00) |
| early 70% | 16.67 (-65.0) | 23.33 (-33.34) | 25.00 (-45.0) |
| middle 70% | 61.67 (-20.0) | 45.00 (-11.67) | 50.00 (-20.0) |
| late 70% | 76.67 (-5.0) | 41.67 (-15.0) | 61.67 (-8.33) |

On Qwen, middle 50% pruning dropped MMLU memory and MMLU computation by the same 8.34 points. The custom-set split did not appear.

**HuggingFaceTB/SmolLM2-1.7B-Instruct** (24 layers)

| Condition | MMLU memory | MMLU computation | ARC-Challenge |
| --- | ---: | ---: | ---: |
| baseline | 68.33 (41/60) | 33.33 (20/60) | 63.33 (38/60) |
| early 50% | 61.67 (-6.66) | 33.33 (0.0) | 53.33 (-10.0) |
| middle 50% | 31.67 (-36.66) | 26.67 (-6.66) | 41.67 (-21.66) |
| late 50% | 58.33 (-10.0) | 33.33 (0.0) | 58.33 (-5.0) |
| early 70% | 25.00 (-43.33) | 28.33 (-5.0) | 23.33 (-40.0) |
| middle 70% | 21.67 (-46.66) | 21.67 (-11.66) | 31.67 (-31.66) |
| late 70% | 56.67 (-11.66) | 35.00 (+1.67) | 50.00 (-13.33) |

**allenai/OLMo-2-0425-1B-Instruct** (16 layers)

| Condition | MMLU memory | MMLU computation | ARC-Challenge |
| --- | ---: | ---: | ---: |
| baseline | 51.67 (31/60) | 28.33 (17/60) | 43.33 (26/60) |
| early 50% | 48.33 (-3.34) | 18.33 (-10.0) | 50.00 (+6.67) |
| middle 50% | 35.00 (-16.67) | 21.67 (-6.66) | 36.67 (-6.66) |
| late 50% | 51.67 (0.0) | 31.67 (+3.34) | 53.33 (+10.0) |
| early 70% | 26.67 (-25.0) | 18.33 (-10.0) | 28.33 (-15.0) |
| middle 70% | 26.67 (-25.0) | 21.67 (-6.66) | 26.67 (-16.66) |
| late 70% | 45.00 (-6.67) | 26.67 (-1.66) | 41.67 (-1.66) |

Late-layer MLP pruning is the least damaging of the three bands on all three models. Middle-layer pruning is not a clean "computation only" cut on these public items.

### 3. Mixed-precision RTN (Qwen2.5-1.5B, FP32 eval of BF16 weights)

Packed size counts quantized weights at the assigned bit width, an FP16 scale per 128-weight group, an FP16 zero-point for asymmetric INT2, and BF16 for embeddings, norms, and biases. MB = bytes / 1e6.

FP32 baseline: 81.67 / 56.67 / 71.67, overall average 70.00, 126/180 correct. The earlier BF16 validation baseline was 49/34/42. 177/180 predictions match.

| Condition | Size MB | Avg bpw | Overall acc | Delta | Correct | Memory | Comp | ARC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 baseline | 3087.4 | 16.000 | 70.00 | 0.00 | 126 | 81.67 | 56.67 | 71.67 |
| uniform INT8 | 1797.7 | 9.316 | 70.00 | 0.00 | 126 | 81.67 | 56.67 | 71.67 |
| uniform INT4 | 1142.6 | 5.921 | 60.56 | -9.44 | 109 | 75.00 | 45.00 | 61.67 |
| uniform INT3 | 978.8 | 5.073 | 27.22 | -42.78 | 49 | 21.67 | 28.33 | 31.67 |
| uniform INT2 | 835.5 | 4.330 | 28.89 | -41.11 | 52 | 20.00 | 33.33 | 33.33 |
| late2 / mid4 / early4 / attn8 | 1122.9 | 5.819 | 47.22 | -22.78 | 85 | 65.00 | 26.67 | 50.00 |
| late2 / mid3 / early4 / attn8 | 1076.5 | 5.579 | 28.33 | -41.67 | 51 | 35.00 | 26.67 | 23.33 |
| late2 / mid2 / early4 / attn8 | 1035.8 | 5.368 | 25.00 | -45.00 | 45 | 21.67 | 26.67 | 26.67 |
| reversed early2 / mid3 / late4 / attn8 | 1086.1 | 5.629 | 23.89 | -46.11 | 43 | 21.67 | 21.67 | 28.33 |

The most aggressive mixed plan that still keeps early MLP and attention relatively wide, `late2 / mid4 / early4 / attn8`, scores 47.22. Uniform INT4 scores 60.56 at a similar size (1122.9 MB vs 1142.6 MB). Coarse band allocation lost to uniform INT4.

Relative weight MSE is about 0.085 at uniform INT3 (attn 0.085217, early 0.081204, middle 0.085628, late 0.084238) and about 0.28 at uniform INT2 (attn 0.282309, early 0.267664, middle 0.280125, late 0.277207). Any large block at 3 or 2 bits falls near chance.

#### BF16 CPU nondeterminism

The first mixed-precision sweep ran in BF16 on CPU. Four repeated BF16 baseline evals scored 123, 126, 124, and 124 correct of 180, with up to 8 of 180 predictions changing between identical runs (max choice-prob change 0.45). FP32 inference of the same BF16 weight values was bit-exact across repeats, so the reported sweep was rerun in FP32.

The single BF16 sweep is in `experiments/03_mixed_precision/results/results_bf16_single_run.json`. Its baseline is 80.00 / 56.67 / 71.67, overall 69.45, 125/180. Uniform INT4 is 60.56 overall in both the BF16 file and the FP32 file, with different per-track counts (BF16: 73.33 / 46.67 / 61.67; FP32: 75.00 / 45.00 / 61.67).

### 4. AWQ scaling-only reproduction (Qwen2.5-1.5B, FP32)

Group-128 asymmetric quantization. Per-linear alpha grid `{0.0, 0.1, ..., 1.0}`. Calibration: WikiText-2 train, 4,096 tokens. Verbatim benchmark questions in the calibration text: 0.

This is a scaling-only reproduction. It searches each Linear on its own output MSE, scales `o_proj`, uses 11 alpha values, skips auto-clip, and uses a smaller calibration set than official llm-awq.

| Condition | Overall acc | Delta | Correct | Memory | Comp | ARC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 baseline | 70.00 | 0.00 | 126 | 81.67 | 56.67 | 71.67 |
| RTN asym INT4 | 65.56 | -4.44 | 118 | 71.67 | 55.00 | 70.00 |
| AWQ asym INT4 | 66.11 | -3.89 | 119 | 78.33 | 56.67 | 63.33 |
| RTN asym INT3 | 32.22 | -37.78 | 58 | 31.67 | 28.33 | 36.67 |
| keep top 1% salient channels at INT3 | 47.22 | -22.78 | 85 | 55.00 | 30.00 | 56.67 |
| keep random 1% channels at INT3 | 30.56 | -39.44 | 55 | 26.67 | 26.67 | 38.33 |
| AWQ asym INT3 | 42.78 | -27.22 | 77 | 53.33 | 26.67 | 48.33 |

AWQ INT3 is 42.78 vs RTN INT3 32.22, a gain of 10.56 points. At INT4 the gain is small: 66.11 vs 65.56.

Calibration stats over 196 linears: mean alpha 0.370 at INT4 and 0.378 at INT3. Top-1% activation / median ratio: mean 9.90, median 9.36. AWQ reduces calibration output MSE vs RTN by 64.09% at INT4 and 69.12% at INT3.

The 1% salient-channel oracle at INT3 scores 47.22. Random 1% scores 30.56. Activation-salient channels matter; a coarse layer band is the wrong unit.

## Takeaways

- Late-layer MLPs are the most expendable band on all three public-benchmark models. Early-layer MLP pruning is the most damaging on Qwen. On SmolLM2 and OLMo, middle or early pruning does more damage than late pruning.
- The custom 96-item set showed a middle-MLP computation drop with little memory drop. The 180-item public check did not reproduce that split. On Qwen, middle 50% pruning moved MMLU memory and MMLU computation by the same 8.34 points.
- BF16 CPU evaluation was nondeterministic on this machine. The mixed-precision numbers that should be cited are the FP32 rerun.
- Coarse layer-band mixed precision failed. Putting late MLPs at INT2 and middle MLPs at INT4 scored 47.22, below uniform INT4 at 60.56.
- Uniform RTN collapses at INT3 (27.22 overall on the FP32 mixed-precision sweep; 32.22 on the AWQ RTN baseline, which uses asymmetric INT3). AWQ per-channel activation-aware scaling recovered 10.56 points at INT3 (42.78 vs 32.22).

The original hope was a cheap memory-vs-computation carve-out. The public benchmarks do not support that carve-out. The useful compression lever in these runs is activation-aware per-channel scaling, the AWQ idea, applied at the channel level.

## Repository structure

```
.
├── LICENSE
├── README.md
├── requirements.txt
├── .gitignore
└── experiments/
    ├── 01_memory_vs_reasoning/
    │   ├── build_benchmark.py
    │   ├── benchmark.json
    │   ├── run_experiment.py
    │   └── results/results.json
    ├── 02_mlp_band_validation/
    │   ├── build_benchmarks.py
    │   ├── benchmarks.json
    │   ├── run_validation.py
    │   └── results/results.json
    ├── 03_mixed_precision/
    │   ├── run_mixed.py
    │   ├── run_mixed_fp32.py
    │   └── results/
    │       ├── results.json
    │       └── results_bf16_single_run.json
    └── 04_awq_repro/
        ├── run_awq.py
        └── results/results.json
```

Scripts resolve paths from `__file__`, so they can be launched from the repo root or from the experiment directory. Re-running a script overwrites that experiment's `results/` JSON.

Committed result files still contain the original run metadata, including `"source": "/workspace/mlp-band-validation/benchmarks.json"` in the mixed-precision and AWQ JSON. That string is historical. The scripts now read `experiments/02_mlp_band_validation/benchmarks.json`.

## Reproduction

```bash
pip install -r requirements.txt
```

Experiment 01. The reported scores use the committed `benchmark.json`.

```bash
python3 experiments/01_memory_vs_reasoning/run_experiment.py
```

Optional rebuild of the custom set (this does not recreate the evaluated JSON; see the note in Results):

```bash
python3 experiments/01_memory_vs_reasoning/build_benchmark.py
```

Experiment 02. `benchmarks.json` is committed. Rebuilding it needs network access to Hugging Face datasets.

```bash
python3 experiments/02_mlp_band_validation/build_benchmarks.py
python3 experiments/02_mlp_band_validation/run_validation.py
```

`run_validation.py` sets `HF_HUB_OFFLINE=1`. Cache the three models first, or unset that variable before the run if you want the script to download them.

Experiment 03. Depends on experiment 02 benchmarks and results.

```bash
python3 experiments/03_mixed_precision/run_mixed_fp32.py
python3 experiments/03_mixed_precision/run_mixed.py
```

`run_mixed_fp32.py` writes `results/results.json`. `run_mixed.py` writes `results/results_bf16_single_run.json`. Both set `HF_HUB_OFFLINE=1`.

Experiment 04. Depends on experiment 02. Downloads WikiText-2 for calibration.

```bash
python3 experiments/04_awq_repro/run_awq.py
```

The AWQ script writes temporary `orig_linears.pt` and `weights_*/` directories next to the script. Those files are gitignored.

## Hardware and reproducibility

The recorded runs used an 8-core CPU and 8 PyTorch threads. No GPU was required.

Dtype is recorded per experiment:

- Experiment 01: BF16
- Experiment 02: BF16
- Experiment 03 main sweep: FP32 inference of BF16 weight values
- Experiment 03 earlier sweep: BF16
- Experiment 04: FP32 (BF16 checkpoint cast to FP32)

Experiment 01 used `torch 2.16.0+cpu`. Later result files do not record a torch version.

Scoring is a single forward pass, not generation. Small models and 60 to 180 items keep CPU eval practical, and they also keep the absolute accuracies noisy. Treat a few-point move as a weak signal.

## License

MIT. See [LICENSE](LICENSE).
