---
name: cross-model-key-transfer
description: >-
  Replicate and evaluate cross-model factual key transfer ("Plato's Key") using
  closed-form semi-orthogonal Procrustes alignment plus global scaling under
  strict single-GPU VRAM constraints (<=6 GB). Use when transferring latent
  subject keys between two frozen causal LMs, sweeping layer pairs, auditing
  transfer against self-swap and controls, or running CounterFact swap probes.
---

# Cross-Model Key Transfer (`Plato's Key`)

Runs sequential single-model extraction, closed-form semi-orthogonal alignment + global scale (`R = U V^T`, `s = ||Z_B||_F / ||Z_A||_F`), forward-hook latent injection at the last subject token, and controlled swap evaluation with copy-prone filtering and fact-clustered bootstrap CIs. All model weights, caches, and outputs stay on `D:\` via [config.json](./config.json) (and CounterFact auto-downloads into `<work_dir>/data/counterfact.json` if missing).

## Workflow

1. **Configure paths and run settings** in [config.json](./config.json) (defaults to full CounterFact, `layers 2-12`, `min_joint_recall_frac=0.05`, `seed=42`, and `D:\` HF/Torch/pip caches).
2. **Load non-final-subject facts** via [dataset.py](./scripts/dataset.py) (downloads CounterFact from `https://rome.baulab.info/data/dsets/counterfact.json` if absent; enforces `{}` not at end of prompt; preserves CounterFact order for full runs; splits `60/20/20` strictly by unique subject).
3. **Run sequential joint recall filter** via [recall.py](./scripts/recall.py) (loads donor -> releases VRAM -> loads recipient; keeps relations meeting `--min-joint-recall`).
4. **Extract and cache keys in one pass per model** via [extract_keys.py](./scripts/extract_keys.py) (uses tokenizer `offset_mapping` + left-padding adjustment; handles bare-Tensor and tuple decoder outputs in `transformers 5.x`).
5. **Sweep `(l_A, l_B)` on validation & evaluate test swaps** via [fit_map.py](./scripts/fit_map.py) and [evaluate_swap.py](./scripts/evaluate_swap.py) (`no_swap`, `transfer`, `self_swap`, `random_orth`, `shuffled_pair`, `mean_key_mu_b`).
6. **Verify hook integrity** via [sanity_checks.py](./scripts/sanity_checks.py): `(a)` self-injection `max_abs_logit_diff == 0.0`, `(b)` single-token patch isolation, `(c)` 10 decoded subject offset spans.

See [math_and_method.md](./references/math_and_method.md) and [layer_depth_profile.md](./references/layer_depth_profile.md) for equations and layer-depth sweeps.

## Commands

### Full CounterFact run (default [config.json](./config.json), seed `42`)

From a clean working folder using a Python environment with CUDA `torch`, `transformers`, `accelerate`, `scipy`, `numpy`, and `tqdm`:

```powershell
mkdir D:\key_transfer_run
cd D:\key_transfer_run
python -B C:\Users\krish\.agents\skills\cross-model-key-transfer\scripts\run_transfer.py --tag full_seed42
```

- Automatically downloads CounterFact into `.\data\counterfact.json` if absent, caches HF weights in `D:\hf_cache`, caches `.npy` hidden states in `.\cache\full_seed42\`, and writes metrics to `.\results\full_seed42\results.json`.
- Add `--offline` when HF weights are already cached in `D:\hf_cache`, or `--fit-b-deviation` to also run Fit B (all train subjects without recall filtering).

### Fast smoke test (300-fact pilot)

Note: the 300-fact quickstart is an end-to-end smoke test (`0/4` transfer expected because only ~`28` jointly recalled training facts remain, which is underdetermined for an `896 -> 1536` map).

```powershell
python -B C:\Users\krish\.agents\skills\cross-model-key-transfer\scripts\run_transfer.py --target-facts 300 --min-joint-recall 0.0 --batch-size 16 --tag pilot_300
```

## Expected Outputs

Under `--work-dir` (`.` by default):
- `data/counterfact.json`: downloaded automatically when absent.
- `cache/<tag>/<model_slug>_L<layer>.npy`: cached float32 `(N, d)` last-subject keys + `_meta.npy`.
- `results/<tag>/results.json`: recall stats, chosen `(l_A, l_B)`, sanity checks `(a)(b)(c)`, pre- and post-exclusion pooled & macro bootstrap metrics, and per-relation controls.
- `stdout`: dataset counts, recall summary, `(a)(b)(c)` sanity results, controls, and headline vs. secondary accuracy lines.

## Verified results

- **Validated on**: only `Qwen/Qwen2.5-0.5B -> Qwen/Qwen2.5-1.5B` (300-fact quickstart is a smoke test only, `0/4` transfer expected).
- **Setup**: Full CounterFact `21,919` records -> `12` relations `>=5%` joint recall (`1,679` jointly recalled facts: `998 train / 351 val / 330 test`), `layers 2-12`, seed `42`. Fit A selects **`(l_A=5, l_B=9)`** (`s=6.5751`). CIs are 1,000-resample fact-clustered 95% intervals; macro averages cover relations with `>=100` pairs (`7` post-exclusion, `8` pre-exclusion).
- **Scope note**: Post-exclusion numbers below are from **seed `42` only**; the copy-prone exclusion rule (`answer.strip().lower() in subject.lower()`) was defined **post-hoc after observing `P176`/`P178` failures** (fixed before the final self-contained run). The **8-seed spread (`42–49`) is pre-exclusion**.

- **Headline (Macro, post-exclusion of copy-prone test facts, seed `42` only, `7` relations `>=100` pairs, `N=3,545` pairs):**
  - **Fit A Transfer: `37.64%` (`95% CI [34.19%, 40.88%]`)** | Self-Swap: `43.81% [40.14%, 47.49%]` | **Headline Macro Retention: `85.9%`** (`37.64 / 43.81`) | Random Orth: `2.25% [1.25%, 3.45%]` | Shuffled Pair: `4.43% [3.26%, 5.76%]` | Mean Key (`mu_B`): `2.56% [1.05%, 4.41%]` | No-Swap: `0.00%`
  - Fit B *(deviation, all 4,858 train subjects, `(11, 7)`)* Transfer: `36.63% [33.44%, 40.00%]` | Self-Swap: `44.00% [40.67%, 47.41%]`
- **Pooled post-exclusion (seed `42` only, `3,545` pairs):**
  - Fit A Transfer: **`43.92%` (`1,557/3,545`, `[39.99%, 47.64%]`)** | Self-Swap: `45.75%` (`1,622/3,545`, `[41.67%, 49.79%]`, pooled retention `96.0%`) | Random Orth: `2.17%` | Shuffled Pair: `3.98%` | Mean Key: `2.34%` | No-Swap: `0.00%`
  - Fit B *(deviation)* Transfer: `42.17%` (`1,495/3,545`, `[38.10%, 46.16%]`) | `diff(A-B) = +1.75% [-0.41%, +3.71%]` pooled, `+1.01% [-0.72%, +2.77%]` macro
- **Secondary row (Pre-exclusion unfiltered, seed `42`, `6,023` pairs):**
  - Fit A Transfer: `30.67%` (`1,847/6,023`, `[27.39%, 33.81%]`) *(macro `>=100`: `31.89% [29.28%, 34.47%]`)* | Self-Swap: `34.72%` (`2,091/6,023`, pooled retention `88.3%`) | Random Orth: `1.74%` | Shuffled Pair: `2.59%` | Mean Key: `1.66%` | No-Swap: `0.00%`
  - Fit B *(deviation)* Transfer: `29.92%` (`1,802/6,023`, `[26.53%, 33.00%]`) *(macro `>=100`: `30.83% [28.46%, 33.48%]`)*
- **Pre-exclusion 8-seed spread (`42–49`, Fit A, `layers 2-12` val sweep):**
  - Seeds `42..49`: `30.67%` (`42`, `(5,9)`), `30.79%` (`43`, `(5,10)`), `30.68%` (`44`, `(8,7)`), `28.10%` (`45`, `(5,12)`), `31.75%` (`46`, `(5,12)`), `26.54%` (`47`, `(5,10)`), `34.34%` (`48`, `(5,12)`), `32.07%` (`49`, `(5,12)`)
  - Summary: **`mean = 30.62%`**, **`sample std = 2.40%`** (`pop std = 2.24%`), **`range = [26.54%, 34.34%]`**

Detailed `P30`/`P178` tables and the `layers 2-18` depth curve are in [pitfalls_and_diagnostics.md](./references/pitfalls_and_diagnostics.md) and [layer_depth_profile.md](./references/layer_depth_profile.md).

## Gotchas

- **Near-tie validation layer selection & `bfloat16` batching sensitivity**: Validation accuracy is a near-tie among `(5, 9)` (`34.47%`), `(5, 7)` (`34.34%`), and the `(5, 9)`-variant (`34.16%`). Changing extraction order from `train_all + val + test` to `train_rec + val + test` altered left-padding batch grouping (`batch_size=32`), causing a `0.15%` `bfloat16` L5 norm shift that flipped `(5, 9)` -> `(5, 7)`. Fix the extraction order (`train_all + val + test`, as configured in [run_transfer.py](./scripts/run_transfer.py)) and report test results for the top 3 validation layer pairs.
- **Copy-prone answers skew aggregate scores**: `92` test facts across kept relations contain their answer substring inside `subject` (`answer.strip().lower() in subject.lower()`, defined post-hoc after inspecting `P176`/`P178`). Excluding pairs where either `i` or `j` is copy-prone removes `2,478/6,023` pairs and lifts Fit A pooled transfer from `30.67%` to `43.92%` (`96.0%` pooled retention; `85.9%` headline macro retention).
- **`P176` / `P178` lexical-copy problem**: In `P176` (manufacturer), `51/59` test facts (`1,180 -> 16` pairs) and `9/10` inspected prompts contain the gold brand at the start of `subject` (e.g., `"Fiat Idea" -> "Fiat"`). In `P178` (creator), `34/64` test facts (`1,280 -> 241` pairs) are copy-prone; excluding them lifts `P178` self-swap (`36.8% -> 44.4%` Fit A, `40.2% -> 46.5%` Fit B) while transfer stays `24.0% -> 25.3%`. *Hypothesis*: overwriting only the last subject token leaves earlier brand tokens visible in context, so recipient self-attention reads unmodified prefix tokens or conflicts with the injected entity.
- **`P30` low-cardinality shuffled control**: Fit A on `P30` (continent) gives `20.4%` pre-exclusion (`21.8%` post) under shuffled pairing vs. `34.5%` (`35.2%` post) transfer, whereas Fit B shuffled drops to `7.0%` (`7.8%` post). *Hypothesis*: `P30` has only ~6–7 continent answers, and global scaling of centered vectors preserves class-centroid magnitude so a random orthogonal rotation over `N=998` train samples still lands in a frequent-continent direction; Fit B's `4.9x` larger training matrix averages out spurious alignment.
- **Noisy small relations & zero-pair relations**: `P140` (`10` test facts) and `P641` (`2` test facts) yield `0` different-answer test pairs; `P1303` (`8` pairs) has `50.0%` `mu_B` / `62.5%` shuffled noise; `P36` has only `6` pairs (`0%` transfer). Always filter macro averages to relations with `>= 100` pairs (`min_rel_pairs_macro: 100`).
- **Seed variance**: Seeds `42–44` happened to cluster tightly (`30.67%`, `30.79%`, `30.68%`), even with independent splits (`67–75` shared test IDs). Across `8` seeds (`42–49`, off-diagonal test overlaps `57–79`), Fit A varies with `sample std = 2.40%` (`26.54%–34.34%`). Report multi-seed runs or fact-clustered bootstrap CIs rather than single splits.
- **`transformers 5.x` decoder hooks & padding**: Decoder layers return a bare `torch.Tensor` rather than a tuple when `use_cache=False`, and batched extraction requires left-padding index `(seq_len - unpadded_len) + last_subj_pos`.
