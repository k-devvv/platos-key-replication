# Plato's Key Replication & Cross-Model Key Transfer Skill

Closed-form semi-orthogonal Procrustes rotation + global Frobenius scale for transferring factual subject keys between frozen LLMs under strict **6 GB VRAM** constraints (validated on `Qwen/Qwen2.5-0.5B` → `Qwen/Qwen2.5-1.5B` on CounterFact).

## Verdict & What We Did

**Verdict: Replicated — a single closed-form linear rotation + global scale transfers factual keys across unequal-width frozen models (`85.9%` headline macro retention of the recipient's self-swap ceiling, `96.0%` pooled retention on non-copy-prone facts), with important dataset and split-variance caveats.**

### What We Did & How We Concluded

1. **Filtered all of CounterFact (`21,919` facts) for joint recall:** Tested `Qwen/Qwen2.5-0.5B` (donor) and `Qwen/Qwen2.5-1.5B` (recipient) sequentially on 6 GB VRAM. Dropped `22` relations below `5%` joint recall, keeping `12` relations (`1,679` jointly recalled facts split `60/20/20` strictly by unique subject: `998 train / 351 val / 330 test`).
2. **Verified hook isolation before measuring transfer:** Confirmed same-subject self-injection produces `0.0` max abs logit diff, the forward hook modifies **exactly 1 token position** (the last subject token via tokenizer `offset_mapping`), and decoded spans match the target subjects.
3. **Swept layers (`2–12`, extended to `2–18`) & fit closed-form Procrustes:** Fit A (`N=998`) selected `(l_A=5, l_B=9)` (`s=6.5751`). On the unfiltered test set (`6,023` pairs, seed `42`), transfer reached **`30.67%`** vs. `34.72%` self-swap (`88.3%` retention). Extending to **8 seeds (`42–49`)** showed real split variance (`mean = 30.62%`, `sample std = 2.40%`, `range = 26.54%–34.34%`).
4. **Ruled out lexical & prior shortcuts via controls:** `0/6,023` test pairs shared the same first answer token; no-swap scored `0.00%`, while random-orthogonal (`1.74%`), shuffled-pairing (`2.59%`), and train-mean key $\mu_B$ (`1.66%`) stayed near zero.
5. **Diagnosed `P176`/`P178` failures & re-evaluated post-exclusion:** Inspecting prompts revealed `92` test facts embed the answer inside the subject string (e.g., `"Fiat Idea" → "Fiat"`; `51/59` in `P176`, `34/64` in `P178`). *Hypothesis:* single-token patching leaves earlier brand tokens readable in context. Excluding copy-prone pairs (`3,545` remaining, seed `42`) and macro-averaging over `7` relations with `>=100` pairs yielded **`37.64%` headline macro transfer** (`95% CI [34.19%, 40.88%]`, **`85.9%`** of `43.81%` self-swap) and **`43.92%` pooled transfer** (`96.0%` of `45.75%` self-swap).
6. **Tested recall-free alignment (`Fit B`):** Fitting on all `4,858` train subjects regardless of recall (`36.63%` macro / `42.17%` pooled post-exclusion) matched `Fit A` within bootstrap uncertainty (`diff A−B = +1.01%`, `CI [-0.72%, +2.77%]`).

> **Scope limit:** Validated **only** on `Qwen/Qwen2.5-0.5B → Qwen/Qwen2.5-1.5B` (same family/tokenizer, different hidden dimensions `896 → 1536`). Cross-family transfer was not tested.

![Plato's Key Cross-Model Factual Key Transfer Overview](assets/platos_key_overview.png)

---

## How It Works

```mermaid
flowchart LR
    A["1. Donor Model (Qwen2.5-0.5B)<br/>Extract last subject token at Layer 5<br/>(d = 896) -> unload VRAM"] --> B["2. Closed-Form Map (Fit A)<br/>Center & thin SVD: R = U V^T<br/>Scale s = 6.5751 (<1s CPU)"]
    B --> C["3. Recipient Model (Qwen2.5-1.5B)<br/>Forward hook patches 1 token at Layer 9<br/>(d = 1536) -> predicts Donor answer"]
```

1. **Sequential Key Extraction (≤6 GB VRAM):** Load only the Donor (`Qwen/Qwen2.5-0.5B`), extract the hidden state at the **last subject token** (located via tokenizer `offset_mapping`), cache `.npy` vectors to disk, and free VRAM before loading the Recipient (`Qwen/Qwen2.5-1.5B`).
2. **Closed-Form Procrustes Alignment:** On `N = 998` jointly recalled training facts (`60/20/20` split by unique subject), center both key matrices, compute semi-orthogonal rotation $R = U V^\top$ from thin SVD of $\tilde{Z}_B^\top \tilde{Z}_A$, and scale globally by $s = \|\tilde{Z}_B\|_F / \|\tilde{Z}_A\|_F = 6.5751$:

$$\hat{z}_B = \mu_B + s \cdot R(z_A - \mu_A)$$

3. **Single-Token Latent Swap:** Run the Recipient on a different subject's prompt of the same relation, overwrite **only** its last subject token at $\ell_B = 9$ with $\hat{z}_B$, and score whether top-1 next-token matches the Donor's gold answer.

---

## Verified Results (`Qwen/Qwen2.5-0.5B` → `Qwen/Qwen2.5-1.5B`)

*Scope: CounterFact (`21,919` facts → `12` relations `≥5%` joint recall; `1,679` jointly recalled facts). Post-hoc copy-prone exclusion (`answer not in subject`) is reported on **seed 42**; the **8-seed** variance (`42–49`) is pre-exclusion. CIs are 1,000-resample fact-clustered 95% intervals.*

| Evaluation Set | Transfer | Self-Swap Ceiling | Retention | Controls (`Rand` / `Shuf` / `μ_B` / `NoSwap`) |
| :--- | :---: | :---: | :---: | :---: |
| **Headline: Macro Post-Exclusion** (`7` rels `≥100` pairs, `N=3,545`) | **37.64%** `[34.19, 40.88]` | `43.81%` `[40.14, 47.49]` | **85.9%** | `2.25%` / `4.43%` / `2.56%` / `0.00%` |
| **Pooled Post-Exclusion** (`N=3,545`) | **43.92%** (`1,557/3,545`) | `45.75%` (`1,622/3,545`) | **96.0%** | `2.17%` / `3.98%` / `2.34%` / `0.00%` |
| **Pre-Exclusion Pooled** (`N=6,023`, seed 42) | `30.67%` (`1,847/6,023`) | `34.72%` (`2,091/6,023`) | `88.3%` | `1.74%` / `2.59%` / `1.66%` / `0.00%` |
| **8-Seed Pre-Exclusion** (`42–49`, Fit A) | **mean 30.62%** (`std 2.40%`) | `33.94%–39.51%` | — | range `[26.54%, 34.34%]` |

### Key Findings & Caveats

- **Copy-Prone Answers:** `92` CounterFact test facts contain the gold answer inside the subject string (e.g., `"Fiat Idea" → "Fiat"`; `P176` `51/59`, `P178` `34/64`). *Hypothesis:* patching one token leaves earlier brand tokens readable in context. Excluding them lifts pooled transfer from `30.67%` → `43.92%`.
- **Layer Depth (`2–18`):** Donor keys peak at **$\ell_A = 5$** (~21% depth), while Recipient injection plateaus across **$\ell_B = 7\text{–}14$** (~34% val) and falls off past $\ell_B \ge 15$.
- **Fit B Deviation (`N=4,858` all train subjects):** Post-exclusion macro `36.63%` (`42.17%` pooled) — statistically indistinguishable from recall-filtered `Fit A` (`diff A−B = +1.01%` macro, `95% CI [-0.72%, +2.77%]`).

---

## Repository Contents

- **`skills/cross-model-key-transfer/`**: Self-contained, parameterized Antigravity skill (`SKILL.md`, `config.json`, `scripts/`, `references/`) that auto-downloads CounterFact if missing.
- **Root scripts (`run_full.py`, `full_recall_stage.py`, `diag_*.py`)**: Full CounterFact experiment and diagnostic scripts (`layers 2–18`, 8-seed sweep, copy-prone audit).
- **`results/`**: Saved JSON outputs from the pilot, full run, and diagnostics.

## Quickstart (Self-Contained Skill)

From a clean working folder with CUDA `torch`, `transformers`, `accelerate`, `scipy`, `numpy`, and `tqdm` installed:

```powershell
# Full CounterFact run (seed 42, layers 2-12)
python -B skills/cross-model-key-transfer/scripts/run_transfer.py --tag full_seed42

# Fast 300-fact smoke test
python -B skills/cross-model-key-transfer/scripts/run_transfer.py --target-facts 300 --min-joint-recall 0.0 --batch-size 16 --tag pilot_300
```
