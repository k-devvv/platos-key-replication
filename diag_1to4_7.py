import collections
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config import PipelineConfig, ensure_d_env
ensure_d_env()

import numpy as np
import torch

from fit_map import (
    apply_platos_key_map,
    fit_platos_key_map,
    fit_random_orthogonal_control,
    fit_shuffled_pairing_control,
)
from recall_filter import first_answer_token_id
from run_full import (
    pretokenize_pair_batches,
    sample_partner_pairs,
    split_all_subjects_in_kept_relations,
)
from utils import (
    extract_hidden_from_output,
    get_device_dtype,
    load_model_and_tokenizer,
    model_slug,
    replace_hidden_in_output,
    resolve_decoder_layers,
    release_vram,
)


def eval_per_pair_vectors(
    model,
    device: torch.device,
    batches: list,
    pairs: List[Tuple[int, int]],
    facts: List[dict],
    keys_for_j: Optional[np.ndarray],
    layer_b: Optional[int],
    batch_size: int,
) -> np.ndarray:
    """
    Evaluate all pairs and return uint8 array of hits (len(pairs),).
    If `keys_for_j is None` or `layer_b is None`, runs clean forward pass with NO injection.
    """
    hits_list: List[int] = []
    handle = None
    inject_state = {"vecs": None, "pos": None}

    if keys_for_j is not None and layer_b is not None:
        layers = resolve_decoder_layers(model)
        target_layer = layers[layer_b]

        def swap_hook(_m, _i, out):
            h = extract_hidden_from_output(out)
            patched = h.clone()
            vecs = inject_state["vecs"].to(device=patched.device, dtype=patched.dtype)
            pos = inject_state["pos"]
            row_ids = torch.arange(patched.shape[0], device=patched.device, dtype=torch.long)
            patched[row_ids, pos, :] = vecs
            return replace_hidden_in_output(out, patched)

        handle = target_layer.register_forward_hook(swap_hook)

    try:
        with torch.inference_mode():
            for b in batches:
                if handle is not None:
                    inject_state["pos"] = b["pos"].to(device)
                    inject_state["vecs"] = torch.from_numpy(keys_for_j[b["j"]])
                out = model(
                    input_ids=b["input_ids"].to(device),
                    attention_mask=b["attention_mask"].to(device),
                    use_cache=False,
                )
                preds = out.logits[:, -1, :].argmax(dim=-1).tolist()
                for p_tok, t_tok in zip(preds, b["target_ids"]):
                    hits_list.append(int(p_tok == t_tok))
                del out
    finally:
        if handle is not None:
            handle.remove()

    return np.array(hits_list, dtype=np.uint8)


def summarize_by_relation(
    hits_arr: np.ndarray,
    pairs: List[Tuple[int, int]],
    facts: List[dict],
    mask: np.ndarray,
) -> Dict[str, dict]:
    by_rel = collections.defaultdict(lambda: [0, 0])
    for idx, (i, _j) in enumerate(pairs):
        if not mask[idx]:
            continue
        r = facts[i]["relation"]
        by_rel[r][0] += int(hits_arr[idx])
        by_rel[r][1] += 1
    out = {}
    for r in sorted(by_rel):
        h, n = by_rel[r]
        out[r] = {"hits": h, "total": n, "acc": h / n if n else 0.0}
    return out


def fact_cluster_bootstrap(
    hits_dict: Dict[str, np.ndarray],
    pairs: List[Tuple[int, int]],
    facts: List[dict],
    mask: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 12345,
) -> dict:
    """
    Bootstrap over test FACTS i (resampling test fact indices with replacement and carrying
    every selected pair belonging to each sampled fact i).
    Reports pooled and macro-averaged-over-relations accuracy + 95% CIs, plus A - B diffs.
    """
    n_facts = len(facts)
    fact_to_pair_indices: List[List[int]] = [[] for _ in range(n_facts)]
    pair_rels: List[str] = []
    for p_idx, (i, _j) in enumerate(pairs):
        pair_rels.append(facts[i]["relation"])
        if mask[p_idx]:
            fact_to_pair_indices[i].append(p_idx)

    # Pre-group per fact: list of (rel, array of pair indices) for O(N_facts) vector lookup
    fact_rel_pairs = []
    for i in range(n_facts):
        pidxs = fact_to_pair_indices[i]
        if pidxs:
            rel = facts[i]["relation"]
            fact_rel_pairs.append((rel, np.array(pidxs, dtype=np.int64)))
        else:
            fact_rel_pairs.append((None, np.empty(0, dtype=np.int64)))

    # Map each active relation to an integer 0..R-1
    active_rels = sorted({facts[i]["relation"] for p_idx, (i, _) in enumerate(pairs) if mask[p_idx]})
    rel_to_idx = {r: idx for idx, r in enumerate(active_rels)}
    n_rels = len(active_rels)

    # Precompute hits and counts per fact
    names = list(hits_dict.keys())
    fact_hits = {nm: np.zeros(n_facts, dtype=np.int64) for nm in names}
    fact_counts = np.zeros(n_facts, dtype=np.int64)
    fact_rel_id = np.full(n_facts, -1, dtype=np.int64)

    for i in range(n_facts):
        rel, arr = fact_rel_pairs[i]
        if arr.size > 0:
            fact_counts[i] = arr.size
            fact_rel_id[i] = rel_to_idx[rel]
            for nm in names:
                fact_hits[nm][i] = int(hits_dict[nm][arr].sum())

    # Filter to facts that actually have >=1 pair under mask? Wait: facts without pairs carry 0 pairs either way;
    # resampling over ALL test facts (len(facts)) matches resampling the test fact set faithfully!
    rng = np.random.default_rng(seed)

    pooled_samples = {nm: np.zeros(n_resamples, dtype=np.float64) for nm in names}
    macro_samples = {nm: np.zeros(n_resamples, dtype=np.float64) for nm in names}
    diff_pooled_ab = np.zeros(n_resamples, dtype=np.float64)
    diff_macro_ab = np.zeros(n_resamples, dtype=np.float64)

    for b in range(n_resamples):
        samp = rng.integers(0, n_facts, size=n_facts)
        mult = np.bincount(samp, minlength=n_facts)
        tot_pairs_b = int((mult * fact_counts).sum())
        if tot_pairs_b == 0:
            continue

        rel_totals = np.bincount(fact_rel_id[fact_rel_id >= 0], weights=mult[fact_rel_id >= 0] * fact_counts[fact_rel_id >= 0], minlength=n_rels)
        valid_rel_mask = rel_totals > 0

        for nm in names:
            h_tot = float((mult * fact_hits[nm]).sum())
            pooled_samples[nm][b] = h_tot / tot_pairs_b
            rel_hits = np.bincount(fact_rel_id[fact_rel_id >= 0], weights=mult[fact_rel_id >= 0] * fact_hits[nm][fact_rel_id >= 0], minlength=n_rels)
            macro_samples[nm][b] = float((rel_hits[valid_rel_mask] / rel_totals[valid_rel_mask]).mean())

        if "fit_a_transfer" in hits_dict and "fit_b_transfer" in hits_dict:
            diff_pooled_ab[b] = pooled_samples["fit_a_transfer"][b] - pooled_samples["fit_b_transfer"][b]
            diff_macro_ab[b] = macro_samples["fit_a_transfer"][b] - macro_samples["fit_b_transfer"][b]

    # Point estimates on original mask
    out = {}
    tot_orig = int(fact_counts.sum())
    rel_tot_orig = np.bincount(fact_rel_id[fact_rel_id >= 0], weights=fact_counts[fact_rel_id >= 0], minlength=n_rels)
    for nm in names:
        p_pt = float(fact_hits[nm].sum() / tot_orig)
        r_hits_orig = np.bincount(fact_rel_id[fact_rel_id >= 0], weights=fact_hits[nm][fact_rel_id >= 0], minlength=n_rels)
        m_pt = float((r_hits_orig / rel_tot_orig).mean())
        p_lo, p_hi = np.percentile(pooled_samples[nm], [2.5, 97.5])
        m_lo, m_hi = np.percentile(macro_samples[nm], [2.5, 97.5])
        out[nm] = {
            "pooled_acc": p_pt,
            "pooled_ci95": [float(p_lo), float(p_hi)],
            "macro_acc": m_pt,
            "macro_ci95": [float(m_lo), float(m_hi)],
        }

    if "fit_a_transfer" in out and "fit_b_transfer" in out:
        dp_pt = out["fit_a_transfer"]["pooled_acc"] - out["fit_b_transfer"]["pooled_acc"]
        dm_pt = out["fit_a_transfer"]["macro_acc"] - out["fit_b_transfer"]["macro_acc"]
        dp_lo, dp_hi = np.percentile(diff_pooled_ab, [2.5, 97.5])
        dm_lo, dm_hi = np.percentile(diff_macro_ab, [2.5, 97.5])
        out["diff_A_minus_B"] = {
            "pooled_diff": dp_pt,
            "pooled_ci95": [float(dp_lo), float(dp_hi)],
            "macro_diff": dm_pt,
            "macro_ci95": [float(dm_lo), float(dm_hi)],
        }
    return out


def main() -> None:
    t0 = time.time()
    cfg = PipelineConfig(batch_size_eval=64)
    cache_dir = cfg.cache_dir / "full"
    res_dir = cfg.results_dir / "full"

    with open(cache_dir / "all_recall.json", "r", encoding="utf-8") as f:
        recall_res = json.load(f)
    with open(res_dir / "results.json", "r", encoding="utf-8") as f:
        full_res = json.load(f)

    kept_rels = set(full_res["recall_summary"]["kept_relations"])
    sp = split_all_subjects_in_kept_relations(recall_res["facts"], kept_rels, seed=cfg.seed)
    train_all = sp["train_all"]
    idx_train_rec = sp["train_rec_indices"]
    val_facts = sp["val_rec"]
    test_facts = sp["test_rec"]

    n_tr_all = len(train_all)
    n_va = len(val_facts)
    n_te = len(test_facts)
    sl_te = slice(n_tr_all + n_va, n_tr_all + n_va + n_te)

    la_a, lb_a = full_res["fit_a"]["best_layers"]["l_a"], full_res["fit_a"]["best_layers"]["l_b"]
    la_b, lb_b = full_res["fit_b_deviation"]["best_layers"]["l_a"], full_res["fit_b_deviation"]["best_layers"]["l_b"]

    slug_a = model_slug(cfg.donor_model)
    slug_b = model_slug(cfg.recipient_model)

    def load_cached(slug: str, layer: int) -> np.ndarray:
        return np.load(cache_dir / f"{slug}_L{layer}.npy")

    ka_a = load_cached(slug_a, la_a)
    kb_a = load_cached(slug_b, lb_a)
    ka_b = load_cached(slug_a, la_b)
    kb_b = load_cached(slug_b, lb_b)

    # Fit maps exactly as before
    map_a = fit_platos_key_map(ka_a[idx_train_rec], kb_a[idx_train_rec])
    rand_a = fit_random_orthogonal_control(ka_a[idx_train_rec], kb_a[idx_train_rec], seed=cfg.seed + 10)
    shuf_a = fit_shuffled_pairing_control(ka_a[idx_train_rec], kb_a[idx_train_rec], seed=cfg.seed + 20)
    mu_b_vec_a = np.tile(map_a["mu_b"][None, :], (n_te, 1)).astype(np.float32)

    all_tr_idx = np.arange(n_tr_all, dtype=np.int64)
    map_b = fit_platos_key_map(ka_b[all_tr_idx], kb_b[all_tr_idx])
    rand_b = fit_random_orthogonal_control(ka_b[all_tr_idx], kb_b[all_tr_idx], seed=cfg.seed + 10)
    shuf_b = fit_shuffled_pairing_control(ka_b[all_tr_idx], kb_b[all_tr_idx], seed=cfg.seed + 20)
    mu_b_vec_b = np.tile(map_b["mu_b"][None, :], (n_te, 1)).astype(np.float32)

    test_pairs = sample_partner_pairs(test_facts, max_partners_per_fact=20, seed=cfg.seed + 1)

    device, dtype = get_device_dtype()
    model_b, tok_b = load_model_and_tokenizer(cfg.recipient_model, device, dtype)
    test_batches = pretokenize_pair_batches(tok_b, test_facts, test_pairs, batch_size=64)

    # Token-collision check
    tok_ids = [first_answer_token_id(tok_b, f["answer"]) for f in test_facts]
    distinct_mask = np.array([tok_ids[i] != tok_ids[j] for (i, j) in test_pairs], dtype=bool)
    all_mask = np.ones(len(test_pairs), dtype=bool)
    print(f"[Mask] Total test pairs={len(test_pairs)} | Distinct first answer token pairs={int(distinct_mask.sum())} | Dropped same-first-token={len(test_pairs) - int(distinct_mask.sum())}")

    # Evaluate per-pair outcomes
    hits = {}
    hits["no_swap"] = eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, None, None, 64)

    hits["fit_a_transfer"] = eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, apply_platos_key_map(ka_a[sl_te], map_a), lb_a, 64)
    hits["fit_a_self_swap"] = eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, kb_a[sl_te], lb_a, 64)
    hits["fit_a_random_orth"] = eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, apply_platos_key_map(ka_a[sl_te], rand_a), lb_a, 64)
    hits["fit_a_shuffled_pair"] = eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, apply_platos_key_map(ka_a[sl_te], shuf_a), lb_a, 64)
    hits["fit_a_mean_key_mu_b"] = eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, mu_b_vec_a, lb_a, 64)

    hits["fit_b_transfer"] = eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, apply_platos_key_map(ka_b[sl_te], map_b), lb_b, 64)
    hits["fit_b_self_swap"] = eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, kb_b[sl_te], lb_b, 64)
    hits["fit_b_random_orth"] = eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, apply_platos_key_map(ka_b[sl_te], rand_b), lb_b, 64)
    hits["fit_b_shuffled_pair"] = eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, apply_platos_key_map(ka_b[sl_te], shuf_b), lb_b, 64)
    hits["fit_b_mean_key_mu_b"] = eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, mu_b_vec_b, lb_b, 64)

    # Check 7: P176 10 test prompts + recipient top-1 & top-5
    p176_samples = []
    p176_facts = [f for f in test_facts if f["relation"] == "P176"][:10]
    with torch.inference_mode():
        for f in p176_facts:
            enc = tok_b(f["prompt"], return_tensors="pt").to(device)
            out = model_b(**enc, use_cache=False)
            logits = out.logits[0, -1, :].float()
            probs = torch.softmax(logits, dim=-1)
            tp, ti = torch.topk(probs, k=5)
            p176_samples.append({
                "prompt": f["prompt"],
                "subject": f["subject"],
                "gold_answer": f["answer"],
                "gold_first_tok": tok_b.decode([first_answer_token_id(tok_b, f["answer"])]),
                "top1_pred": tok_b.decode([ti[0].item()]),
                "top5": [(tok_b.decode([tid]), round(float(pr), 4)) for tid, pr in zip(ti.tolist(), tp.tolist())],
            })
            del enc, out

    del model_b, tok_b, test_batches
    release_vram()

    # Bootstrap CIs on UNFILTERED (6023) and DISTINCT-FIRST-TOKEN FILTERED
    boot_all = fact_cluster_bootstrap(hits, test_pairs, test_facts, all_mask, n_resamples=1000, seed=12345)
    boot_filt = fact_cluster_bootstrap(hits, test_pairs, test_facts, distinct_mask, n_resamples=1000, seed=12345)

    # Per-relation summaries (both unfiltered and filtered) for Check 2 and Check 3
    per_rel_all = {nm: summarize_by_relation(arr, test_pairs, test_facts, all_mask) for nm, arr in hits.items()}
    per_rel_filt = {nm: summarize_by_relation(arr, test_pairs, test_facts, distinct_mask) for nm, arr in hits.items()}

    diag = {
        "total_test_pairs": len(test_pairs),
        "distinct_first_tok_pairs": int(distinct_mask.sum()),
        "dropped_same_first_tok_pairs": int(len(test_pairs) - distinct_mask.sum()),
        "bootstrap_all_pairs": boot_all,
        "bootstrap_distinct_first_tok": boot_filt,
        "per_relation_all_pairs": per_rel_all,
        "per_relation_distinct_first_tok": per_rel_filt,
        "p176_samples": p176_samples,
        "elapsed_s": time.time() - t0,
    }
    with open(res_dir / "diag_1to4_7.json", "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)

    print("\n=== BOOTSTRAP SUMMARY (UNFILTERED ALL PAIRS) ===", flush=True)
    for nm, v in boot_all.items():
        if nm == "diff_A_minus_B":
            print(f"diff(A-B): pooled={100*v['pooled_diff']:+.2f}% [{100*v['pooled_ci95'][0]:+.2f}%, {100*v['pooled_ci95'][1]:+.2f}%] | macro={100*v['macro_diff']:+.2f}% [{100*v['macro_ci95'][0]:+.2f}%, {100*v['macro_ci95'][1]:+.2f}%]")
        else:
            print(f"{nm:20s}: pooled={100*v['pooled_acc']:6.2f}% [{100*v['pooled_ci95'][0]:5.2f}%, {100*v['pooled_ci95'][1]:5.2f}%] | macro={100*v['macro_acc']:6.2f}% [{100*v['macro_ci95'][0]:5.2f}%, {100*v['macro_ci95'][1]:5.2f}%]")

    print("\n=== BOOTSTRAP SUMMARY (FILTERED: first_tok_i != first_tok_j) ===", flush=True)
    for nm, v in boot_filt.items():
        if nm == "diff_A_minus_B":
            print(f"diff(A-B): pooled={100*v['pooled_diff']:+.2f}% [{100*v['pooled_ci95'][0]:+.2f}%, {100*v['pooled_ci95'][1]:+.2f}%] | macro={100*v['macro_diff']:+.2f}% [{100*v['macro_ci95'][0]:+.2f}%, {100*v['macro_ci95'][1]:+.2f}%]")
        else:
            print(f"{nm:20s}: pooled={100*v['pooled_acc']:6.2f}% [{100*v['pooled_ci95'][0]:5.2f}%, {100*v['pooled_ci95'][1]:5.2f}%] | macro={100*v['macro_acc']:6.2f}% [{100*v['macro_ci95'][0]:5.2f}%, {100*v['macro_ci95'][1]:5.2f}%]")

    print("\n=== PER-RELATION CONTROLS & MEAN-KEY (Fit A, UNFILTERED / FILTERED) ===", flush=True)
    for r in sorted(per_rel_all["fit_a_transfer"]):
        n_a = per_rel_all["fit_a_transfer"][r]["total"]
        n_f = per_rel_filt["fit_a_transfer"].get(r, {}).get("total", 0)
        print(
            f"{r:6s} n={n_a:4d}(filt={n_f:4d}) | "
            f"Trans={100*per_rel_all['fit_a_transfer'][r]['acc']:5.1f}%({100*per_rel_filt['fit_a_transfer'].get(r,{'acc':0})['acc']:5.1f}%) | "
            f"Self={100*per_rel_all['fit_a_self_swap'][r]['acc']:5.1f}% | "
            f"NoSwap={100*per_rel_all['no_swap'][r]['acc']:4.1f}% | "
            f"MuB={100*per_rel_all['fit_a_mean_key_mu_b'][r]['acc']:5.1f}% | "
            f"Rand={100*per_rel_all['fit_a_random_orth'][r]['acc']:4.1f}% | "
            f"Shuf={100*per_rel_all['fit_a_shuffled_pair'][r]['acc']:4.1f}%"
        )

    print("\n=== P176 10 TEST PROMPTS + RECIPIENT TOP-1 ===", flush=True)
    for k, s in enumerate(p176_samples, 1):
        print(f"[{k:2d}] prompt={s['prompt']!r} | gold={s['gold_answer']!r} (tok={s['gold_first_tok']!r}) | top1={s['top1_pred']!r} | top5={s['top5'][:3]}")
    print(f"Elapsed: {diag['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
