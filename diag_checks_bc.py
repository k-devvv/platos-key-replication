import collections
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from config import PipelineConfig, ensure_d_env
ensure_d_env()

import numpy as np
import torch

from diag_1to4_7 import eval_per_pair_vectors, summarize_by_relation
from fit_map import (
    apply_platos_key_map,
    fit_platos_key_map,
    fit_random_orthogonal_control,
    fit_shuffled_pairing_control,
)
from run_full import (
    evaluate_pretokenized,
    pretokenize_pair_batches,
    sample_partner_pairs,
    split_all_subjects_in_kept_relations,
)
from utils import (
    get_device_dtype,
    load_model_and_tokenizer,
    model_slug,
    release_vram,
)


def is_copy_prone(fact: dict) -> bool:
    ans = fact["answer"].strip().lower()
    subj = fact["subject"].lower()
    return bool(ans) and (ans in subj)


def fact_cluster_bootstrap_min_pairs(
    hits_dict: Dict[str, np.ndarray],
    pairs: List[Tuple[int, int]],
    facts: List[dict],
    mask: np.ndarray,
    min_rel_pairs: int = 100,
    n_resamples: int = 1000,
    seed: int = 12345,
) -> dict:
    """
    Fact-clustered bootstrap over test facts i:
    - Pooled accuracy uses all pairs under `mask`.
    - Macro accuracy averages over relations whose pair count under `mask` is >= `min_rel_pairs`.
    """
    n_facts = len(facts)
    fact_to_pair_indices: List[List[int]] = [[] for _ in range(n_facts)]
    rel_pair_counts = collections.Counter()
    for p_idx, (i, _j) in enumerate(pairs):
        if mask[p_idx]:
            fact_to_pair_indices[i].append(p_idx)
            rel_pair_counts[facts[i]["relation"]] += 1

    macro_rels = sorted([r for r, cnt in rel_pair_counts.items() if cnt >= min_rel_pairs])
    macro_rel_to_idx = {r: idx for idx, r in enumerate(macro_rels)}
    n_macro_rels = len(macro_rels)

    names = list(hits_dict.keys())
    fact_hits = {nm: np.zeros(n_facts, dtype=np.int64) for nm in names}
    fact_counts = np.zeros(n_facts, dtype=np.int64)
    fact_macro_rel_id = np.full(n_facts, -1, dtype=np.int64)

    for i in range(n_facts):
        pidxs = fact_to_pair_indices[i]
        if pidxs:
            arr = np.array(pidxs, dtype=np.int64)
            fact_counts[i] = arr.size
            rel = facts[i]["relation"]
            if rel in macro_rel_to_idx:
                fact_macro_rel_id[i] = macro_rel_to_idx[rel]
            for nm in names:
                fact_hits[nm][i] = int(hits_dict[nm][arr].sum())

    rng = np.random.default_rng(seed)
    pooled_samples = {nm: np.zeros(n_resamples, dtype=np.float64) for nm in names}
    macro_samples = {nm: np.zeros(n_resamples, dtype=np.float64) for nm in names}
    diff_pooled_ab = np.zeros(n_resamples, dtype=np.float64)
    diff_macro_ab = np.zeros(n_resamples, dtype=np.float64)

    valid_macro_mask_facts = fact_macro_rel_id >= 0
    macro_fact_rids = fact_macro_rel_id[valid_macro_mask_facts]

    for b in range(n_resamples):
        samp = rng.integers(0, n_facts, size=n_facts)
        mult = np.bincount(samp, minlength=n_facts)
        tot_pairs_b = int((mult * fact_counts).sum())
        if tot_pairs_b == 0:
            continue

        rel_totals = np.bincount(
            macro_fact_rids,
            weights=mult[valid_macro_mask_facts] * fact_counts[valid_macro_mask_facts],
            minlength=n_macro_rels,
        )
        valid_rel_mask = rel_totals > 0

        for nm in names:
            h_tot = float((mult * fact_hits[nm]).sum())
            pooled_samples[nm][b] = h_tot / tot_pairs_b
            rel_hits = np.bincount(
                macro_fact_rids,
                weights=mult[valid_macro_mask_facts] * fact_hits[nm][valid_macro_mask_facts],
                minlength=n_macro_rels,
            )
            macro_samples[nm][b] = float((rel_hits[valid_rel_mask] / rel_totals[valid_rel_mask]).mean())

        if "fit_a_transfer" in hits_dict and "fit_b_transfer" in hits_dict:
            diff_pooled_ab[b] = pooled_samples["fit_a_transfer"][b] - pooled_samples["fit_b_transfer"][b]
            diff_macro_ab[b] = macro_samples["fit_a_transfer"][b] - macro_samples["fit_b_transfer"][b]

    tot_orig = int(fact_counts.sum())
    rel_tot_orig = np.bincount(
        macro_fact_rids,
        weights=fact_counts[valid_macro_mask_facts],
        minlength=n_macro_rels,
    )
    out = {
        "total_pairs": tot_orig,
        "macro_relations_ge_min_pairs": {r: int(rel_pair_counts[r]) for r in macro_rels},
        "excluded_small_relations": {r: int(cnt) for r, cnt in sorted(rel_pair_counts.items()) if cnt < min_rel_pairs},
        "metrics": {},
    }
    for nm in names:
        p_pt = float(fact_hits[nm].sum() / tot_orig) if tot_orig else 0.0
        r_hits_orig = np.bincount(
            macro_fact_rids,
            weights=fact_hits[nm][valid_macro_mask_facts],
            minlength=n_macro_rels,
        )
        m_pt = float((r_hits_orig / rel_tot_orig).mean()) if n_macro_rels else 0.0
        p_lo, p_hi = np.percentile(pooled_samples[nm], [2.5, 97.5])
        m_lo, m_hi = np.percentile(macro_samples[nm], [2.5, 97.5])
        out["metrics"][nm] = {
            "hits": int(fact_hits[nm].sum()),
            "total": tot_orig,
            "pooled_acc": p_pt,
            "pooled_ci95": [float(p_lo), float(p_hi)],
            "macro_acc": m_pt,
            "macro_ci95": [float(m_lo), float(m_hi)],
        }

    if "fit_a_transfer" in hits_dict and "fit_b_transfer" in hits_dict:
        dp_pt = out["metrics"]["fit_a_transfer"]["pooled_acc"] - out["metrics"]["fit_b_transfer"]["pooled_acc"]
        dm_pt = out["metrics"]["fit_a_transfer"]["macro_acc"] - out["metrics"]["fit_b_transfer"]["macro_acc"]
        dp_lo, dp_hi = np.percentile(diff_pooled_ab, [2.5, 97.5])
        dm_lo, dm_hi = np.percentile(diff_macro_ab, [2.5, 97.5])
        out["metrics"]["diff_A_minus_B"] = {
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
    with open(res_dir / "diag_check6_seeds.json", "r", encoding="utf-8") as f:
        seeds_prev = json.load(f)

    kept_rels = sorted(full_res["recall_summary"]["kept_relations"])
    kept_rels_set = set(kept_rels)
    all_kept_facts = [f for f in recall_res["facts"] if f["relation"] in kept_rels_set]
    both_recalled_facts = [f for f in all_kept_facts if f["both_recalled"]]

    # --- CHECK A PART 1: Seed 42/43/44 split sanity & overlaps ---
    splits_42_44 = {}
    for s in (42, 43, 44):
        sp_s = split_all_subjects_in_kept_relations(recall_res["facts"], kept_rels_set, seed=s)
        te_s = sp_s["test_rec"]
        tr_s = [sp_s["train_all"][i] for i in sp_s["train_rec_indices"]]
        va_s = sp_s["val_rec"]
        pairs_s = sample_partner_pairs(te_s, max_partners_per_fact=20, seed=s + 1)
        splits_42_44[s] = {
            "sp": sp_s,
            "train_ids": {int(f["case_id"]) for f in tr_s},
            "val_ids": {int(f["case_id"]) for f in va_s},
            "test_ids": {int(f["case_id"]) for f in te_s},
            "test_facts": te_s,
            "test_pairs": pairs_s,
        }

    overlaps_42_44 = {}
    for a, b in ((42, 43), (42, 44), (43, 44)):
        inter_te = splits_42_44[a]["test_ids"] & splits_42_44[b]["test_ids"]
        inter_tr = splits_42_44[a]["train_ids"] & splits_42_44[b]["train_ids"]
        overlaps_42_44[f"{a}_vs_{b}"] = {
            "shared_test_fact_ids": len(inter_te),
            "test_size_a": len(splits_42_44[a]["test_ids"]),
            "test_size_b": len(splits_42_44[b]["test_ids"]),
            "shared_train_fact_ids": len(inter_tr),
        }

    # --- Seed 42 arrays & cached layers ---
    sp42 = splits_42_44[42]["sp"]
    ordered_42 = sp42["train_all"] + sp42["val_rec"] + sp42["test_rec"]
    case_to_row = {int(f["case_id"]): idx for idx, f in enumerate(ordered_42)}

    train_all = sp42["train_all"]
    idx_train_rec = sp42["train_rec_indices"]
    val_facts = sp42["val_rec"]
    test_facts = sp42["test_rec"]
    n_tr_all = len(train_all)
    n_va = len(val_facts)
    n_te = len(test_facts)
    sl_te = slice(n_tr_all + n_va, n_tr_all + n_va + n_te)

    la_a, lb_a = full_res["fit_a"]["best_layers"]["l_a"], full_res["fit_a"]["best_layers"]["l_b"]
    la_b, lb_b = full_res["fit_b_deviation"]["best_layers"]["l_a"], full_res["fit_b_deviation"]["best_layers"]["l_b"]

    slug_a = model_slug(cfg.donor_model)
    slug_b = model_slug(cfg.recipient_model)
    ka_a = np.load(cache_dir / f"{slug_a}_L{la_a}.npy")
    kb_a = np.load(cache_dir / f"{slug_b}_L{lb_a}.npy")
    ka_b = np.load(cache_dir / f"{slug_a}_L{la_b}.npy")
    kb_b = np.load(cache_dir / f"{slug_b}_L{lb_b}.npy")

    map_a = fit_platos_key_map(ka_a[idx_train_rec], kb_a[idx_train_rec])
    rand_a = fit_random_orthogonal_control(ka_a[idx_train_rec], kb_a[idx_train_rec], seed=cfg.seed + 10)
    shuf_a = fit_shuffled_pairing_control(ka_a[idx_train_rec], kb_a[idx_train_rec], seed=cfg.seed + 20)
    mu_b_vec_a = np.tile(map_a["mu_b"][None, :], (n_te, 1)).astype(np.float32)

    all_tr_idx = np.arange(n_tr_all, dtype=np.int64)
    map_b = fit_platos_key_map(ka_b[all_tr_idx], kb_b[all_tr_idx])
    rand_b = fit_random_orthogonal_control(ka_b[all_tr_idx], kb_b[all_tr_idx], seed=cfg.seed + 10)
    shuf_b = fit_shuffled_pairing_control(ka_b[all_tr_idx], kb_b[all_tr_idx], seed=cfg.seed + 20)
    mu_b_vec_b = np.tile(map_b["mu_b"][None, :], (n_te, 1)).astype(np.float32)

    test_pairs = splits_42_44[42]["test_pairs"]

    device, dtype = get_device_dtype()
    model_b, tok_b = load_model_and_tokenizer(cfg.recipient_model, device, dtype)

    # Exact raw hits verification for seeds 43 & 44 (~5s)
    exact_seed_counts = {
        42: {
            "transfer_hits": full_res["fit_a"]["test_metrics"]["transfer"]["hits"],
            "transfer_total": full_res["fit_a"]["test_metrics"]["transfer"]["total"],
            "self_swap_hits": full_res["fit_a"]["test_metrics"]["self_swap"]["hits"],
            "self_swap_total": full_res["fit_a"]["test_metrics"]["self_swap"]["total"],
        }
    }
    for s_entry in seeds_prev["seeds"]:
        s = s_entry["seed"]
        if s == 42:
            continue
        sp_s = splits_42_44[s]["sp"]
        tr_s = [sp_s["train_all"][i] for i in sp_s["train_rec_indices"]]
        te_s = splits_42_44[s]["test_facts"]
        tr_rows = np.array([case_to_row[int(f["case_id"])] for f in tr_s], dtype=np.int64)
        te_rows = np.array([case_to_row[int(f["case_id"])] for f in te_s], dtype=np.int64)
        la_s, lb_s = s_entry["l_a"], s_entry["l_b"]
        ka_s = np.load(cache_dir / f"{slug_a}_L{la_s}.npy")
        kb_s = np.load(cache_dir / f"{slug_b}_L{lb_s}.npy")
        mp_s = fit_platos_key_map(ka_s[tr_rows], kb_s[tr_rows])
        batches_s = pretokenize_pair_batches(tok_b, te_s, splits_42_44[s]["test_pairs"], batch_size=64)
        t_h, t_tot, _ = evaluate_pretokenized(model_b, device, batches_s, apply_platos_key_map(ka_s[te_rows], mp_s), lb_s)
        s_h, s_tot, _ = evaluate_pretokenized(model_b, device, batches_s, kb_s[te_rows], lb_s)
        exact_seed_counts[s] = {
            "transfer_hits": t_h,
            "transfer_total": t_tot,
            "self_swap_hits": s_h,
            "self_swap_total": s_tot,
        }

    # Evaluate per-pair hits for seed 42 (or load from npz if already saved)
    hits_npz = cache_dir / "diag_test_hits_seed42.npz"
    test_batches = pretokenize_pair_batches(tok_b, test_facts, test_pairs, batch_size=64)
    hits = {
        "no_swap": eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, None, None, 64),
        "fit_a_transfer": eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, apply_platos_key_map(ka_a[sl_te], map_a), lb_a, 64),
        "fit_a_self_swap": eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, kb_a[sl_te], lb_a, 64),
        "fit_a_random_orth": eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, apply_platos_key_map(ka_a[sl_te], rand_a), lb_a, 64),
        "fit_a_shuffled_pair": eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, apply_platos_key_map(ka_a[sl_te], shuf_a), lb_a, 64),
        "fit_a_mean_key_mu_b": eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, mu_b_vec_a, lb_a, 64),
        "fit_b_transfer": eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, apply_platos_key_map(ka_b[sl_te], map_b), lb_b, 64),
        "fit_b_self_swap": eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, kb_b[sl_te], lb_b, 64),
        "fit_b_random_orth": eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, apply_platos_key_map(ka_b[sl_te], rand_b), lb_b, 64),
        "fit_b_shuffled_pair": eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, apply_platos_key_map(ka_b[sl_te], shuf_b), lb_b, 64),
        "fit_b_mean_key_mu_b": eval_per_pair_vectors(model_b, device, test_batches, test_pairs, test_facts, mu_b_vec_b, lb_b, 64),
    }
    np.savez_compressed(hits_npz, **hits)

    del model_b, tok_b, test_batches
    release_vram()

    # --- CHECK B: Flag copy-prone facts across kept relations and test set ---
    copy_counts_all_kept = {}
    for r in kept_rels:
        rf = [f for f in all_kept_facts if f["relation"] == r]
        rb = [f for f in both_recalled_facts if f["relation"] == r]
        rt = [f for f in test_facts if f["relation"] == r]
        flagged_all = [f for f in rf if is_copy_prone(f)]
        flagged_both = [f for f in rb if is_copy_prone(f)]
        flagged_test = [f for f in rt if is_copy_prone(f)]
        copy_counts_all_kept[r] = {
            "all_facts": len(rf),
            "all_copy_prone": len(flagged_all),
            "both_recalled": len(rb),
            "both_recalled_copy_prone": len(flagged_both),
            "test_facts": len(rt),
            "test_copy_prone": len(flagged_test),
            "examples": [
                {"subject": f["subject"], "answer": f["answer"]}
                for f in flagged_both[:3]
            ],
        }

    test_copy_flags = [is_copy_prone(f) for f in test_facts]
    mask_all = np.ones(len(test_pairs), dtype=bool)
    mask_excl_both = np.array(
        [(not test_copy_flags[i]) and (not test_copy_flags[j]) for (i, j) in test_pairs],
        dtype=bool,
    )
    mask_excl_i_only = np.array([(not test_copy_flags[i]) for (i, j) in test_pairs], dtype=bool)
    mask_excl_j_only = np.array([(not test_copy_flags[j]) for (i, j) in test_pairs], dtype=bool)

    pair_drop_by_rel = {}
    for r in sorted({f["relation"] for f in test_facts}):
        idxs = [k for k, (i, _j) in enumerate(test_pairs) if test_facts[i]["relation"] == r]
        if not idxs:
            continue
        pair_drop_by_rel[r] = {
            "pairs_before": len(idxs),
            "pairs_after_excl_either": int(mask_excl_both[idxs].sum()),
            "pairs_after_excl_i_only": int(mask_excl_i_only[idxs].sum()),
            "pairs_after_excl_j_only": int(mask_excl_j_only[idxs].sum()),
        }

    boot_before_ge100 = fact_cluster_bootstrap_min_pairs(hits, test_pairs, test_facts, mask_all, min_rel_pairs=100, n_resamples=1000, seed=12345)
    boot_after_ge100 = fact_cluster_bootstrap_min_pairs(hits, test_pairs, test_facts, mask_excl_both, min_rel_pairs=100, n_resamples=1000, seed=12345)
    boot_before_allrels = fact_cluster_bootstrap_min_pairs(hits, test_pairs, test_facts, mask_all, min_rel_pairs=1, n_resamples=1000, seed=12345)

    per_rel_before = {nm: summarize_by_relation(arr, test_pairs, test_facts, mask_all) for nm, arr in hits.items()}
    per_rel_after = {nm: summarize_by_relation(arr, test_pairs, test_facts, mask_excl_both) for nm, arr in hits.items()}

    # --- CHECK C: Specific P30 and P178 before vs after ---
    p30_p178 = {}
    for r in ("P30", "P178"):
        p30_p178[r] = {
            "before": {nm: per_rel_before[nm].get(r, {"hits": 0, "total": 0, "acc": 0.0}) for nm in hits},
            "after_excl_copy_prone": {nm: per_rel_after[nm].get(r, {"hits": 0, "total": 0, "acc": 0.0}) for nm in hits},
        }

    out = {
        "check_a_part1": {
            "exact_seed_counts": exact_seed_counts,
            "seed_42_43_44_overlaps": overlaps_42_44,
        },
        "check_b": {
            "copy_prone_rule": "answer.strip().lower() in subject.lower()",
            "copy_prone_counts_per_relation": copy_counts_all_kept,
            "pair_counts_before_vs_after": pair_drop_by_rel,
            "total_pairs_before": int(mask_all.sum()),
            "total_pairs_after_excl_either": int(mask_excl_both.sum()),
            "bootstrap_before_ge100": boot_before_ge100,
            "bootstrap_before_allrels": boot_before_allrels,
            "bootstrap_after_excl_copy_ge100": boot_after_ge100,
            "per_relation_before": per_rel_before,
            "per_relation_after_excl_copy": per_rel_after,
        },
        "check_c_p30_p178": p30_p178,
        "elapsed_s": time.time() - t0,
    }
    with open(res_dir / "diag_checks_bc.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("=== CHECK A PART 1: SEEDS 42/43/44 COUNTS & OVERLAPS ===")
    for s in (42, 43, 44):
        c = exact_seed_counts[s]
        print(f"Seed {s}: transfer={c['transfer_hits']}/{c['transfer_total']} ({100*c['transfer_hits']/c['transfer_total']:.2f}%), self_swap={c['self_swap_hits']}/{c['self_swap_total']} ({100*c['self_swap_hits']/c['self_swap_total']:.2f}%)")
    print("Overlaps:", overlaps_42_44)

    print("\n=== CHECK B: COPY-PRONE COUNTS PER RELATION (12 KEPT RELS) ===")
    for r in kept_rels:
        c = copy_counts_all_kept[r]
        p = pair_drop_by_rel.get(r, {})
        print(f"{r:6s} | all={c['all_copy_prone']:3d}/{c['all_facts']:4d} | both_rec={c['both_recalled_copy_prone']:3d}/{c['both_recalled']:3d} | test={c['test_copy_prone']:2d}/{c['test_facts']:2d} | pairs: {p.get('pairs_before',0)} -> {p.get('pairs_after_excl_either',0)} | ex={c['examples'][:2]}")

    print(f"\n=== CHECK B: BOOTSTRAP POST-EXCLUSION (ge100 pairs, total={boot_after_ge100['total_pairs']}/{boot_before_ge100['total_pairs']}) ===")
    print("Macro rels (>=100 pairs):", boot_after_ge100["macro_relations_ge_min_pairs"])
    print("Excluded (<100 pairs):", boot_after_ge100["excluded_small_relations"])
    for nm, v in boot_after_ge100["metrics"].items():
        if nm == "diff_A_minus_B":
            print(f"diff(A-B): pooled={100*v['pooled_diff']:+.2f}% [{100*v['pooled_ci95'][0]:+.2f}%, {100*v['pooled_ci95'][1]:+.2f}%] | macro={100*v['macro_diff']:+.2f}% [{100*v['macro_ci95'][0]:+.2f}%, {100*v['macro_ci95'][1]:+.2f}%]")
        else:
            print(f"{nm:20s}: {v['hits']:4d}/{v['total']:4d} pooled={100*v['pooled_acc']:6.2f}% [{100*v['pooled_ci95'][0]:5.2f}%, {100*v['pooled_ci95'][1]:5.2f}%] | macro={100*v['macro_acc']:6.2f}% [{100*v['macro_ci95'][0]:5.2f}%, {100*v['macro_ci95'][1]:5.2f}%]")

    print("\n=== CHECK C: P30 & P178 BEFORE vs AFTER EXCLUSION ===")
    for r in ("P30", "P178"):
        print(f"-- {r} --")
        for stage in ("before", "after_excl_copy_prone"):
            d = p30_p178[r][stage]
            print(
                f"  {stage:22s} n={d['fit_a_transfer']['total']:4d} | "
                f"FitA: Trans={d['fit_a_transfer']['hits']}/{d['fit_a_transfer']['total']}({100*d['fit_a_transfer']['acc']:.1f}%) "
                f"Self={d['fit_a_self_swap']['hits']}({100*d['fit_a_self_swap']['acc']:.1f}%) "
                f"Rand={100*d['fit_a_random_orth']['acc']:.1f}% "
                f"Shuf={100*d['fit_a_shuffled_pair']['acc']:.1f}% "
                f"MuB={100*d['fit_a_mean_key_mu_b']['acc']:.1f}% "
                f"NoSwap={100*d['no_swap']['acc']:.1f}% | "
                f"FitB: Trans={d['fit_b_transfer']['hits']}({100*d['fit_b_transfer']['acc']:.1f}%) "
                f"Self={100*d['fit_b_self_swap']['hits']}({100*d['fit_b_self_swap']['acc']:.1f}%) "
                f"Rand={100*d['fit_b_random_orth']['acc']:.1f}% "
                f"Shuf={100*d['fit_b_shuffled_pair']['acc']:.1f}% "
                f"MuB={100*d['fit_b_mean_key_mu_b']['acc']:.1f}%"
            )
    print(f"Elapsed: {out['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
