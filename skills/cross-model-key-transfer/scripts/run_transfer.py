import argparse
import json
import time
from pathlib import Path
from typing import Optional

from config import apply_cache_env, load_config, TransferConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plato's Key cross-model latent key transfer runner.")
    p.add_argument("--config", type=Path, default=None, help="Path to JSON config (defaults to skill config.json).")
    p.add_argument("--work-dir", type=Path, default=None, help="Output/data/cache working directory (defaults to '.').")
    p.add_argument("--tag", default="run", help="Subfolder name inside work_dir/cache and work_dir/results.")
    p.add_argument("--donor", default=None, help="HF model ID for donor.")
    p.add_argument("--recipient", default=None, help="HF model ID for recipient.")
    p.add_argument("--layers", default=None, help="Layer spec: '2-12', '2,4,6', or 'frac:0.10:0.60:2'.")
    p.add_argument("--relations", default=None, help="Comma-separated relation IDs or 'all'.")
    p.add_argument("--min-joint-recall", type=float, default=None, help="Minimum joint recall fraction per relation.")
    p.add_argument("--dataset-path", type=Path, default=None, help="Path to CounterFact JSON (defaults to <work_dir>/data/counterfact.json).")
    p.add_argument("--target-facts", type=int, default=None, help="Candidate facts cap (0 for all matching facts).")
    p.add_argument("--recall-batch-size", type=int, default=None, help="Batch size for recall and key extraction.")
    p.add_argument("--batch-size", type=int, default=None, help="Batch size for validation/test evaluation.")
    p.add_argument("--seed", type=int, default=None, help="Random seed for subject split and controls.")
    p.add_argument("--max-partners-val", type=int, default=None, help="Partner cap per val fact.")
    p.add_argument("--max-partners-test", type=int, default=None, help="Partner cap per test fact.")
    p.add_argument("--bootstrap-resamples", type=int, default=None, help="Fact-clustered bootstrap resamples (0 disables).")
    p.add_argument("--min-rel-pairs-macro", type=int, default=None, help="Minimum relation pairs for macro average.")
    p.add_argument("--exclude-copy-prone", dest="exclude_copy_prone", action="store_true", default=None)
    p.add_argument("--no-exclude-copy-prone", dest="exclude_copy_prone", action="store_false")
    p.add_argument("--fit-b-deviation", action="store_true", default=False, help="Also evaluate Fit B (all train subjects).")
    p.add_argument("--offline", action="store_true", default=False, help="Force HF_HUB_OFFLINE=1.")
    return p.parse_args()


def resolve_cfg(args: argparse.Namespace) -> TransferConfig:
    cfg = load_config(args.config)
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    if args.donor is not None:
        cfg.donor_model = args.donor
    if args.recipient is not None:
        cfg.recipient_model = args.recipient
    if args.layers is not None:
        cfg.layer_spec = args.layers
    if args.relations is not None:
        cfg.relations = None if args.relations.strip().lower() == "all" else [r.strip() for r in args.relations.split(",") if r.strip()]
    if args.min_joint_recall is not None:
        cfg.min_joint_recall_frac = args.min_joint_recall
    if args.dataset_path is not None:
        cfg.dataset_path = args.dataset_path
    if args.target_facts is not None:
        cfg.target_facts = args.target_facts
    if args.recall_batch_size is not None:
        cfg.recall_batch_size = args.recall_batch_size
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.seed is not None:
        cfg.seed = args.seed
    if args.max_partners_val is not None:
        cfg.max_partners_val = args.max_partners_val
    if args.max_partners_test is not None:
        cfg.max_partners_test = args.max_partners_test
    if args.bootstrap_resamples is not None:
        cfg.bootstrap_resamples = args.bootstrap_resamples
    if args.min_rel_pairs_macro is not None:
        cfg.min_rel_pairs_macro = args.min_rel_pairs_macro
    if args.exclude_copy_prone is not None:
        cfg.exclude_copy_prone = args.exclude_copy_prone
    if args.offline:
        cfg.offline = True
    return cfg


def print_header(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}", flush=True)


def run_pipeline(cfg: TransferConfig, tag: str, fit_b_deviation: bool = False) -> dict:
    apply_cache_env(cfg.hf_home, cfg.torch_home, cfg.pip_cache_dir, cfg.tmp_dir, offline=cfg.offline)

    import numpy as np
    from dataset import is_copy_prone, load_facts, split_by_subject
    from evaluate_swap import (
        eval_per_pair_vectors,
        fact_cluster_bootstrap,
        pretokenize_pair_batches,
        sample_partner_pairs,
        summarize_by_relation,
    )
    from extract_keys import extract_and_cache_keys
    from fit_map import (
        apply_platos_key_map,
        fit_platos_key_map,
        fit_random_orthogonal_control,
        fit_shuffled_pairing_control,
    )
    from recall import run_recall_filter
    from sanity_checks import run_sanity_tests
    from utils import get_device_dtype, load_model_and_tokenizer, release_vram

    t_start = time.time()
    out_dir = cfg.results_dir / tag
    cache_dir = cfg.cache_dir / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    target_facts: Optional[int] = cfg.target_facts if cfg.target_facts > 0 else None

    # 1. Dataset (auto-downloads CounterFact into resolved_dataset_path if absent)
    print_header("1. FACTS DATASET")
    ds_path = cfg.resolved_dataset_path
    raw_facts, raw_rel_counts = load_facts(
        ds_path,
        cfg.dataset_url,
        relations=cfg.relations,
        target_facts=target_facts,
        seed=cfg.seed,
        deduplicate_rel_subject=cfg.deduplicate_rel_subject,
    )
    print(f"Dataset path   : {ds_path}")
    print(f"Candidate facts: {len(raw_facts)} across {len(raw_rel_counts)} relations")

    # 2. Joint Recall Filter
    print_header("2. JOINT RECALL FILTER")
    kept_facts, recall_stats = run_recall_filter(
        cfg.donor_model,
        cfg.recipient_model,
        raw_facts,
        batch_size=cfg.recall_batch_size,
        min_joint_recall_frac=cfg.min_joint_recall_frac,
    )
    print(f"Donor recalled    : {recall_stats['donor_recalled']}/{recall_stats['total_candidates']} ({cfg.donor_model})")
    print(f"Recipient recalled: {recall_stats['recipient_recalled']}/{recall_stats['total_candidates']} ({cfg.recipient_model})")
    print(f"Both recalled     : {recall_stats['both_recalled_all_rels']} (in kept rels={recall_stats['both_recalled_kept_rels']})")
    print(f"Kept {len(recall_stats['kept_relations'])} relations (>={100*cfg.min_joint_recall_frac:.1f}%): {recall_stats['kept_relations']}")
    if recall_stats["dropped_relations"]:
        print(f"Dropped ({len(recall_stats['dropped_relations'])}): {recall_stats['dropped_relations']}")

    # 3. Subject Split (60/20/20 by sorted unique subjects)
    print_header("3. SUBJECT SPLIT (60/20/20 BY SUBJECT)")
    split_source = kept_facts if cfg.split_all_kept_subjects else [f for f in kept_facts if f["both_recalled"]]
    splits = split_by_subject(split_source, seed=cfg.seed)
    train_rec_facts = splits["train"]
    train_all_facts = splits["train_all"]
    val_facts = splits["val"]
    test_facts = splits["test"]
    sc = splits["subj_counts"]
    print(
        f"  train: {len(train_rec_facts):4d} recalled (all={len(train_all_facts)}, subj={sc['train']}) | "
        f"val: {len(val_facts):4d} (subj={sc['val']}) | test: {len(test_facts):4d} (subj={sc['test']})"
    )

    if cfg.split_all_kept_subjects:
        # Extract all kept train subjects + val + test in the canonical order so batch
        # padding boundaries match full-split extraction and Fit B can reuse the cache.
        ordered = train_all_facts + val_facts + test_facts
        train_rec_mask = np.array([f.get("both_recalled", True) for f in train_all_facts], dtype=bool)
        idx_train_a = np.nonzero(train_rec_mask)[0]
        n_tr_block = len(train_all_facts)
    else:
        ordered = train_rec_facts + val_facts + test_facts
        idx_train_a = np.arange(len(train_rec_facts), dtype=np.int64)
        n_tr_block = len(train_rec_facts)

    n_va, n_te = len(val_facts), len(test_facts)
    sl_va = slice(n_tr_block, n_tr_block + n_va)
    sl_te = slice(n_tr_block + n_va, n_tr_block + n_va + n_te)

    # 4. Sequential Key Extraction
    print_header("4. SEQUENTIAL KEY EXTRACTION")
    layers_a, keys_a, dim_a = extract_and_cache_keys(
        cfg.donor_model, ordered, cache_dir, cfg.layer_spec, batch_size=cfg.recall_batch_size
    )
    layers_b, keys_b, dim_b = extract_and_cache_keys(
        cfg.recipient_model, ordered, cache_dir, cfg.layer_spec, batch_size=cfg.recall_batch_size
    )
    print(f"Donor layers     ({cfg.donor_model}, d={dim_a}): {layers_a}")
    print(f"Recipient layers ({cfg.recipient_model}, d={dim_b}): {layers_b}")

    # 5. Layer Sweep (Val) & Held-out Evaluation (Test)
    print_header("5. VALIDATION SWEEP & TEST EVALUATION")
    val_pairs = sample_partner_pairs(val_facts, max_partners_per_fact=cfg.max_partners_val, seed=cfg.seed)
    test_pairs = sample_partner_pairs(test_facts, max_partners_per_fact=cfg.max_partners_test, seed=cfg.seed + 1)
    print(f"Val pairs : {len(val_pairs)} | Test pairs: {len(test_pairs)}")

    device, dtype = get_device_dtype()
    model_b, tok_b = load_model_and_tokenizer(cfg.recipient_model, device, dtype)
    val_batches = pretokenize_pair_batches(tok_b, val_facts, val_pairs, cfg.batch_size)
    test_batches = pretokenize_pair_batches(tok_b, test_facts, test_pairs, cfg.batch_size)

    def run_fit(train_idx: np.ndarray, label: str) -> tuple:
        best_val_acc = -1.0
        best_pair = None
        best_map = None
        sweep_grid = []
        for lb in layers_b:
            zb_tr = keys_b[lb][train_idx]
            for la in layers_a:
                za_tr = keys_a[la][train_idx]
                mp = fit_platos_key_map(za_tr, zb_tr)
                mapped_va = apply_platos_key_map(keys_a[la][sl_va], mp)
                h_va = eval_per_pair_vectors(model_b, device, val_batches, mapped_va, lb)
                acc = float(h_va.mean()) if h_va.size else 0.0
                sweep_grid.append({"layer_a": la, "layer_b": lb, "val_transfer_acc": acc, "scale": mp["scale"]})
                if acc > best_val_acc:
                    best_val_acc = acc
                    best_pair = (la, lb)
                    best_map = mp

        best_la, best_lb = best_pair
        print(f"[{label}] Best Val Layers: (l_A={best_la}, l_B={best_lb}) | Val={100*best_val_acc:.2f}% | s={best_map['scale']:.4f}", flush=True)

        za_te, zb_te = keys_a[best_la][sl_te], keys_b[best_lb][sl_te]
        rand_map = fit_random_orthogonal_control(keys_a[best_la][train_idx], keys_b[best_lb][train_idx], seed=cfg.seed + 10)
        shuf_map = fit_shuffled_pairing_control(keys_a[best_la][train_idx], keys_b[best_lb][train_idx], seed=cfg.seed + 20)
        mu_b_te = np.tile(best_map["mu_b"][None, :], (n_te, 1)).astype(np.float32)

        fit_hits = {
            "transfer": eval_per_pair_vectors(model_b, device, test_batches, apply_platos_key_map(za_te, best_map), best_lb),
            "self_swap": eval_per_pair_vectors(model_b, device, test_batches, zb_te, best_lb),
            "random_orth": eval_per_pair_vectors(model_b, device, test_batches, apply_platos_key_map(za_te, rand_map), best_lb),
            "shuffled_pair": eval_per_pair_vectors(model_b, device, test_batches, apply_platos_key_map(za_te, shuf_map), best_lb),
            "mean_key_mu_b": eval_per_pair_vectors(model_b, device, test_batches, mu_b_te, best_lb),
        }
        return best_la, best_lb, best_val_acc, best_map, sweep_grid, fit_hits

    best_la, best_lb, best_val_acc, best_map, sweep_a, hits_a = run_fit(idx_train_a, "Fit A")
    no_swap_hits = eval_per_pair_vectors(model_b, device, test_batches, None, None)
    hits = {"no_swap": no_swap_hits, **hits_a}

    fit_b_info = None
    if fit_b_deviation:
        all_idx = np.arange(len(train_all_facts), dtype=np.int64)
        la_b, lb_b, va_b, mp_b, sweep_b, hits_b = run_fit(all_idx, "Fit B")
        fit_b_info = {
            "best_layers": {"l_a": la_b, "l_b": lb_b, "val_transfer_acc": va_b},
            "map_scale": mp_b["scale"],
            "orth_err": mp_b["orth_err"],
            "sweep": sweep_b,
        }
        for k, v in hits_b.items():
            hits[f"fit_b_{k}"] = v

    del model_b, tok_b, val_batches, test_batches
    release_vram()

    # 6. Sanity Tests at Chosen Layer l_B
    print_header("6. SANITY CHECKS AT SELECTED LAYER")
    sanity = run_sanity_tests(cfg.recipient_model, ordered, layer_b=best_lb, seed=cfg.seed)
    print(f"(a) Self-inject max abs logit diff : {sanity['self_inject_max_abs_logit_diff']:.6e}")
    print(f"(b) Hook modified positions        : {sanity['hook_changed_positions']}")
    print(f"(c) Offset samples verified        : {len(sanity['offset_samples_10'])} facts")

    # 7. Bootstrap Summaries (Pre-exclusion & Post-copy-prone-exclusion)
    all_mask = np.ones(len(test_pairs), dtype=bool)
    copy_flags = [is_copy_prone(f) for f in test_facts]
    clean_mask = np.array([(not copy_flags[i]) and (not copy_flags[j]) for (i, j) in test_pairs], dtype=bool)

    boot_all = fact_cluster_bootstrap(
        hits, test_pairs, test_facts, all_mask,
        min_rel_pairs=cfg.min_rel_pairs_macro, n_resamples=cfg.bootstrap_resamples, seed=cfg.bootstrap_seed,
    )
    boot_clean = fact_cluster_bootstrap(
        hits, test_pairs, test_facts, clean_mask,
        min_rel_pairs=cfg.min_rel_pairs_macro, n_resamples=cfg.bootstrap_resamples, seed=cfg.bootstrap_seed,
    ) if clean_mask.any() else {"total_pairs": 0, "metrics": {}}

    per_rel_all = {nm: summarize_by_relation(arr, test_pairs, test_facts, all_mask) for nm, arr in hits.items()}
    per_rel_clean = {nm: summarize_by_relation(arr, test_pairs, test_facts, clean_mask) for nm, arr in hits.items()}

    elapsed = time.time() - t_start
    print_header("FINAL RESULTS")
    headline = boot_clean if (cfg.exclude_copy_prone and boot_clean["total_pairs"] > 0) else boot_all
    h_label = "POST-EXCLUSION (non-copy-prone)" if headline is boot_clean else "ALL TEST PAIRS"
    print(f"Headline ({h_label}, pairs={headline['total_pairs']}/{len(test_pairs)}):")
    for nm in ("transfer", "self_swap", "random_orth", "shuffled_pair", "mean_key_mu_b", "no_swap"):
        m = headline["metrics"].get(nm, {})
        m_ci = m.get("macro_ci95", [0, 0])
        p_ci = m.get("pooled_ci95", [0, 0])
        print(
            f"  {nm:14s}: {m.get('hits', 0):4d}/{m.get('total', 0):4d} "
            f"macro={100*m.get('macro_acc', 0):6.2f}% [{100*m_ci[0]:5.2f}%, {100*m_ci[1]:5.2f}%] | "
            f"pooled={100*m.get('pooled_acc', 0):6.2f}% [{100*p_ci[0]:5.2f}%, {100*p_ci[1]:5.2f}%]"
        )
    if boot_all["total_pairs"] > 0:
        tr_all = boot_all["metrics"]["transfer"]
        print(
            f"Pre-exclusion (ALL test pairs={boot_all['total_pairs']}): "
            f"pooled={tr_all['hits']}/{tr_all['total']} ({100*tr_all['pooled_acc']:.2f}%) | "
            f"macro={100*tr_all['macro_acc']:.2f}%"
        )
    print(f"Total Runtime: {elapsed:.1f}s")

    out = {
        "tag": tag,
        "donor_model": cfg.donor_model,
        "recipient_model": cfg.recipient_model,
        "seed": cfg.seed,
        "best_layers": {"l_a": best_la, "l_b": best_lb, "val_transfer_acc": best_val_acc},
        "map_scale": best_map["scale"],
        "orth_err": best_map["orth_err"],
        "splits": {
            "train_recalled": len(train_rec_facts),
            "train_all": len(train_all_facts),
            "val_recalled": len(val_facts),
            "test_recalled": len(test_facts),
            "subj_counts": sc,
        },
        "recall_stats": {k: v for k, v in recall_stats.items() if k != "facts"},
        "sanity_tests": sanity,
        "test_pairs_total": len(test_pairs),
        "test_pairs_non_copy_prone": int(clean_mask.sum()),
        "summary_all_pairs": boot_all,
        "summary_non_copy_prone": boot_clean,
        "per_relation_all_pairs": per_rel_all,
        "per_relation_non_copy_prone": per_rel_clean,
        "val_layer_sweep": sweep_a,
        "fit_b_deviation": fit_b_info,
        "elapsed_seconds": elapsed,
    }
    res_path = out_dir / "results.json"
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results -> {res_path}")
    return out


if __name__ == "__main__":
    args = parse_args()
    cfg = resolve_cfg(args)
    run_pipeline(cfg, tag=args.tag, fit_b_deviation=args.fit_b_deviation)
