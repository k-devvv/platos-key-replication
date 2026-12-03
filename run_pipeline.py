import argparse
import json
import time
from typing import Optional

from config import PipelineConfig, ensure_d_env
ensure_d_env()

from build_dataset import load_counterfact_facts, split_by_subject
from evaluate_swap import build_swap_pairs, evaluate_injected_keys
from extract_keys import extract_and_cache_keys
from fit_map import (
    apply_platos_key_map,
    fit_platos_key_map,
    fit_random_orthogonal_control,
    fit_shuffled_pairing_control,
)
from recall_filter import run_recall_filter
from sanity_checks import run_sanity_tests
from utils import get_device_dtype, load_model_and_tokenizer, release_vram

def print_header(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}", flush=True)

def run(cfg: PipelineConfig, target_facts: Optional[int], tag: str) -> dict:
    t_start = time.time()
    out_dir = cfg.results_dir / tag
    cache_dir = cfg.cache_dir / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dataset
    print_header("1. FACTS DATASET")
    raw_facts, raw_rel_counts = load_counterfact_facts(cfg, target_facts=target_facts, seed=cfg.seed)
    print(f"Source: {cfg.counterfact_url}")
    print(f"Selected candidate facts: {len(raw_facts)} across {len(raw_rel_counts)} relations")
    for r in sorted(raw_rel_counts):
        print(f"  {r:6s}: {raw_rel_counts[r]}")

    # 2. Recall Filter
    print_header("2. RECALL FILTER (BOTH MODELS)")
    t_rec = time.time()
    recalled_facts, recall_stats = run_recall_filter(
        cfg.donor_model, cfg.recipient_model, raw_facts, batch_size=cfg.batch_size_eval
    )
    print(f"Candidates        : {recall_stats['total_candidates']}")
    print(f"Donor recalled    : {recall_stats['donor_recalled']} ({cfg.donor_model})")
    print(f"Recipient recalled: {recall_stats['recipient_recalled']} ({cfg.recipient_model})")
    print(f"BOTH recalled     : {recall_stats['both_recalled']} (elapsed={time.time() - t_rec:.1f}s)")
    print("Per-relation recall:")
    print(f"  {'Rel':6s} {'Cand':>6s} {'Donor':>7s} {'Recip':>7s} {'Both':>6s}")
    for r in sorted(recall_stats["per_relation"]):
        d = recall_stats["per_relation"][r]
        print(f"  {r:6s} {d['total']:6d} {d['donor']:7d} {d['recipient']:7d} {d['both']:6d}")

    # 3. Subject Split
    print_header("3. SUBJECT SPLIT (60/20/20 BY SUBJECT)")
    splits = split_by_subject(recalled_facts, seed=cfg.seed)
    split_subj_counts = {k: len({f["subject"] for f in v}) for k, v in splits.items()}
    for k in ("train", "val", "test"):
        print(f"  {k:5s}: {len(splits[k]):4d} facts | {split_subj_counts[k]:4d} unique subjects")

    s_tr = {f["subject"] for f in splits["train"]}
    s_va = {f["subject"] for f in splits["val"]}
    s_te = {f["subject"] for f in splits["test"]}
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "Subject leakage!"

    ordered_facts = splits["train"] + splits["val"] + splits["test"]
    n_tr, n_va, n_te = len(splits["train"]), len(splits["val"]), len(splits["test"])
    sl_tr = slice(0, n_tr)
    sl_va = slice(n_tr, n_tr + n_va)
    sl_te = slice(n_tr + n_va, n_tr + n_va + n_te)

    # 4. Key Extraction (must run sanity test before or after extracting keys)
    print_header("4. KEY EXTRACTION (SEQUENTIAL ONE-PASS)")
    t_ext = time.time()
    layers_a, keys_a, dim_a = extract_and_cache_keys(
        cfg.donor_model,
        ordered_facts,
        cache_dir,
        batch_size=cfg.batch_size_eval,
        layer_min_frac=cfg.layer_min_frac,
        layer_max_frac=cfg.layer_max_frac,
        layer_step=cfg.layer_step,
    )
    layers_b, keys_b, dim_b = extract_and_cache_keys(
        cfg.recipient_model,
        ordered_facts,
        cache_dir,
        batch_size=cfg.batch_size_eval,
        layer_min_frac=cfg.layer_min_frac,
        layer_max_frac=cfg.layer_max_frac,
        layer_step=cfg.layer_step,
    )
    print(f"Donor layers     ({cfg.donor_model}, d={dim_a}): {layers_a}")
    print(f"Recipient layers ({cfg.recipient_model}, d={dim_b}): {layers_b}")
    print(f"Key extraction complete in {time.time() - t_ext:.1f}s")

    # 5. Sanity Tests
    print_header("5. SANITY TESTS")
    mid_lb = layers_b[len(layers_b) // 2]
    sanity = run_sanity_tests(cfg.recipient_model, ordered_facts, layer_b=mid_lb, seed=cfg.seed)
    print(f"Tested layer_b={sanity['layer_b_tested']} prompt={sanity['test_fact_prompt']!r} pos={sanity['target_pos']}/{sanity['seq_len']}")
    print(f"(a) Self-injection same-subject max_abs_logit_diff = {sanity['self_inject_max_abs_logit_diff']:.6e}")
    print(f"(b) Hook modified positions (asserted len==1): {sanity['hook_changed_positions']}")
    print("(c) 10 random facts offset_mapping subject token decode:")
    for idx_s, s in enumerate(sanity["offset_samples_10"], 1):
        print(
            f"  [{idx_s:2d}] subj={s['subject']!r:24s} -> idxs={s['token_indices']} "
            f"last={s['last_index']}/{s['seq_len']} span={s['decoded_span']!r} "
            f"last_tok={s['decoded_last_token']!r}"
        )

    # 6. Validation Layer Sweep + Held-Out Test Evaluation
    print_header("6. LAYER SWEEP ON VAL & HELD-OUT TEST EVALUATION")
    val_facts = splits["val"]
    test_facts = splits["test"]
    val_pairs = build_swap_pairs(val_facts, max_pairs_per_rel=cfg.max_pairs_per_rel_val, seed=cfg.seed)
    test_pairs = build_swap_pairs(test_facts, max_pairs_per_rel=cfg.max_pairs_per_rel_test, seed=cfg.seed + 1)
    print(f"Val swap pairs : {len(val_pairs)}")
    print(f"Test swap pairs: {len(test_pairs)}")

    device, dtype = get_device_dtype()
    model_b, tok_b = load_model_and_tokenizer(cfg.recipient_model, device, dtype)

    sweep_grid = []
    best_pair = None
    best_val_acc = -1.0
    best_map = None

    for lb in layers_b:
        zb_tr = keys_b[lb][sl_tr]
        for la in layers_a:
            za_tr = keys_a[la][sl_tr]
            mapping = fit_platos_key_map(za_tr, zb_tr)
            mapped_val = apply_platos_key_map(keys_a[la][sl_va], mapping)
            val_acc, _ = evaluate_injected_keys(
                model_b, tok_b, device, val_facts, val_pairs, mapped_val, lb, batch_size=cfg.batch_size_eval
            )
            sweep_grid.append({
                "layer_a": la,
                "layer_b": lb,
                "val_transfer_acc": val_acc,
                "scale": mapping["scale"],
                "orth_err": mapping["orth_err"],
            })
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_pair = (la, lb)
                best_map = mapping

    print("\nValidation Layer Sweep Grid (Transfer Accuracy %):")
    header = "  l_B\\l_A | " + " | ".join(f"{la:>5d}" for la in layers_a)
    print(header)
    print("  " + "-" * (len(header) - 2))
    acc_lookup = {(g["layer_a"], g["layer_b"]): g["val_transfer_acc"] for g in sweep_grid}
    for lb in layers_b:
        row_vals = " | ".join(f"{100.0 * acc_lookup[(la, lb)]:5.1f}" for la in layers_a)
        print(f"  {lb:7d} | {row_vals}")

    best_la, best_lb = best_pair
    print(f"\nBest Val Layers: (l_A={best_la}, l_B={best_lb}) | Val Transfer Acc = {100.0 * best_val_acc:.2f}%")

    za_test = keys_a[best_la][sl_te]
    zb_test = keys_b[best_lb][sl_te]

    mapped_test = apply_platos_key_map(za_test, best_map)
    test_transfer_acc, test_transfer_rel = evaluate_injected_keys(
        model_b, tok_b, device, test_facts, test_pairs, mapped_test, best_lb, batch_size=cfg.batch_size_eval
    )
    self_swap_acc, self_swap_rel = evaluate_injected_keys(
        model_b, tok_b, device, test_facts, test_pairs, zb_test, best_lb, batch_size=cfg.batch_size_eval
    )

    rand_map = fit_random_orthogonal_control(keys_a[best_la][sl_tr], keys_b[best_lb][sl_tr], seed=cfg.seed + 10)
    mapped_rand = apply_platos_key_map(za_test, rand_map)
    rand_acc, _ = evaluate_injected_keys(
        model_b, tok_b, device, test_facts, test_pairs, mapped_rand, best_lb, batch_size=cfg.batch_size_eval
    )

    shuf_map = fit_shuffled_pairing_control(keys_a[best_la][sl_tr], keys_b[best_lb][sl_tr], seed=cfg.seed + 20)
    mapped_shuf = apply_platos_key_map(za_test, shuf_map)
    shuf_acc, _ = evaluate_injected_keys(
        model_b, tok_b, device, test_facts, test_pairs, mapped_shuf, best_lb, batch_size=cfg.batch_size_eval
    )

    del model_b, tok_b
    release_vram()

    retention = (test_transfer_acc / self_swap_acc) if self_swap_acc > 0 else 0.0
    total_elapsed = time.time() - t_start

    print_header("FINAL TEST RESULTS")
    print(f"Best Layers (from val): donor l_A={best_la} (d={dim_a}), recipient l_B={best_lb} (d={dim_b})")
    print(f"Global Scale s        : {best_map['scale']:.4f} | SVD orthogonality err: {best_map['orth_err']:.2e}")
    print(f"Transfer Accuracy     : {100.0 * test_transfer_acc:6.2f}%  ({int(round(test_transfer_acc * len(test_pairs)))}/{len(test_pairs)})")
    print(f"Self-Swap Ceiling     : {100.0 * self_swap_acc:6.2f}%  ({int(round(self_swap_acc * len(test_pairs)))}/{len(test_pairs)})")
    print(f"Retention (Trans/Self): {100.0 * retention:6.2f}%")
    print(f"Random Orth Control   : {100.0 * rand_acc:6.2f}%")
    print(f"Shuffled-Pair Control : {100.0 * shuf_acc:6.2f}%")
    print("\nPer-Relation Test Breakdown:")
    print(f"  {'Rel':6s} {'Pairs':>6s} {'Transfer%':>10s} {'SelfSwap%':>10s} {'Retent%':>9s}")
    per_rel_summary = {}
    for rel in sorted(test_transfer_rel):
        tr_r = test_transfer_rel[rel]
        ss_r = self_swap_rel.get(rel, {"acc": 0.0, "total": 0})
        ret_r = (tr_r["acc"] / ss_r["acc"]) if ss_r["acc"] > 0 else 0.0
        per_rel_summary[rel] = {
            "pairs": tr_r["total"],
            "transfer_acc": tr_r["acc"],
            "self_swap_acc": ss_r["acc"],
            "retention": ret_r,
        }
        print(
            f"  {rel:6s} {tr_r['total']:6d} "
            f"{100.0 * tr_r['acc']:9.2f}% {100.0 * ss_r['acc']:9.2f}% {100.0 * ret_r:8.2f}%"
        )
    print(f"\nTotal Runtime: {total_elapsed:.1f}s")

    results = {
        "tag": tag,
        "donor_model": cfg.donor_model,
        "recipient_model": cfg.recipient_model,
        "dataset_source": cfg.counterfact_url,
        "raw_relation_counts": raw_rel_counts,
        "recall": recall_stats,
        "splits": {
            "train_facts": n_tr,
            "val_facts": n_va,
            "test_facts": n_te,
            "train_subjects": split_subj_counts["train"],
            "val_subjects": split_subj_counts["val"],
            "test_subjects": split_subj_counts["test"],
        },
        "candidate_layers": {"donor": layers_a, "recipient": layers_b},
        "sanity_tests": {
            "layer_b_tested": sanity["layer_b_tested"],
            "self_inject_max_abs_logit_diff": sanity["self_inject_max_abs_logit_diff"],
            "hook_changed_positions": sanity["hook_changed_positions"],
            "target_pos": sanity["target_pos"],
            "offset_samples_10": sanity["offset_samples_10"],
        },
        "val_pairs": len(val_pairs),
        "test_pairs": len(test_pairs),
        "best_layers": {"l_a": best_la, "l_b": best_lb, "val_transfer_acc": best_val_acc},
        "map_diagnostics": {"scale": best_map["scale"], "orth_err": best_map["orth_err"]},
        "test_metrics": {
            "transfer_acc": test_transfer_acc,
            "self_swap_acc": self_swap_acc,
            "retention": retention,
            "random_orth_control_acc": rand_acc,
            "shuffled_pair_control_acc": shuf_acc,
        },
        "per_relation_test": per_rel_summary,
        "val_layer_sweep": sweep_grid,
        "elapsed_seconds": total_elapsed,
    }

    res_file = out_dir / "results.json"
    with open(res_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results -> {res_file}")
    return results

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--donor", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--recipient", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--target-facts", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--tag", default="pilot_300")
    args = p.parse_args()

    cfg = PipelineConfig(
        donor_model=args.donor,
        recipient_model=args.recipient,
        batch_size_eval=args.batch_size,
    )
    run(cfg, target_facts=(args.target_facts if args.target_facts > 0 else None), tag=args.tag)
