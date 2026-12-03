import json
import os
import time
import numpy as np
from tqdm import tqdm

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from config import PipelineConfig, ensure_d_env
ensure_d_env()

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
from utils import get_device_dtype, load_model_and_tokenizer, model_slug, release_vram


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

    kept_rels = set(full_res["recall_summary"]["kept_relations"])
    sp42 = split_all_subjects_in_kept_relations(recall_res["facts"], kept_rels, seed=42)
    ordered_42 = sp42["train_all"] + sp42["val_rec"] + sp42["test_rec"]
    case_to_row = {int(f["case_id"]): idx for idx, f in enumerate(ordered_42)}

    layers_2to12 = list(range(2, 13))
    slug_a = model_slug(cfg.donor_model)
    slug_b = model_slug(cfg.recipient_model)
    keys_a = {l: np.load(cache_dir / f"{slug_a}_L{l}.npy") for l in layers_2to12}
    keys_b = {l: np.load(cache_dir / f"{slug_b}_L{l}.npy") for l in layers_2to12}

    # Precompute test case_id sets for seeds 42..49 to verify every split is genuinely rebuilt
    test_id_sets = {}
    for s in range(42, 50):
        sp_s = split_all_subjects_in_kept_relations(recall_res["facts"], kept_rels, seed=s)
        test_id_sets[s] = {int(f["case_id"]) for f in sp_s["test_rec"]}

    # Check if diag_seeds_45_49.json already has some completed seeds (for safe resume)
    out_path = res_dir / "diag_seeds_45_49.json"
    existing_by_seed = {}
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            prev_out = json.load(f)
        for item in prev_out.get("seeds_45_49", []):
            existing_by_seed[int(item["seed"])] = item
    else:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"seeds_45_49": []}, f)

    # Seed 42..44 from previous runs
    seed_results_all = []
    for item in seeds_prev["seeds"]:
        seed_results_all.append(item)

    device, dtype = get_device_dtype()
    model_b, tok_b = load_model_and_tokenizer(cfg.recipient_model, device, dtype)

    seeds_45_49_results = []
    for seed in (45, 46, 47, 48, 49):
        if seed in existing_by_seed:
            seeds_45_49_results.append(existing_by_seed[seed])
            continue

        s_t0 = time.time()
        sp = split_all_subjects_in_kept_relations(recall_res["facts"], kept_rels, seed=seed)
        tr_rec_facts = [sp["train_all"][i] for i in sp["train_rec_indices"]]
        va_facts = sp["val_rec"]
        te_facts = sp["test_rec"]

        tr_rows = np.array([case_to_row[int(f["case_id"])] for f in tr_rec_facts], dtype=np.int64)
        va_rows = np.array([case_to_row[int(f["case_id"])] for f in va_facts], dtype=np.int64)
        te_rows = np.array([case_to_row[int(f["case_id"])] for f in te_facts], dtype=np.int64)

        val_pairs = sample_partner_pairs(va_facts, max_partners_per_fact=5, seed=seed)
        test_pairs = sample_partner_pairs(te_facts, max_partners_per_fact=20, seed=seed + 1)
        val_batches = pretokenize_pair_batches(tok_b, va_facts, val_pairs, batch_size=64)
        test_batches = pretokenize_pair_batches(tok_b, te_facts, test_pairs, batch_size=64)

        best_val_acc = -1.0
        best_pair = None
        best_map = None
        for lb in tqdm(layers_2to12, desc=f"Seed{seed}_ValSweep"):
            zb_tr = keys_b[lb][tr_rows]
            for la in layers_2to12:
                za_tr = keys_a[la][tr_rows]
                mp = fit_platos_key_map(za_tr, zb_tr)
                mapped_val = apply_platos_key_map(keys_a[la][va_rows], mp)
                hits, tot, _ = evaluate_pretokenized(model_b, device, val_batches, mapped_val, lb)
                acc = hits / tot if tot else 0.0
                if acc > best_val_acc:
                    best_val_acc = acc
                    best_pair = (la, lb)
                    best_map = mp

        best_la, best_lb = best_pair
        za_te = keys_a[best_la][te_rows]
        zb_te = keys_b[best_lb][te_rows]
        t_hits, t_tot, _ = evaluate_pretokenized(model_b, device, test_batches, apply_platos_key_map(za_te, best_map), best_lb)
        s_hits, s_tot, _ = evaluate_pretokenized(model_b, device, test_batches, zb_te, best_lb)
        rand_mp = fit_random_orthogonal_control(keys_a[best_la][tr_rows], keys_b[best_lb][tr_rows], seed=seed + 10)
        r_hits, r_tot, _ = evaluate_pretokenized(model_b, device, test_batches, apply_platos_key_map(za_te, rand_mp), best_lb)
        shuf_mp = fit_shuffled_pairing_control(keys_a[best_la][tr_rows], keys_b[best_lb][tr_rows], seed=seed + 20)
        sh_hits, sh_tot, _ = evaluate_pretokenized(model_b, device, test_batches, apply_platos_key_map(za_te, shuf_mp), best_lb)

        rec = {
            "seed": seed,
            "train_rec": len(tr_rec_facts),
            "val_rec": len(va_facts),
            "test_rec": len(te_facts),
            "val_pairs": len(val_pairs),
            "test_pairs": len(test_pairs),
            "l_a": best_la,
            "l_b": best_lb,
            "val_acc": best_val_acc,
            "transfer_hits": t_hits,
            "transfer_total": t_tot,
            "test_transfer_acc": t_hits / t_tot,
            "self_swap_hits": s_hits,
            "self_swap_total": s_tot,
            "test_self_swap_acc": s_hits / s_tot,
            "retention": (t_hits / t_tot) / (s_hits / s_tot) if s_hits else 0.0,
            "random_orth_acc": r_hits / r_tot,
            "shuffled_pair_acc": sh_hits / sh_tot,
            "seed_elapsed_s": time.time() - s_t0,
        }
        seeds_45_49_results.append(rec)
        print(
            f"[Seed {seed}] layers=({best_la},{best_lb}) | val={100*best_val_acc:.2f}% | "
            f"test={t_hits}/{t_tot} ({100*rec['test_transfer_acc']:.2f}%) | "
            f"self={s_hits}/{s_tot} ({100*rec['test_self_swap_acc']:.2f}%) | "
            f"rand={100*rec['random_orth_acc']:.2f}% shuf={100*rec['shuffled_pair_acc']:.2f}%",
            flush=True,
        )

        # Save incremental checkpoint after each seed
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"seeds_45_49": seeds_45_49_results, "elapsed_s": time.time() - t0}, f, indent=2)

    del model_b, tok_b
    release_vram()

    # Combine all 8 seeds (42..49)
    all_8 = seed_results_all + seeds_45_49_results
    accs_8 = [r["test_transfer_acc"] for r in all_8]

    overlap_matrix = {}
    for sa in range(42, 50):
        overlap_matrix[str(sa)] = {str(sb): len(test_id_sets[sa] & test_id_sets[sb]) for sb in range(42, 50)}

    final_out = {
        "seeds_45_49": seeds_45_49_results,
        "all_8_seeds": all_8,
        "summary_8_seeds": {
            "mean": float(np.mean(accs_8)),
            "std_ddof0": float(np.std(accs_8, ddof=0)),
            "std_ddof1": float(np.std(accs_8, ddof=1)),
            "min": float(np.min(accs_8)),
            "max": float(np.max(accs_8)),
        },
        "test_fact_id_overlap_matrix": overlap_matrix,
        "elapsed_s": time.time() - t0,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(final_out, f, indent=2)

    print("\n=== ALL 8 SEEDS (42..49) FIT A SUMMARY ===", flush=True)
    for r in all_8:
        hits_str = f"{r['transfer_hits']}/{r['transfer_total']}" if "transfer_hits" in r else f"~/{r['test_pairs']}"
        print(f"Seed {r['seed']}: tr={r['train_rec']} va={r['val_rec']} te={r['test_rec']} | L=({r['l_a']},{r['l_b']}) | val={100*r['val_acc']:.2f}% | test={hits_str} ({100*r['test_transfer_acc']:.2f}%) | self={100*r['test_self_swap_acc']:.2f}%")
    print(
        f"Mean={100*final_out['summary_8_seeds']['mean']:.2f}% | "
        f"Std(pop)={100*final_out['summary_8_seeds']['std_ddof0']:.2f}% | "
        f"Std(sample)={100*final_out['summary_8_seeds']['std_ddof1']:.2f}% | "
        f"Range=[{100*final_out['summary_8_seeds']['min']:.2f}%, {100*final_out['summary_8_seeds']['max']:.2f}%]",
        flush=True,
    )


if __name__ == "__main__":
    main()
