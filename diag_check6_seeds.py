import json
import time
from typing import List
import numpy as np
from tqdm import tqdm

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

    kept_rels = set(full_res["recall_summary"]["kept_relations"])
    sp42 = split_all_subjects_in_kept_relations(recall_res["facts"], kept_rels, seed=42)
    ordered_42 = sp42["train_all"] + sp42["val_rec"] + sp42["test_rec"]
    case_to_row = {int(f["case_id"]): idx for idx, f in enumerate(ordered_42)}

    layers_2to12 = list(range(2, 13))
    slug_a = model_slug(cfg.donor_model)
    slug_b = model_slug(cfg.recipient_model)
    keys_a = {l: np.load(cache_dir / f"{slug_a}_L{l}.npy") for l in layers_2to12}
    keys_b = {l: np.load(cache_dir / f"{slug_b}_L{l}.npy") for l in layers_2to12}

    device, dtype = get_device_dtype()
    model_b, tok_b = load_model_and_tokenizer(cfg.recipient_model, device, dtype)

    seed_results = []
    # Seed 42 already verified in results.json; run 43 and 44 via identical val sweep (2..12) + test eval
    fa42 = full_res["fit_a"]
    seed_results.append({
        "seed": 42,
        "train_rec": full_res["splits"]["train_recalled_facts"],
        "val_rec": full_res["splits"]["val_recalled_facts"],
        "test_rec": full_res["splits"]["test_recalled_facts"],
        "val_pairs": full_res["val_pairs"],
        "test_pairs": full_res["test_pairs"],
        "l_a": fa42["best_layers"]["l_a"],
        "l_b": fa42["best_layers"]["l_b"],
        "val_acc": fa42["best_layers"]["val_acc"],
        "test_transfer_acc": fa42["test_metrics"]["transfer"]["acc"],
        "test_self_swap_acc": fa42["test_metrics"]["self_swap"]["acc"],
        "retention": fa42["test_metrics"]["retention"],
        "random_orth_acc": fa42["test_metrics"]["random_orth"]["acc"],
        "shuffled_pair_acc": fa42["test_metrics"]["shuffled_pair"]["acc"],
    })

    for seed in (43, 44):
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

        seed_results.append({
            "seed": seed,
            "train_rec": len(tr_rec_facts),
            "val_rec": len(va_facts),
            "test_rec": len(te_facts),
            "val_pairs": len(val_pairs),
            "test_pairs": len(test_pairs),
            "l_a": best_la,
            "l_b": best_lb,
            "val_acc": best_val_acc,
            "test_transfer_acc": t_hits / t_tot,
            "test_self_swap_acc": s_hits / s_tot,
            "retention": (t_hits / t_tot) / (s_hits / s_tot) if s_hits else 0.0,
            "random_orth_acc": r_hits / r_tot,
            "shuffled_pair_acc": sh_hits / sh_tot,
        })

    del model_b, tok_b
    release_vram()

    accs = [r["test_transfer_acc"] for r in seed_results]
    out = {
        "seeds": seed_results,
        "summary": {
            "mean": float(np.mean(accs)),
            "std": float(np.std(accs)),
            "min": float(np.min(accs)),
            "max": float(np.max(accs)),
        },
        "elapsed_s": time.time() - t0,
    }
    with open(res_dir / "diag_check6_seeds.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Check 6 Done in {out['elapsed_s']:.1f}s | Seeds 42/43/44 Transfer Acc: {[round(100*a, 2) for a in accs]} | mean={100*out['summary']['mean']:.2f}% std={100*out['summary']['std']:.2f}%")


if __name__ == "__main__":
    main()
