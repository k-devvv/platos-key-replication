import json
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
import torch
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
from utils import (
    extract_hidden_from_output,
    find_last_subject_token_index,
    get_device_dtype,
    load_model_and_tokenizer,
    model_slug,
    release_vram,
    resolve_decoder_layers,
)


def extract_extra_layers(
    model_id: str,
    facts: List[dict],
    layers_to_extract: List[int],
    cache_dir: Path,
    batch_size: int = 32,
) -> Dict[int, np.ndarray]:
    slug = model_slug(model_id)
    needed = [l for l in layers_to_extract if not (cache_dir / f"{slug}_L{l}.npy").exists()]
    if not needed:
        return {l: np.load(cache_dir / f"{slug}_L{l}.npy") for l in layers_to_extract}

    device, dtype = get_device_dtype()
    model, tok = load_model_and_tokenizer(model_id, device, dtype)
    dec_layers = resolve_decoder_layers(model)

    unpadded_lens, subj_last_pos = [], []
    for f in facts:
        enc_s = tok(f["prompt"], add_special_tokens=True)
        last_idx, _ = find_last_subject_token_index(tok, f["prompt_template"], f["subject"])
        unpadded_lens.append(len(enc_s["input_ids"]))
        subj_last_pos.append(last_idx)

    buffers: Dict[int, List[np.ndarray]] = {l: [] for l in needed}
    batch_capture: Dict[int, torch.Tensor] = {}
    handles = []
    for l in needed:
        def make_hook(li: int):
            def _hook(_m, _i, out):
                batch_capture[li] = extract_hidden_from_output(out).detach()
            return _hook
        handles.append(dec_layers[l].register_forward_hook(make_hook(l)))

    try:
        with torch.inference_mode():
            for start in tqdm(range(0, len(facts), batch_size), desc=f"ExtractExtra[{model_id.split('/')[-1]}]"):
                end = min(len(facts), start + batch_size)
                prompts = [facts[k]["prompt"] for k in range(start, end)]
                enc = tok(prompts, return_tensors="pt", padding=True).to(device)
                seq_len = int(enc["input_ids"].shape[1])
                padded_subj_idx = torch.tensor(
                    [(seq_len - unpadded_lens[k]) + subj_last_pos[k] for k in range(start, end)],
                    device=device,
                    dtype=torch.long,
                )
                row_idx = torch.arange(end - start, device=device, dtype=torch.long)
                batch_capture.clear()
                _ = model(**enc, use_cache=False)
                for l in needed:
                    h = batch_capture[l]
                    buffers[l].append(h[row_idx, padded_subj_idx, :].float().cpu().numpy())
                batch_capture.clear()
                del enc
    finally:
        for h in handles:
            h.remove()

    for l in needed:
        arr = np.concatenate(buffers[l], axis=0).astype(np.float32)
        np.save(cache_dir / f"{slug}_L{l}.npy", arr)

    del model, tok
    release_vram()
    return {l: np.load(cache_dir / f"{slug}_L{l}.npy") for l in layers_to_extract}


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
    ordered_facts = sp["train_all"] + sp["val_rec"] + sp["test_rec"]
    idx_train_rec = sp["train_rec_indices"]
    val_facts = sp["val_rec"]
    test_facts = sp["test_rec"]

    n_tr_all, n_va, n_te = len(sp["train_all"]), len(val_facts), len(test_facts)
    sl_va = slice(n_tr_all, n_tr_all + n_va)
    sl_te = slice(n_tr_all + n_va, n_tr_all + n_va + n_te)

    all_layers = list(range(2, 19))  # 2..18
    keys_a = extract_extra_layers(cfg.donor_model, ordered_facts, all_layers, cache_dir, batch_size=32)
    keys_b = extract_extra_layers(cfg.recipient_model, ordered_facts, all_layers, cache_dir, batch_size=32)
    assert all(keys_a[l].shape[0] == len(ordered_facts) for l in all_layers)
    assert all(keys_b[l].shape[0] == len(ordered_facts) for l in all_layers)

    # Reuse exact 2..12 val sweep for Fit A from results.json, evaluate remaining 168 pairs
    existing_val = {(x["l_a"], x["l_b"]): x for x in full_res["fit_a"]["val_layer_sweep"]}

    val_pairs = sample_partner_pairs(val_facts, max_partners_per_fact=5, seed=cfg.seed)
    test_pairs = sample_partner_pairs(test_facts, max_partners_per_fact=20, seed=cfg.seed + 1)

    device, dtype = get_device_dtype()
    model_b, tok_b = load_model_and_tokenizer(cfg.recipient_model, device, dtype)
    val_batches = pretokenize_pair_batches(tok_b, val_facts, val_pairs, batch_size=64)
    test_batches = pretokenize_pair_batches(tok_b, test_facts, test_pairs, batch_size=64)

    sweep = []
    best_val_acc = -1.0
    best_pair = None

    for lb in tqdm(all_layers, desc="FitA_ValSweep_2to18"):
        zb_tr = keys_b[lb][idx_train_rec]
        for la in all_layers:
            if (la, lb) in existing_val:
                entry = dict(existing_val[(la, lb)])
            else:
                za_tr = keys_a[la][idx_train_rec]
                mp = fit_platos_key_map(za_tr, zb_tr)
                mapped_val = apply_platos_key_map(keys_a[la][sl_va], mp)
                hits, tot, _ = evaluate_pretokenized(model_b, device, val_batches, mapped_val, lb)
                entry = {"l_a": la, "l_b": lb, "val_acc": hits / tot, "hits": hits, "total": tot, "scale": mp["scale"]}
            sweep.append(entry)
            if entry["val_acc"] > best_val_acc:
                best_val_acc = entry["val_acc"]
                best_pair = (la, lb)

    best_la, best_lb = best_pair
    best_map = fit_platos_key_map(keys_a[best_la][idx_train_rec], keys_b[best_lb][idx_train_rec])
    za_te = keys_a[best_la][sl_te]
    zb_te = keys_b[best_lb][sl_te]

    t_hits, t_tot, _ = evaluate_pretokenized(model_b, device, test_batches, apply_platos_key_map(za_te, best_map), best_lb)
    s_hits, s_tot, _ = evaluate_pretokenized(model_b, device, test_batches, zb_te, best_lb)
    rand_mp = fit_random_orthogonal_control(keys_a[best_la][idx_train_rec], keys_b[best_lb][idx_train_rec], seed=cfg.seed + 10)
    r_hits, r_tot, _ = evaluate_pretokenized(model_b, device, test_batches, apply_platos_key_map(za_te, rand_mp), best_lb)
    shuf_mp = fit_shuffled_pairing_control(keys_a[best_la][idx_train_rec], keys_b[best_lb][idx_train_rec], seed=cfg.seed + 20)
    sh_hits, sh_tot, _ = evaluate_pretokenized(model_b, device, test_batches, apply_platos_key_map(za_te, shuf_mp), best_lb)

    del model_b, tok_b, val_batches, test_batches
    release_vram()

    out = {
        "layers_swept": all_layers,
        "best_layers": {"l_a": best_la, "l_b": best_lb, "val_acc": best_val_acc},
        "test_metrics": {
            "transfer_acc": t_hits / t_tot,
            "self_swap_acc": s_hits / s_tot,
            "retention": (t_hits / t_tot) / (s_hits / s_tot) if s_hits else 0.0,
            "random_orth_acc": r_hits / r_tot,
            "shuffled_pair_acc": sh_hits / sh_tot,
        },
        "val_layer_sweep": sweep,
        "elapsed_s": time.time() - t0,
    }
    with open(res_dir / "diag_check5_layers18.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Check 5 Done in {out['elapsed_s']:.1f}s | Best Val: l_A={best_la}, l_B={best_lb} ({100*best_val_acc:.2f}%) | Test Transfer={100*out['test_metrics']['transfer_acc']:.2f}%, Self={100*out['test_metrics']['self_swap_acc']:.2f}%")


if __name__ == "__main__":
    main()
