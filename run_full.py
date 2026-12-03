import argparse
import collections
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config import PipelineConfig, ensure_d_env
ensure_d_env()

import numpy as np
import torch
from tqdm import tqdm

from extract_keys import extract_and_cache_keys
from fit_map import (
    apply_platos_key_map,
    fit_platos_key_map,
    fit_random_orthogonal_control,
    fit_shuffled_pairing_control,
)
from full_recall_stage import stage_recall_all
from recall_filter import first_answer_token_id
from sanity_checks import run_sanity_tests
from utils import (
    extract_hidden_from_output,
    find_last_subject_token_index,
    get_device_dtype,
    load_model_and_tokenizer,
    replace_hidden_in_output,
    resolve_decoder_layers,
    release_vram,
)


def wilson_ci(hits: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = hits / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / total + z2 / (4.0 * total * total))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def sample_partner_pairs(
    facts: List[dict],
    max_partners_per_fact: int = 20,
    seed: int = 42,
) -> List[Tuple[int, int]]:
    """For each fact i, sample up to `max_partners_per_fact` partner facts j (same relation, different answer)."""
    by_rel = collections.defaultdict(list)
    for idx, f in enumerate(facts):
        by_rel[f["relation"]].append(idx)

    rng = random.Random(seed)
    pairs: List[Tuple[int, int]] = []
    for rel in sorted(by_rel):
        idxs = by_rel[rel]
        for i in idxs:
            ans_i = facts[i]["answer"].strip().lower()
            cands = [j for j in idxs if j != i and facts[j]["answer"].strip().lower() != ans_i]
            if len(cands) > max_partners_per_fact:
                cands = rng.sample(cands, max_partners_per_fact)
            for j in cands:
                pairs.append((i, j))
    return pairs


def pretokenize_pair_batches(tokenizer, facts: List[dict], pairs: List[Tuple[int, int]], batch_size: int):
    ans_tok_ids = [first_answer_token_id(tokenizer, f["answer"]) for f in facts]
    orig_lens, orig_subj_pos = [], []
    for f in facts:
        enc_s = tokenizer(f["prompt"], add_special_tokens=True)
        last_idx, _ = find_last_subject_token_index(tokenizer, f["prompt_template"], f["subject"])
        orig_lens.append(len(enc_s["input_ids"]))
        orig_subj_pos.append(last_idx)

    batches = []
    for start in range(0, len(pairs), batch_size):
        bp = pairs[start : start + batch_size]
        prompts_i = [facts[i]["prompt"] for (i, _) in bp]
        enc = tokenizer(prompts_i, return_tensors="pt", padding=True)
        seq_len = int(enc["input_ids"].shape[1])
        pos_list = [(seq_len - orig_lens[i]) + orig_subj_pos[i] for (i, _) in bp]
        j_list = [j for (_, j) in bp]
        t_list = [ans_tok_ids[j] for j in j_list]
        rel_list = [facts[i]["relation"] for (i, _) in bp]
        batches.append({
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "pos": torch.tensor(pos_list, dtype=torch.long),
            "j": np.array(j_list, dtype=np.int64),
            "target_ids": t_list,
            "rels": rel_list,
        })
    return batches


def evaluate_pretokenized(
    model,
    device: torch.device,
    batches: list,
    keys_for_j: np.ndarray,
    layer_b: int,
    per_rel_stats: bool = False,
) -> Tuple[int, int, Dict[str, dict]]:
    total = sum(len(b["target_ids"]) for b in batches)
    if total == 0:
        return 0, 0, {}

    layers = resolve_decoder_layers(model)
    target_layer = layers[layer_b]
    inject_state = {"vecs": None, "pos": None}

    def swap_hook(_m, _i, out):
        h = extract_hidden_from_output(out)
        patched = h.clone()
        vecs = inject_state["vecs"].to(device=patched.device, dtype=patched.dtype)
        pos = inject_state["pos"]
        row_ids = torch.arange(patched.shape[0], device=patched.device, dtype=torch.long)
        patched[row_ids, pos, :] = vecs
        return replace_hidden_in_output(out, patched)

    handle = target_layer.register_forward_hook(swap_hook)
    hits = 0
    per_rel = collections.defaultdict(lambda: {"hits": 0, "total": 0})
    try:
        with torch.inference_mode():
            for b in batches:
                inject_state["pos"] = b["pos"].to(device)
                inject_state["vecs"] = torch.from_numpy(keys_for_j[b["j"]])
                out = model(
                    input_ids=b["input_ids"].to(device),
                    attention_mask=b["attention_mask"].to(device),
                    use_cache=False,
                )
                preds = out.logits[:, -1, :].argmax(dim=-1).tolist()
                if per_rel_stats:
                    for rel, p_tok, t_tok in zip(b["rels"], preds, b["target_ids"]):
                        ok = int(p_tok == t_tok)
                        hits += ok
                        per_rel[rel]["hits"] += ok
                        per_rel[rel]["total"] += 1
                else:
                    for p_tok, t_tok in zip(preds, b["target_ids"]):
                        hits += int(p_tok == t_tok)
                del out
    finally:
        handle.remove()

    rel_out = {}
    if per_rel_stats:
        for r, d in sorted(per_rel.items()):
            ci = wilson_ci(d["hits"], d["total"])
            rel_out[r] = {
                "hits": d["hits"],
                "total": d["total"],
                "acc": d["hits"] / d["total"] if d["total"] else 0.0,
                "ci95": [ci[0], ci[1]],
            }
    return hits, total, rel_out


def split_all_subjects_in_kept_relations(facts: List[dict], kept_rels: set, seed: int = 42):
    kept_facts = [f for f in facts if f["relation"] in kept_rels]
    subjects = sorted({f["subject"] for f in kept_facts})
    rng = random.Random(seed)
    rng.shuffle(subjects)
    n = len(subjects)
    n_tr = int(round(0.60 * n))
    n_va = int(round(0.20 * n))
    s_tr = set(subjects[:n_tr])
    s_va = set(subjects[n_tr : n_tr + n_va])
    s_te = set(subjects[n_tr + n_va :])
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te)

    train_all, train_rec_rel_idx = [], []
    val_rec, test_rec = [], []
    for f in kept_facts:
        s = f["subject"]
        if s in s_tr:
            if f["both_recalled"]:
                train_rec_rel_idx.append(len(train_all))
            train_all.append(f)
        elif s in s_va and f["both_recalled"]:
            val_rec.append(f)
        elif s in s_te and f["both_recalled"]:
            test_rec.append(f)
    return {
        "kept_total": len(kept_facts),
        "kept_subjects": n,
        "train_all": train_all,
        "train_rec_indices": np.array(train_rec_rel_idx, dtype=np.int64),
        "val_rec": val_rec,
        "test_rec": test_rec,
        "subj_counts": {"train": len(s_tr), "val": len(s_va), "test": len(s_te)},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--val-max-partners", type=int, default=5)
    p.add_argument("--test-max-partners", type=int, default=20)
    args = p.parse_args()

    t0 = time.time()
    cfg = PipelineConfig(batch_size_eval=args.batch_size)
    tag = "full"
    out_dir = cfg.results_dir / tag
    cache_dir = cfg.cache_dir / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Full CounterFact Recall + <5% drop rule
    recall_res = stage_recall_all(cfg, tag=tag, batch_size=32)
    kept_rels, dropped_rels = set(), []
    per_rel_recall_table = {}
    for r, d in sorted(recall_res["per_relation"].items(), key=lambda kv: -kv[1]["both"] / max(1, kv[1]["total"])):
        joint_rate = d["both"] / d["total"] if d["total"] else 0.0
        keep = joint_rate >= 0.05
        if keep:
            kept_rels.add(r)
        else:
            dropped_rels.append(r)
        per_rel_recall_table[r] = {**d, "joint_rate": joint_rate, "kept": keep}

    print(f"[Full] Kept {len(kept_rels)} relations (>=5%): {sorted(kept_rels)}", flush=True)
    print(f"[Full] Dropped {len(dropped_rels)} relations (<5%): {dropped_rels}", flush=True)

    # 2. Subject-level 60/20/20 split on all kept-relation subjects
    sp = split_all_subjects_in_kept_relations(recall_res["facts"], kept_rels, seed=cfg.seed)
    train_all = sp["train_all"]
    idx_train_rec = sp["train_rec_indices"]
    val_facts = sp["val_rec"]
    test_facts = sp["test_rec"]
    print(
        f"[Splits] train_all={len(train_all)} (recalled={len(idx_train_rec)}, subjects={sp['subj_counts']['train']}) | "
        f"val_recalled={len(val_facts)} (subjects={sp['subj_counts']['val']}) | "
        f"test_recalled={len(test_facts)} (subjects={sp['subj_counts']['test']})",
        flush=True,
    )

    ordered_facts = train_all + val_facts + test_facts
    n_tr_all = len(train_all)
    n_va = len(val_facts)
    n_te = len(test_facts)
    sl_va = slice(n_tr_all, n_tr_all + n_va)
    sl_te = slice(n_tr_all + n_va, n_tr_all + n_va + n_te)

    # 3. Extract keys ONCE per layer across layers 2..12 on both models
    # Candidate range: 2..12 step 1 via min_frac=2/23..12/23? Specify exact layers [2..12] directly!
    # Check 0.5B has 24 layers and 1.5B has 28 layers, so layers 2..12 exist on both.
    target_layers = list(range(2, 13))
    print(f"\n[Extract] Sweeping layers {target_layers} on {cfg.donor_model} and {cfg.recipient_model}...", flush=True)
    # Use extract_and_cache_keys with exact layers via explicit loop/helper
    layers_a, keys_a, dim_a = extract_and_cache_keys(
        cfg.donor_model, ordered_facts, cache_dir,
        batch_size=32, layer_min_frac=2/23, layer_max_frac=12/23, layer_step=1,
    )
    layers_b, keys_b, dim_b = extract_and_cache_keys(
        cfg.recipient_model, ordered_facts, cache_dir,
        batch_size=32, layer_min_frac=2/27, layer_max_frac=12/27, layer_step=1,
    )
    print(f"[Extract] Donor layers={layers_a} (d={dim_a}) | Recipient layers={layers_b} (d={dim_b})", flush=True)

    # 4. Build val and test pairs & pretokenize once
    val_pairs = sample_partner_pairs(val_facts, max_partners_per_fact=args.val_max_partners, seed=cfg.seed)
    test_pairs = sample_partner_pairs(test_facts, max_partners_per_fact=args.test_max_partners, seed=cfg.seed + 1)
    print(f"[Pairs] Val pairs={len(val_pairs)} (<= {args.val_max_partners}/fact) | Test pairs={len(test_pairs)} (<= {args.test_max_partners}/fact)", flush=True)

    device, dtype = get_device_dtype()
    model_b, tok_b = load_model_and_tokenizer(cfg.recipient_model, device, dtype)
    val_batches = pretokenize_pair_batches(tok_b, val_facts, val_pairs, batch_size=args.batch_size)
    test_batches = pretokenize_pair_batches(tok_b, test_facts, test_pairs, batch_size=args.batch_size)

    def run_fit_experiment(name: str, train_indices: np.ndarray) -> dict:
        print(f"\n=== RUNNING FIT {name} (N_train={len(train_indices)}) ===", flush=True)
        t_fit = time.time()
        sweep = []
        best_val_acc = -1.0
        best_pair = None
        best_map = None

        for lb in tqdm(layers_b, desc=f"ValSweep[{name}]"):
            zb_tr = keys_b[lb][train_indices]
            for la in layers_a:
                za_tr = keys_a[la][train_indices]
                mp = fit_platos_key_map(za_tr, zb_tr)
                mapped_val = apply_platos_key_map(keys_a[la][sl_va], mp)
                hits, tot, _ = evaluate_pretokenized(model_b, device, val_batches, mapped_val, lb, per_rel_stats=False)
                acc = hits / tot if tot else 0.0
                sweep.append({"l_a": la, "l_b": lb, "val_acc": acc, "hits": hits, "total": tot, "scale": mp["scale"]})
                if acc > best_val_acc:
                    best_val_acc = acc
                    best_pair = (la, lb)
                    best_map = mp

        best_la, best_lb = best_pair
        za_te = keys_a[best_la][sl_te]
        zb_te = keys_b[best_lb][sl_te]

        mapped_te = apply_platos_key_map(za_te, best_map)
        t_hits, t_tot, t_rel = evaluate_pretokenized(model_b, device, test_batches, mapped_te, best_lb, per_rel_stats=True)
        s_hits, s_tot, s_rel = evaluate_pretokenized(model_b, device, test_batches, zb_te, best_lb, per_rel_stats=True)

        rand_mp = fit_random_orthogonal_control(keys_a[best_la][train_indices], keys_b[best_lb][train_indices], seed=cfg.seed + 10)
        r_hits, r_tot, _ = evaluate_pretokenized(model_b, device, test_batches, apply_platos_key_map(za_te, rand_mp), best_lb)

        shuf_mp = fit_shuffled_pairing_control(keys_a[best_la][train_indices], keys_b[best_lb][train_indices], seed=cfg.seed + 20)
        sh_hits, sh_tot, _ = evaluate_pretokenized(model_b, device, test_batches, apply_platos_key_map(za_te, shuf_mp), best_lb)

        t_acc = t_hits / t_tot
        s_acc = s_hits / s_tot
        r_acc = r_hits / r_tot
        sh_acc = sh_hits / sh_tot
        ret = (t_acc / s_acc) if s_acc > 0 else 0.0

        t_ci = wilson_ci(t_hits, t_tot)
        s_ci = wilson_ci(s_hits, s_tot)
        r_ci = wilson_ci(r_hits, r_tot)
        sh_ci = wilson_ci(sh_hits, sh_tot)

        per_rel_combined = {}
        for rel in sorted(t_rel):
            tr_r = t_rel[rel]
            ss_r = s_rel.get(rel, {"acc": 0.0, "hits": 0, "total": 0, "ci95": [0.0, 0.0]})
            per_rel_combined[rel] = {
                "pairs": tr_r["total"],
                "transfer_hits": tr_r["hits"],
                "transfer_acc": tr_r["acc"],
                "transfer_ci95": tr_r["ci95"],
                "self_swap_hits": ss_r["hits"],
                "self_swap_acc": ss_r["acc"],
                "self_swap_ci95": ss_r["ci95"],
                "retention": (tr_r["acc"] / ss_r["acc"]) if ss_r["acc"] > 0 else 0.0,
            }

        return {
            "name": name,
            "n_train": int(len(train_indices)),
            "best_layers": {"l_a": best_la, "l_b": best_lb, "val_acc": best_val_acc},
            "map_diagnostics": {"scale": best_map["scale"], "orth_err": best_map["orth_err"]},
            "test_metrics": {
                "transfer": {"hits": t_hits, "total": t_tot, "acc": t_acc, "ci95": [t_ci[0], t_ci[1]]},
                "self_swap": {"hits": s_hits, "total": s_tot, "acc": s_acc, "ci95": [s_ci[0], s_ci[1]]},
                "retention": ret,
                "random_orth": {"hits": r_hits, "total": r_tot, "acc": r_acc, "ci95": [r_ci[0], r_ci[1]]},
                "shuffled_pair": {"hits": sh_hits, "total": sh_tot, "acc": sh_acc, "ci95": [sh_ci[0], sh_ci[1]]},
            },
            "per_relation_test": per_rel_combined,
            "val_layer_sweep": sweep,
            "elapsed_s": time.time() - t_fit,
        }

    fit_a = run_fit_experiment("A_paper_faithful_recalled_train", idx_train_rec)
    fit_b = run_fit_experiment("B_deviation_all_train_subjects", np.arange(n_tr_all, dtype=np.int64))

    del model_b, tok_b, val_batches, test_batches
    release_vram()

    # 5. Re-run sanity tests (a)(b)(c) at the chosen l_B layers
    chosen_lbs = sorted({fit_a["best_layers"]["l_b"], fit_b["best_layers"]["l_b"]})
    sanity_by_lb = {}
    for lb in chosen_lbs:
        sanity_by_lb[str(lb)] = run_sanity_tests(cfg.recipient_model, test_facts, layer_b=lb, seed=cfg.seed)

    results = {
        "donor_model": cfg.donor_model,
        "recipient_model": cfg.recipient_model,
        "dataset_source": cfg.counterfact_url,
        "total_valid_counterfact": recall_res["total"],
        "recall_summary": {
            "donor": recall_res["donor_recalled"],
            "recipient": recall_res["recipient_recalled"],
            "both": recall_res["both_recalled"],
            "kept_relations": sorted(kept_rels),
            "dropped_relations": dropped_rels,
            "per_relation": per_rel_recall_table,
        },
        "splits": {
            "train_all_facts": n_tr_all,
            "train_recalled_facts": int(len(idx_train_rec)),
            "val_recalled_facts": n_va,
            "test_recalled_facts": n_te,
            "subjects": sp["subj_counts"],
        },
        "layers_swept": {"donor": layers_a, "recipient": layers_b},
        "val_pairs": len(val_pairs),
        "test_pairs": len(test_pairs),
        "fit_a": fit_a,
        "fit_b_deviation": fit_b,
        "sanity_tests_at_chosen_layers": sanity_by_lb,
        "total_elapsed_s": time.time() - t0,
    }

    res_path = out_dir / "results.json"
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Concise full report summary printed to stdout
    for fit in (fit_a, fit_b):
        tm = fit["test_metrics"]
        tr, ss, ro, sh = tm["transfer"], tm["self_swap"], tm["random_orth"], tm["shuffled_pair"]
        print(f"\n--- {fit['name']} (N_train={fit['n_train']}) ---")
        print(f"Chosen Layers: l_A={fit['best_layers']['l_a']}, l_B={fit['best_layers']['l_b']} (val={100*fit['best_layers']['val_acc']:.2f}%) | scale={fit['map_diagnostics']['scale']:.4f}")
        print(f"Transfer Acc  : {100*tr['acc']:6.2f}% [{100*tr['ci95'][0]:5.2f}%, {100*tr['ci95'][1]:5.2f}%] ({tr['hits']}/{tr['total']})")
        print(f"Self-Swap Acc : {100*ss['acc']:6.2f}% [{100*ss['ci95'][0]:5.2f}%, {100*ss['ci95'][1]:5.2f}%] ({ss['hits']}/{ss['total']})")
        print(f"Retention     : {100*tm['retention']:6.2f}%")
        print(f"Random Orth   : {100*ro['acc']:6.2f}% [{100*ro['ci95'][0]:5.2f}%, {100*ro['ci95'][1]:5.2f}%]")
        print(f"Shuffled Pair : {100*sh['acc']:6.2f}% [{100*sh['ci95'][0]:5.2f}%, {100*sh['ci95'][1]:5.2f}%]")
        print("Per-Relation Test Breakdown:")
        for rel, d in sorted(fit["per_relation_test"].items()):
            print(
                f"  {rel:6s} n={d['pairs']:4d} | Trans={100*d['transfer_acc']:5.1f}% "
                f"[{100*d['transfer_ci95'][0]:4.1f},{100*d['transfer_ci95'][1]:4.1f}] | "
                f"Self={100*d['self_swap_acc']:5.1f}% | Ret={100*d['retention']:5.1f}%"
            )

    print("\n--- Sanity Tests at Chosen l_B Layer(s) ---")
    for lb_str, st in sanity_by_lb.items():
        print(f"l_B={lb_str}: max_abs_logit_diff={st['self_inject_max_abs_logit_diff']:.6e}, hook_changed={st['hook_changed_positions']} (target={st['target_pos']}/{st['seq_len']})")
        for idx_s, s in enumerate(st["offset_samples_10"], 1):
            print(f"  [{idx_s:2d}] subj={s['subject']!r:24s} idxs={s['token_indices']} last_tok={s['decoded_last_token']!r}")
    print(f"\nSaved -> {res_path} | Total elapsed: {results['total_elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
