import collections
import random
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from recall import first_answer_token_id
from utils import (
    extract_hidden_from_output,
    find_last_subject_token_index,
    replace_hidden_in_output,
    resolve_decoder_layers,
)


def sample_partner_pairs(
    facts: List[dict],
    max_partners_per_fact: Optional[int] = 20,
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
            if max_partners_per_fact is not None and len(cands) > max_partners_per_fact:
                cands = rng.sample(cands, max_partners_per_fact)
            for j in cands:
                pairs.append((i, j))
    return pairs


def pretokenize_pair_batches(tokenizer, facts: List[dict], pairs: List[Tuple[int, int]], batch_size: int) -> list:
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
        batches.append({
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "pos": torch.tensor(pos_list, dtype=torch.long),
            "j": np.array(j_list, dtype=np.int64),
            "target_ids": t_list,
        })
    return batches


def eval_per_pair_vectors(
    model,
    device: torch.device,
    batches: list,
    keys_for_j: Optional[np.ndarray],
    layer_b: Optional[int],
) -> np.ndarray:
    """Evaluate all pretokenized pairs and return uint8 hits array of length len(pairs)."""
    hits_list: List[int] = []
    handle = None
    inject_state = {"vecs": None, "pos": None}

    if keys_for_j is not None and layer_b is not None:
        layers = resolve_decoder_layers(model)
        target_layer = layers[layer_b]

        def swap_hook(_m, _i, out):
            patched = extract_hidden_from_output(out).clone()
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
        if mask[idx]:
            r = facts[i]["relation"]
            by_rel[r][0] += int(hits_arr[idx])
            by_rel[r][1] += 1
    return {
        r: {"hits": h, "total": n, "acc": (h / n if n else 0.0)}
        for r, (h, n) in sorted(by_rel.items())
    }


def fact_cluster_bootstrap(
    hits_dict: Dict[str, np.ndarray],
    pairs: List[Tuple[int, int]],
    facts: List[dict],
    mask: np.ndarray,
    min_rel_pairs: int = 100,
    n_resamples: int = 1000,
    seed: int = 12345,
) -> dict:
    """Cluster bootstrap resampling test facts i (carrying all pairs for fact i)."""
    n_facts = len(facts)
    fact_to_pidxs: List[List[int]] = [[] for _ in range(n_facts)]
    rel_counts = collections.Counter()
    for p_idx, (i, _j) in enumerate(pairs):
        if mask[p_idx]:
            fact_to_pidxs[i].append(p_idx)
            rel_counts[facts[i]["relation"]] += 1

    macro_rels = sorted([r for r, cnt in rel_counts.items() if cnt >= min_rel_pairs])
    if not macro_rels and rel_counts:
        # Fallback for small pilots where no single relation hits min_rel_pairs
        macro_rels = sorted(rel_counts.keys())
    rel_to_idx = {r: idx for idx, r in enumerate(macro_rels)}
    n_macro = len(macro_rels)

    names = list(hits_dict.keys())
    fact_hits = {nm: np.zeros(n_facts, dtype=np.int64) for nm in names}
    fact_counts = np.zeros(n_facts, dtype=np.int64)
    fact_rel_id = np.full(n_facts, -1, dtype=np.int64)

    for i in range(n_facts):
        pidxs = fact_to_pidxs[i]
        if pidxs:
            arr = np.array(pidxs, dtype=np.int64)
            fact_counts[i] = arr.size
            rel = facts[i]["relation"]
            if rel in rel_to_idx:
                fact_rel_id[i] = rel_to_idx[rel]
            for nm in names:
                fact_hits[nm][i] = int(hits_dict[nm][arr].sum())

    tot_orig = int(fact_counts.sum())
    if tot_orig == 0:
        return {"total_pairs": 0, "macro_relations": {}, "metrics": {}}

    valid_macro = fact_rel_id >= 0
    macro_rids = fact_rel_id[valid_macro]
    rel_tot_orig = np.bincount(macro_rids, weights=fact_counts[valid_macro], minlength=n_macro)

    pooled_pt = {}
    macro_pt = {}
    for nm in names:
        pooled_pt[nm] = float(fact_hits[nm].sum() / tot_orig)
        r_hits = np.bincount(macro_rids, weights=fact_hits[nm][valid_macro], minlength=n_macro)
        macro_pt[nm] = float((r_hits / np.maximum(1, rel_tot_orig)).mean()) if n_macro else 0.0

    out_metrics = {}
    if n_resamples <= 0:
        for nm in names:
            out_metrics[nm] = {
                "hits": int(fact_hits[nm].sum()),
                "total": tot_orig,
                "pooled_acc": pooled_pt[nm],
                "macro_acc": macro_pt[nm],
            }
        return {"total_pairs": tot_orig, "macro_relations": {r: int(rel_counts[r]) for r in macro_rels}, "metrics": out_metrics}

    rng = np.random.default_rng(seed)
    pooled_s = {nm: np.zeros(n_resamples, dtype=np.float64) for nm in names}
    macro_s = {nm: np.zeros(n_resamples, dtype=np.float64) for nm in names}

    for b in range(n_resamples):
        samp = rng.integers(0, n_facts, size=n_facts)
        mult = np.bincount(samp, minlength=n_facts)
        tot_b = int((mult * fact_counts).sum())
        if tot_b == 0:
            continue
        r_tot_b = np.bincount(macro_rids, weights=mult[valid_macro] * fact_counts[valid_macro], minlength=n_macro)
        v_rel = r_tot_b > 0
        for nm in names:
            pooled_s[nm][b] = float((mult * fact_hits[nm]).sum()) / tot_b
            r_h_b = np.bincount(macro_rids, weights=mult[valid_macro] * fact_hits[nm][valid_macro], minlength=n_macro)
            macro_s[nm][b] = float((r_h_b[v_rel] / r_tot_b[v_rel]).mean()) if v_rel.any() else 0.0

    for nm in names:
        p_lo, p_hi = np.percentile(pooled_s[nm], [2.5, 97.5])
        m_lo, m_hi = np.percentile(macro_s[nm], [2.5, 97.5])
        out_metrics[nm] = {
            "hits": int(fact_hits[nm].sum()),
            "total": tot_orig,
            "pooled_acc": pooled_pt[nm],
            "pooled_ci95": [float(p_lo), float(p_hi)],
            "macro_acc": macro_pt[nm],
            "macro_ci95": [float(m_lo), float(m_hi)],
        }

    return {
        "total_pairs": tot_orig,
        "macro_relations": {r: int(rel_counts[r]) for r in macro_rels},
        "metrics": out_metrics,
    }
