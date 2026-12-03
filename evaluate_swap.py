import collections
import random
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from recall_filter import first_answer_token_id
from utils import (
    extract_hidden_from_output,
    find_last_subject_token_index,
    replace_hidden_in_output,
    resolve_decoder_layers,
)

def build_swap_pairs(
    facts: List[dict],
    max_pairs_per_rel: Optional[int] = None,
    seed: int = 42,
) -> List[Tuple[int, int]]:
    by_rel = collections.defaultdict(list)
    for idx, f in enumerate(facts):
        by_rel[f["relation"]].append(idx)

    rng = random.Random(seed)
    all_pairs: List[Tuple[int, int]] = []
    for rel, idxs in sorted(by_rel.items()):
        rel_pairs: List[Tuple[int, int]] = []
        for i in idxs:
            ans_i = facts[i]["answer"].strip().lower()
            for j in idxs:
                if i == j:
                    continue
                ans_j = facts[j]["answer"].strip().lower()
                if ans_i != ans_j:
                    rel_pairs.append((i, j))
        if max_pairs_per_rel is not None and len(rel_pairs) > max_pairs_per_rel:
            rng.shuffle(rel_pairs)
            rel_pairs = rel_pairs[:max_pairs_per_rel]
        all_pairs.extend(rel_pairs)
    return all_pairs

def evaluate_injected_keys(
    model,
    tokenizer,
    device: torch.device,
    facts: List[dict],
    pairs: List[Tuple[int, int]],
    donor_mapped_keys: np.ndarray,
    layer_b: int,
    batch_size: int = 16,
) -> Tuple[float, Dict[str, dict]]:
    if not pairs:
        return 0.0, {}

    layers = resolve_decoder_layers(model)
    target_layer = layers[layer_b]

    ans_tok_ids = [first_answer_token_id(tokenizer, f["answer"]) for f in facts]
    orig_lens = []
    orig_subj_pos = []
    for f in facts:
        enc_s = tokenizer(f["prompt"], add_special_tokens=True)
        last_idx, _ = find_last_subject_token_index(tokenizer, f["prompt_template"], f["subject"])
        orig_lens.append(len(enc_s["input_ids"]))
        orig_subj_pos.append(last_idx)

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
    hits_total = 0
    per_rel = collections.defaultdict(lambda: {"hits": 0, "total": 0})

    try:
        with torch.inference_mode():
            for start in range(0, len(pairs), batch_size):
                batch_pairs = pairs[start : start + batch_size]
                prompts_i = [facts[i]["prompt"] for (i, _) in batch_pairs]
                enc = tokenizer(prompts_i, return_tensors="pt", padding=True).to(device)
                seq_len = int(enc["input_ids"].shape[1])

                pos_list = [(seq_len - orig_lens[i]) + orig_subj_pos[i] for (i, _) in batch_pairs]
                j_indices = [j for (_, j) in batch_pairs]

                inject_state["pos"] = torch.tensor(pos_list, device=device, dtype=torch.long)
                inject_state["vecs"] = torch.from_numpy(donor_mapped_keys[j_indices])

                out = model(**enc, use_cache=False)
                preds = out.logits[:, -1, :].argmax(dim=-1).tolist()

                for (i, j), p_tok in zip(batch_pairs, preds):
                    rel = facts[i]["relation"]
                    ok = int(p_tok == ans_tok_ids[j])
                    hits_total += ok
                    per_rel[rel]["hits"] += ok
                    per_rel[rel]["total"] += 1

                del enc, out
    finally:
        handle.remove()

    for rel in per_rel:
        t = per_rel[rel]["total"]
        per_rel[rel]["acc"] = per_rel[rel]["hits"] / t if t else 0.0

    acc = hits_total / len(pairs)
    return acc, dict(per_rel)
