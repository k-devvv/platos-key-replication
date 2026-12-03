import collections
from typing import Dict, List, Tuple
import torch
from tqdm import tqdm

from utils import get_device_dtype, load_model_and_tokenizer, release_vram


def first_answer_token_id(tokenizer, answer: str) -> int:
    ids = tokenizer.encode(" " + answer, add_special_tokens=False)
    if not ids:
        raise ValueError(f"Empty encoding for answer {answer!r}")
    return int(ids[0])


def evaluate_model_recall(
    model_id: str,
    facts: List[dict],
    batch_size: int = 32,
) -> List[bool]:
    device, dtype = get_device_dtype()
    model, tok = load_model_and_tokenizer(model_id, device, dtype)
    target_ids = [first_answer_token_id(tok, f["answer"]) for f in facts]
    recalled: List[bool] = []

    with torch.inference_mode():
        for i in tqdm(range(0, len(facts), batch_size), desc=f"Recall[{model_id.split('/')[-1]}]"):
            prompts = [f["prompt"] for f in facts[i : i + batch_size]]
            enc = tok(prompts, return_tensors="pt", padding=True).to(device)
            out = model(**enc, use_cache=False)
            preds = out.logits[:, -1, :].argmax(dim=-1).tolist()
            for p_id, t_id in zip(preds, target_ids[i : i + len(preds)]):
                recalled.append(int(p_id) == int(t_id))
            del enc, out

    del model, tok
    release_vram()
    return recalled


def run_recall_filter(
    donor_model: str,
    recipient_model: str,
    facts: List[dict],
    batch_size: int = 32,
    min_joint_recall_frac: float = 0.05,
) -> Tuple[List[dict], dict]:
    """
    Evaluate recall sequentially for donor and recipient, keep relations with
    joint recall >= `min_joint_recall_frac`, and return ALL facts in kept relations
    in file order with `donor_recalled`, `recipient_recalled`, `both_recalled` flags.
    """
    rec_a = evaluate_model_recall(donor_model, facts, batch_size=batch_size)
    rec_b = evaluate_model_recall(recipient_model, facts, batch_size=batch_size)

    per_rel = collections.defaultdict(lambda: {"total": 0, "donor": 0, "recipient": 0, "both": 0})
    for fact, ra, rb in zip(facts, rec_a, rec_b):
        fact["donor_recalled"] = bool(ra)
        fact["recipient_recalled"] = bool(rb)
        fact["both_recalled"] = bool(ra and rb)
        r = fact["relation"]
        per_rel[r]["total"] += 1
        per_rel[r]["donor"] += int(ra)
        per_rel[r]["recipient"] += int(rb)
        per_rel[r]["both"] += int(fact["both_recalled"])

    kept_relations = sorted([
        r for r, d in per_rel.items()
        if d["total"] > 0 and (d["both"] / d["total"]) >= min_joint_recall_frac
    ])
    dropped_relations = sorted([r for r in per_rel if r not in set(kept_relations)])
    kept_set = set(kept_relations)

    kept_facts = [fact for fact in facts if fact["relation"] in kept_set]
    stats = {
        "total_candidates": len(facts),
        "donor_recalled": sum(rec_a),
        "recipient_recalled": sum(rec_b),
        "both_recalled_all_rels": sum(int(f["both_recalled"]) for f in facts),
        "kept_facts_total": len(kept_facts),
        "both_recalled_kept_rels": sum(int(f["both_recalled"]) for f in kept_facts),
        "kept_relations": kept_relations,
        "dropped_relations": dropped_relations,
        "per_relation": dict(per_rel),
    }
    return kept_facts, stats
