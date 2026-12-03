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
    batch_size: int = 16,
) -> Tuple[List[bool], List[int]]:
    device, dtype = get_device_dtype()
    model, tok = load_model_and_tokenizer(model_id, device, dtype)
    target_ids = [first_answer_token_id(tok, f["answer"]) for f in facts]
    recalled: List[bool] = []
    pred_ids: List[int] = []

    with torch.inference_mode():
        for i in tqdm(range(0, len(facts), batch_size), desc=f"Recall[{model_id.split('/')[-1]}]"):
            batch_prompts = [f["prompt"] for f in facts[i : i + batch_size]]
            enc = tok(batch_prompts, return_tensors="pt", padding=True).to(device)
            out = model(**enc, use_cache=False)
            next_toks = out.logits[:, -1, :].argmax(dim=-1).tolist()
            for p_id, t_id in zip(next_toks, target_ids[i : i + len(next_toks)]):
                pred_ids.append(int(p_id))
                recalled.append(int(p_id) == int(t_id))
            del enc, out

    del model, tok
    release_vram()
    return recalled, pred_ids

def run_recall_filter(
    donor_model: str,
    recipient_model: str,
    facts: List[dict],
    batch_size: int = 16,
) -> Tuple[List[dict], dict]:
    rec_a, _ = evaluate_model_recall(donor_model, facts, batch_size=batch_size)
    rec_b, _ = evaluate_model_recall(recipient_model, facts, batch_size=batch_size)

    filtered: List[dict] = []
    per_rel = collections.defaultdict(lambda: {"total": 0, "donor": 0, "recipient": 0, "both": 0})
    for fact, ra, rb in zip(facts, rec_a, rec_b):
        r = fact["relation"]
        per_rel[r]["total"] += 1
        per_rel[r]["donor"] += int(ra)
        per_rel[r]["recipient"] += int(rb)
        if ra and rb:
            per_rel[r]["both"] += 1
            filtered.append(fact)

    stats = {
        "total_candidates": len(facts),
        "donor_recalled": sum(rec_a),
        "recipient_recalled": sum(rec_b),
        "both_recalled": len(filtered),
        "per_relation": dict(per_rel),
    }
    return filtered, stats
