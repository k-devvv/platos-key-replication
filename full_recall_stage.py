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

from evaluate_swap import evaluate_injected_keys
from extract_keys import extract_and_cache_keys
from fit_map import (
    apply_platos_key_map,
    fit_platos_key_map,
    fit_random_orthogonal_control,
    fit_shuffled_pairing_control,
)
from recall_filter import evaluate_model_recall
from sanity_checks import run_sanity_tests
from utils import get_device_dtype, load_model_and_tokenizer, release_vram


def wilson_ci(hits: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = hits / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / total + (z * z) / (4.0 * total * total))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def load_all_counterfact(cfg: PipelineConfig) -> List[dict]:
    raw_path = cfg.data_dir / "counterfact.json"
    with open(raw_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    facts: List[dict] = []
    skipped_template = 0
    for item in raw:
        rr = item.get("requested_rewrite", {})
        rel = rr.get("relation_id", "")
        prompt = rr.get("prompt", "")
        subject = (rr.get("subject") or "").strip()
        answer = (rr.get("target_true", {}).get("str") or "").strip()
        if not rel or not subject or not answer:
            skipped_template += 1
            continue
        if prompt.count("{}") != 1 or prompt.rstrip().endswith("{}"):
            skipped_template += 1
            continue
        template = prompt.replace("{}", "{subject}")
        filled = template.replace("{subject}", subject)
        if subject not in filled:
            skipped_template += 1
            continue
        facts.append({
            "case_id": item.get("case_id"),
            "relation": rel,
            "subject": subject,
            "prompt_template": template,
            "prompt": filled,
            "answer": answer,
        })
    print(f"[Dataset] Loaded {len(facts)} valid facts from {len(raw)} CounterFact records (skipped={skipped_template}).")
    return facts


def stage_recall_all(cfg: PipelineConfig, tag: str = "full", batch_size: int = 32) -> dict:
    cache_dir = cfg.cache_dir / tag
    cache_dir.mkdir(parents=True, exist_ok=True)
    recall_file = cache_dir / "all_recall.json"

    facts = load_all_counterfact(cfg)
    if recall_file.exists():
        with open(recall_file, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if len(cached["facts"]) == len(facts):
            print(f"[Recall] Loaded cached full recall from {recall_file}")
            return cached

    t0 = time.time()
    rec_a, _ = evaluate_model_recall(cfg.donor_model, facts, batch_size=batch_size)
    rec_b, _ = evaluate_model_recall(cfg.recipient_model, facts, batch_size=batch_size)

    per_rel = collections.defaultdict(lambda: {"total": 0, "donor": 0, "recipient": 0, "both": 0})
    for fact, ra, rb in zip(facts, rec_a, rec_b):
        fact["donor_recalled"] = bool(ra)
        fact["recipient_recalled"] = bool(rb)
        fact["both_recalled"] = bool(ra and rb)
        r = fact["relation"]
        per_rel[r]["total"] += 1
        per_rel[r]["donor"] += int(ra)
        per_rel[r]["recipient"] += int(rb)
        per_rel[r]["both"] += int(ra and rb)

    summary = {
        "total": len(facts),
        "donor_recalled": sum(rec_a),
        "recipient_recalled": sum(rec_b),
        "both_recalled": sum(int(a and b) for a, b in zip(rec_a, rec_b)),
        "per_relation": dict(per_rel),
        "elapsed_s": time.time() - t0,
        "facts": facts,
    }
    with open(recall_file, "w", encoding="utf-8") as f:
        json.dump(summary, f)
    return summary


if __name__ == "__main__":
    cfg = PipelineConfig()
    res = stage_recall_all(cfg, tag="full", batch_size=32)
    print("\n=== ALL COUNTERFACT RECALL BY RELATION ===")
    print(f"Total: {res['total']} | Donor: {res['donor_recalled']} | Recipient: {res['recipient_recalled']} | Both: {res['both_recalled']} | Time: {res['elapsed_s']:.1f}s")
    print(f"{'Rel':6s} {'Total':>6s} {'Donor':>7s} {'Recip':>7s} {'Both':>6s} {'Joint%':>8s} {'Keep':>6s}")
    kept, dropped = [], []
    for r, d in sorted(res["per_relation"].items(), key=lambda kv: -kv[1]["both"] / max(1, kv[1]["total"])):
        pct = 100.0 * d["both"] / d["total"] if d["total"] else 0.0
        keep = (d["both"] / d["total"]) >= 0.05
        if keep:
            kept.append(r)
        else:
            dropped.append(r)
        print(f"{r:6s} {d['total']:6d} {d['donor']:7d} {d['recipient']:7d} {d['both']:6d} {pct:7.2f}% {'YES' if keep else 'DROP':>6s}")
    print(f"\nKept ({len(kept)}): {kept}")
    print(f"Dropped (<5% joint recall, {len(dropped)}): {dropped}")
