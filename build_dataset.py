import collections
import json
import random
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config import PipelineConfig

def ensure_counterfact(raw_path: Path, url: str) -> Path:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists():
        print(f"[Dataset] Downloading {url} -> {raw_path}")
        urllib.request.urlretrieve(url, raw_path)
    return raw_path

def load_counterfact_facts(
    cfg: PipelineConfig,
    target_facts: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[dict], Dict[str, int]]:
    raw_path = ensure_counterfact(cfg.data_dir / "counterfact.json", cfg.counterfact_url)
    with open(raw_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    by_rel: Dict[str, List[dict]] = collections.defaultdict(list)
    seen_pairs = set()

    for item in raw:
        rr = item.get("requested_rewrite", {})
        rel = rr.get("relation_id", "")
        if rel not in cfg.relations:
            continue
        prompt = rr.get("prompt", "")
        subject = (rr.get("subject") or "").strip()
        answer = (rr.get("target_true", {}).get("str") or "").strip()
        if not subject or not answer:
            continue
        if prompt.count("{}") != 1:
            continue
        if prompt.rstrip().endswith("{}"):
            # Subject must NOT be the last word of the prompt.
            continue
        template = prompt.replace("{}", "{subject}")
        filled = template.replace("{subject}", subject)
        if subject not in filled:
            continue
        key = (rel, subject.lower())
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        by_rel[rel].append({
            "case_id": item.get("case_id"),
            "relation": rel,
            "subject": subject,
            "prompt_template": template,
            "prompt": filled,
            "answer": answer,
        })

    rng = random.Random(seed)
    for rel in by_rel:
        rng.shuffle(by_rel[rel])

    selected: List[dict] = []
    if target_facts is not None:
        # Round-robin across selected relations so all >=8 relations stay represented.
        rel_order = [r for r in cfg.relations if by_rel[r]]
        idx_map = {r: 0 for r in rel_order}
        while len(selected) < target_facts:
            progressed = False
            for r in rel_order:
                if len(selected) >= target_facts:
                    break
                i = idx_map[r]
                if i < len(by_rel[r]):
                    selected.append(by_rel[r][i])
                    idx_map[r] = i + 1
                    progressed = True
            if not progressed:
                break
    else:
        for r in cfg.relations:
            selected.extend(by_rel[r])

    rel_counts = dict(collections.Counter(x["relation"] for x in selected))
    return selected, rel_counts

def split_by_subject(
    facts: List[dict],
    seed: int = 42,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> Dict[str, List[dict]]:
    subjects = sorted({f["subject"] for f in facts})
    rng = random.Random(seed)
    rng.shuffle(subjects)
    n = len(subjects)
    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))
    train_s = set(subjects[:n_train])
    val_s = set(subjects[n_train : n_train + n_val])
    test_s = set(subjects[n_train + n_val :])

    splits = {"train": [], "val": [], "test": []}
    for fact in facts:
        s = fact["subject"]
        if s in train_s:
            splits["train"].append(fact)
        elif s in val_s:
            splits["val"].append(fact)
        else:
            splits["test"].append(fact)
    return splits
