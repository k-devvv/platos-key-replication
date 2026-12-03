import collections
import json
import random
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def ensure_dataset(dataset_path: Path, dataset_url: str, timeout: int = 120, retries: int = 3) -> Path:
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    if dataset_path.exists() and dataset_path.stat().st_size > 0:
        return dataset_path

    tmp_path = dataset_path.with_suffix(dataset_path.suffix + ".tmp")
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            print(f"[Dataset] Downloading {dataset_url} -> {dataset_path} (attempt {attempt}/{retries})", flush=True)
            req = urllib.request.Request(dataset_url, headers={"User-Agent": "cross-model-key-transfer/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as out_f:
                shutil.copyfileobj(resp, out_f, length=65536)
            with open(tmp_path, "r", encoding="utf-8") as vf:
                json.load(vf)
            tmp_path.replace(dataset_path)
            return dataset_path
        except Exception as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download dataset from {dataset_url} after {retries} attempts: {last_err}")


def is_copy_prone(fact: dict) -> bool:
    """Flag facts whose gold answer appears case-insensitively inside the subject string."""
    ans = fact["answer"].strip().lower()
    subj = fact["subject"].lower()
    return bool(ans) and (ans in subj)


def load_facts(
    dataset_path: Path,
    dataset_url: str,
    relations: Optional[List[str]] = None,
    target_facts: Optional[int] = None,
    seed: int = 42,
    deduplicate_rel_subject: bool = False,
) -> Tuple[List[dict], Dict[str, int]]:
    path = ensure_dataset(dataset_path, dataset_url)
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except json.JSONDecodeError:
        path.unlink(missing_ok=True)
        path = ensure_dataset(dataset_path, dataset_url)
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

    rel_filter = set(relations) if relations is not None else None
    facts_in_order: List[dict] = []
    by_rel: Dict[str, List[dict]] = collections.defaultdict(list)
    seen_pairs = set()

    for item in raw:
        rr = item.get("requested_rewrite", {})
        rel = rr.get("relation_id", "")
        if not rel or (rel_filter is not None and rel not in rel_filter):
            continue
        prompt = rr.get("prompt", "")
        subject = (rr.get("subject") or "").strip()
        answer = (rr.get("target_true", {}).get("str") or "").strip()
        if not subject or not answer:
            continue
        if prompt.count("{}") != 1 or prompt.rstrip().endswith("{}"):
            continue
        template = prompt.replace("{}", "{subject}")
        filled = template.replace("{subject}", subject)
        if subject not in filled:
            continue
        if deduplicate_rel_subject:
            key = (rel, subject.lower())
            if key in seen_pairs:
                continue
            seen_pairs.add(key)

        rec = {
            "case_id": item.get("case_id"),
            "relation": rel,
            "subject": subject,
            "prompt_template": template,
            "prompt": filled,
            "answer": answer,
        }
        facts_in_order.append(rec)
        by_rel[rel].append(rec)

    if target_facts is not None and target_facts > 0:
        rng = random.Random(seed)
        rel_keys = list(relations) if relations is not None else sorted(by_rel)
        for rel in by_rel:
            rng.shuffle(by_rel[rel])
        rel_order = [r for r in rel_keys if by_rel[r]]
        idx_map = {r: 0 for r in rel_order}
        selected: List[dict] = []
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
        facts = selected
    else:
        # Preserve original file order for deterministic full CounterFact replication.
        facts = facts_in_order

    rel_counts = dict(collections.Counter(x["relation"] for x in facts))
    return facts, rel_counts


def split_by_subject(
    facts: List[dict],
    seed: int = 42,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> Dict[str, List[dict]]:
    """
    Split `facts` 60/20/20 by unique sorted subject while preserving input fact order.
    If items carry `both_recalled`, also returns `train_rec`, `val_rec`, `test_rec`.
    """
    subjects = sorted({f["subject"] for f in facts})
    rng = random.Random(seed)
    rng.shuffle(subjects)
    n = len(subjects)
    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))

    train_s = set(subjects[:n_train])
    val_s = set(subjects[n_train : n_train + n_val])
    test_s = set(subjects[n_train + n_val :])

    train_all = [f for f in facts if f["subject"] in train_s]
    val_all = [f for f in facts if f["subject"] in val_s]
    test_all = [f for f in facts if f["subject"] in test_s]

    return {
        "train": [f for f in train_all if f.get("both_recalled", True)],
        "val": [f for f in val_all if f.get("both_recalled", True)],
        "test": [f for f in test_all if f.get("both_recalled", True)],
        "train_all": train_all,
        "subj_counts": {"train": len(train_s), "val": len(val_s), "test": len(test_s)},
    }
