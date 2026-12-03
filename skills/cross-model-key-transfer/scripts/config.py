import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

SKILL_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = SKILL_DIR / "config.json"


def apply_cache_env(
    hf_home: str,
    torch_home: str,
    pip_cache_dir: str,
    tmp_dir: str,
    offline: bool = False,
) -> None:
    """Redirect Hugging Face, PyTorch, pip, and temp caches away from system drive."""
    os.environ.setdefault("HF_HOME", hf_home)
    os.environ.setdefault("HF_DATASETS_CACHE", str(Path(hf_home) / "datasets"))
    os.environ.setdefault("TORCH_HOME", torch_home)
    os.environ.setdefault("PIP_CACHE_DIR", pip_cache_dir)
    os.environ.setdefault("TMP", tmp_dir)
    os.environ.setdefault("TEMP", tmp_dir)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")


@dataclass
class TransferConfig:
    donor_model: str = "Qwen/Qwen2.5-0.5B"
    recipient_model: str = "Qwen/Qwen2.5-1.5B"
    relations: Optional[List[str]] = None  # None means "all" relations
    min_joint_recall_frac: float = 0.05
    deduplicate_rel_subject: bool = False
    split_all_kept_subjects: bool = True
    dataset_path: Optional[Path] = None
    dataset_url: str = "https://rome.baulab.info/data/dsets/counterfact.json"
    work_dir: Path = Path(".")
    hf_home: str = r"D:\hf_cache"
    torch_home: str = r"D:\torch_cache"
    pip_cache_dir: str = r"D:\pip_cache"
    tmp_dir: str = r"D:\tmp"
    layer_spec: str = "2-12"
    target_facts: int = 0
    seed: int = 42
    recall_batch_size: int = 32
    batch_size: int = 64
    max_partners_val: int = 5
    max_partners_test: int = 20
    exclude_copy_prone: bool = True
    min_rel_pairs_macro: int = 100
    bootstrap_resamples: int = 1000
    bootstrap_seed: int = 12345
    offline: bool = False

    @property
    def resolved_dataset_path(self) -> Path:
        if self.dataset_path is not None:
            return self.dataset_path
        return self.work_dir / "data" / "counterfact.json"

    @property
    def cache_dir(self) -> Path:
        return self.work_dir / "cache"

    @property
    def results_dir(self) -> Path:
        return self.work_dir / "results"


def load_config(config_path: Optional[Path] = None) -> TransferConfig:
    path = config_path or DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    rels = raw.get("relations", "all")
    if rels is None or (isinstance(rels, str) and rels.strip().lower() == "all"):
        rels = None

    ds_raw = raw.get("dataset_path")
    ds_path = Path(ds_raw) if ds_raw else None

    return TransferConfig(
        donor_model=raw.get("donor_model", "Qwen/Qwen2.5-0.5B"),
        recipient_model=raw.get("recipient_model", "Qwen/Qwen2.5-1.5B"),
        relations=rels,
        min_joint_recall_frac=float(raw.get("min_joint_recall_frac", 0.05)),
        deduplicate_rel_subject=bool(raw.get("deduplicate_rel_subject", False)),
        split_all_kept_subjects=bool(raw.get("split_all_kept_subjects", True)),
        dataset_path=ds_path,
        dataset_url=raw.get("dataset_url", "https://rome.baulab.info/data/dsets/counterfact.json"),
        work_dir=Path(raw.get("work_dir", ".")),
        hf_home=raw.get("hf_home", r"D:\hf_cache"),
        torch_home=raw.get("torch_home", r"D:\torch_cache"),
        pip_cache_dir=raw.get("pip_cache_dir", r"D:\pip_cache"),
        tmp_dir=raw.get("tmp_dir", r"D:\tmp"),
        layer_spec=raw.get("layer_spec", "2-12"),
        target_facts=int(raw.get("target_facts", 0)),
        seed=int(raw.get("seed", 42)),
        recall_batch_size=int(raw.get("recall_batch_size", 32)),
        batch_size=int(raw.get("batch_size", 64)),
        max_partners_val=int(raw.get("max_partners_val", 5)),
        max_partners_test=int(raw.get("max_partners_test", 20)),
        exclude_copy_prone=bool(raw.get("exclude_copy_prone", True)),
        min_rel_pairs_macro=int(raw.get("min_rel_pairs_macro", 100)),
        bootstrap_resamples=int(raw.get("bootstrap_resamples", 1000)),
        bootstrap_seed=int(raw.get("bootstrap_seed", 12345)),
        offline=bool(raw.get("offline", False)),
    )
