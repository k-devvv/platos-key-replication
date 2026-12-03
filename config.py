import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

def ensure_d_env() -> None:
    os.environ.setdefault("HF_HOME", r"D:\hf_cache")
    os.environ.setdefault("HF_DATASETS_CACHE", r"D:\hf_cache\datasets")
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
    os.environ.setdefault("PIP_CACHE_DIR", r"D:\pip_cache")
    os.environ.setdefault("TMP", r"D:\tmp")
    os.environ.setdefault("TEMP", r"D:\tmp")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

DEFAULT_RELATIONS: List[str] = [
    "P30",    # continent
    "P36",    # capital
    "P37",    # official language
    "P103",   # native language
    "P1412",  # language used
    "P27",    # citizenship / country
    "P17",    # country located in
    "P495",   # country of origin
    "P176",   # manufacturer / developed by
    "P178",   # developer / created by
    "P136",   # genre
    "P641",   # sport
]

@dataclass
class PipelineConfig:
    donor_model: str = "Qwen/Qwen2.5-0.5B"
    recipient_model: str = "Qwen/Qwen2.5-1.5B"
    root_dir: Path = field(default_factory=lambda: Path(r"D:\plato_key"))
    counterfact_url: str = "https://rome.baulab.info/data/dsets/counterfact.json"
    relations: List[str] = field(default_factory=lambda: list(DEFAULT_RELATIONS))
    seed: int = 42
    batch_size_eval: int = 16
    layer_min_frac: float = 0.10
    layer_max_frac: float = 0.60
    layer_step: int = 2
    max_pairs_per_rel_val: int = 60
    max_pairs_per_rel_test: int = 100

    @property
    def data_dir(self) -> Path:
        return self.root_dir / "data"

    @property
    def cache_dir(self) -> Path:
        return self.root_dir / "cache"

    @property
    def results_dir(self) -> Path:
        return self.root_dir / "results"
