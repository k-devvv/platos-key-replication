from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
from tqdm import tqdm

from utils import (
    candidate_layers,
    extract_hidden_from_output,
    find_last_subject_token_index,
    get_device_dtype,
    load_model_and_tokenizer,
    model_slug,
    release_vram,
    resolve_decoder_layers,
)

def extract_and_cache_keys(
    model_id: str,
    facts: List[dict],
    cache_subdir: Path,
    batch_size: int = 16,
    layer_min_frac: float = 0.10,
    layer_max_frac: float = 0.60,
    layer_step: int = 2,
) -> Tuple[List[int], Dict[int, np.ndarray], int]:
    cache_subdir.mkdir(parents=True, exist_ok=True)
    slug = model_slug(model_id)
    device, dtype = get_device_dtype()
    model, tok = load_model_and_tokenizer(model_id, device, dtype)

    layers = resolve_decoder_layers(model)
    num_layers = len(layers)
    hidden_size = int(model.config.hidden_size)
    cand_layers = candidate_layers(num_layers, layer_min_frac, layer_max_frac, layer_step)

    meta_path = cache_subdir / f"{slug}_meta.npy"
    all_cached = meta_path.exists() and all((cache_subdir / f"{slug}_L{l}.npy").exists() for l in cand_layers)
    if all_cached:
        cached = {l: np.load(cache_subdir / f"{slug}_L{l}.npy") for l in cand_layers}
        if all(arr.shape == (len(facts), hidden_size) for arr in cached.values()):
            del model, tok
            release_vram()
            return cand_layers, cached, hidden_size

    unpadded_lens: List[int] = []
    subj_last_pos: List[int] = []
    for f in facts:
        enc_single = tok(f["prompt"], add_special_tokens=True)
        last_idx, _ = find_last_subject_token_index(tok, f["prompt_template"], f["subject"])
        unpadded_lens.append(len(enc_single["input_ids"]))
        subj_last_pos.append(last_idx)

    buffers: Dict[int, List[np.ndarray]] = {l: [] for l in cand_layers}
    batch_capture: Dict[int, torch.Tensor] = {}

    handles = []
    for l in cand_layers:
        def make_hook(layer_idx: int):
            def _hook(_mod, _inp, out):
                h = extract_hidden_from_output(out)
                batch_capture[layer_idx] = h.detach()
            return _hook
        handles.append(layers[l].register_forward_hook(make_hook(l)))

    try:
        with torch.inference_mode():
            for start in tqdm(range(0, len(facts), batch_size), desc=f"ExtractKeys[{model_id.split('/')[-1]}]"):
                end = min(len(facts), start + batch_size)
                prompts = [facts[k]["prompt"] for k in range(start, end)]
                enc = tok(prompts, return_tensors="pt", padding=True).to(device)
                seq_len = int(enc["input_ids"].shape[1])
                padded_subj_idx = torch.tensor(
                    [(seq_len - unpadded_lens[k]) + subj_last_pos[k] for k in range(start, end)],
                    device=device,
                    dtype=torch.long,
                )
                row_idx = torch.arange(end - start, device=device, dtype=torch.long)

                batch_capture.clear()
                _ = model(**enc, use_cache=False)

                for l in cand_layers:
                    h = batch_capture[l]
                    vecs = h[row_idx, padded_subj_idx, :].float().cpu().numpy()
                    buffers[l].append(vecs)

                batch_capture.clear()
                del enc
    finally:
        for h in handles:
            h.remove()

    result: Dict[int, np.ndarray] = {}
    for l in cand_layers:
        arr = np.concatenate(buffers[l], axis=0).astype(np.float32)
        np.save(cache_subdir / f"{slug}_L{l}.npy", arr)
        result[l] = arr
    np.save(meta_path, np.array([num_layers, hidden_size], dtype=np.int64))

    del model, tok
    release_vram()
    return cand_layers, result, hidden_size
