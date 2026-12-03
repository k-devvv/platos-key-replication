import gc
import torch
import torch.nn as nn
from typing import Tuple, List
from transformers import AutoModelForCausalLM, AutoTokenizer

def release_vram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

def get_device_dtype() -> Tuple[torch.device, torch.dtype]:
    if not torch.cuda.is_available():
        return torch.device("cpu"), torch.float32
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.device("cuda"), dtype

def model_slug(model_id: str) -> str:
    return model_id.replace("/", "__").replace(":", "_")

def load_model_and_tokenizer(model_id: str, device: torch.device, dtype: torch.dtype):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    return model, tok

def resolve_decoder_layers(model) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError(f"Cannot resolve decoder layers on {type(model).__name__}")

def candidate_layers(num_layers: int, min_frac: float = 0.10, max_frac: float = 0.60, step: int = 2) -> List[int]:
    lo = max(0, int(round(min_frac * (num_layers - 1))))
    hi = min(num_layers - 1, int(round(max_frac * (num_layers - 1))))
    return list(range(lo, hi + 1, step))

def extract_hidden_from_output(output):
    if isinstance(output, tuple):
        return output[0]
    return output

def replace_hidden_in_output(output, new_hidden: torch.Tensor):
    if isinstance(output, tuple):
        return (new_hidden, *output[1:])
    return new_hidden

def find_last_subject_token_index(tokenizer, prompt_template: str, subject: str) -> Tuple[int, list]:
    """
    Use tokenizer offset_mapping to locate the exact index of the LAST token overlapping
    the subject character span inside `prompt_template.replace("{subject}", subject)`.
    """
    prefix, suffix = prompt_template.split("{subject}")
    filled = prefix + subject + suffix
    char_start = len(prefix)
    char_end = char_start + len(subject)

    enc = tokenizer(filled, return_offsets_mapping=True, add_special_tokens=True)
    offsets = enc["offset_mapping"]
    input_ids = enc["input_ids"]

    subj_token_indices = [
        idx
        for idx, (s, e) in enumerate(offsets)
        if e > s and s < char_end and e > char_start
    ]
    if not subj_token_indices:
        raise ValueError(f"No subject tokens matched span [{char_start}, {char_end}) in {filled!r}")
    return subj_token_indices[-1], subj_token_indices
