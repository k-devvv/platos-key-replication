import random
from typing import Dict, List
import torch

from utils import (
    extract_hidden_from_output,
    find_last_subject_token_index,
    get_device_dtype,
    load_model_and_tokenizer,
    replace_hidden_in_output,
    resolve_decoder_layers,
    release_vram,
)

def run_sanity_tests(
    recipient_model: str,
    facts: List[dict],
    layer_b: int,
    seed: int = 42,
) -> Dict[str, object]:
    device, dtype = get_device_dtype()
    model, tok = load_model_and_tokenizer(recipient_model, device, dtype)
    layers = resolve_decoder_layers(model)

    rng = random.Random(seed)
    sample_facts = rng.sample(facts, min(10, len(facts)))
    offset_samples = []
    for f in sample_facts:
        enc = tok(f["prompt"], add_special_tokens=True)
        last_idx, all_subj_idxs = find_last_subject_token_index(tok, f["prompt_template"], f["subject"])
        ids = enc["input_ids"]
        offset_samples.append({
            "subject": f["subject"],
            "prompt": f["prompt"],
            "token_indices": all_subj_idxs,
            "last_index": last_idx,
            "seq_len": len(ids),
            "decoded_subject_tokens": [tok.decode([ids[k]]) for k in all_subj_idxs],
            "decoded_span": tok.decode([ids[k] for k in all_subj_idxs]),
            "decoded_last_token": tok.decode([ids[last_idx]]),
        })

    f0 = sample_facts[0]
    target_pos, _ = find_last_subject_token_index(tok, f0["prompt_template"], f0["subject"])
    enc0 = tok(f0["prompt"], return_tensors="pt").to(device)

    captured_clean = {}
    def cap_hook(_m, _i, out):
        h = extract_hidden_from_output(out)
        captured_clean["key"] = h[0, target_pos, :].detach().clone()

    h_cap = layers[layer_b].register_forward_hook(cap_hook)
    try:
        with torch.inference_mode():
            out_clean = model(**enc0, use_cache=False)
            logits_clean = out_clean.logits[0, -1, :].float().cpu()
    finally:
        h_cap.remove()

    def inject_hook(_m, _i, out):
        h = extract_hidden_from_output(out)
        patched = h.clone()
        patched[0, target_pos, :] = captured_clean["key"].to(device=patched.device, dtype=patched.dtype)
        return replace_hidden_in_output(out, patched)

    h_inj = layers[layer_b].register_forward_hook(inject_hook)
    try:
        with torch.inference_mode():
            out_inj = model(**enc0, use_cache=False)
            logits_inj = out_inj.logits[0, -1, :].float().cpu()
    finally:
        h_inj.remove()

    max_abs_logit_diff = float((logits_clean - logits_inj).abs().max().item())

    changed_positions_holder = {}
    pert_vec = captured_clean["key"] + 1.0
    def pert_hook(_m, _i, out):
        h = extract_hidden_from_output(out)
        patched = h.clone()
        patched[0, target_pos, :] = pert_vec.to(device=patched.device, dtype=patched.dtype)
        per_pos_changed = (patched - h).abs().max(dim=-1).values[0] > 0.0
        changed = torch.nonzero(per_pos_changed, as_tuple=False).view(-1).tolist()
        changed_positions_holder["perturbed_positions"] = changed
        changed_positions_holder["seq_len"] = int(h.shape[1])
        return replace_hidden_in_output(out, patched)

    h_pert = layers[layer_b].register_forward_hook(pert_hook)
    try:
        with torch.inference_mode():
            _ = model(**enc0, use_cache=False)
    finally:
        h_pert.remove()

    changed = changed_positions_holder["perturbed_positions"]
    assert len(changed) == 1 and changed[0] == target_pos, (
        f"Hook modified positions {changed}, expected [{target_pos}]"
    )

    del model, tok, enc0, out_clean, out_inj, captured_clean
    release_vram()

    return {
        "layer_b_tested": layer_b,
        "test_fact_prompt": f0["prompt"],
        "target_pos": target_pos,
        "seq_len": changed_positions_holder["seq_len"],
        "self_inject_max_abs_logit_diff": max_abs_logit_diff,
        "hook_changed_positions": changed,
        "offset_samples_10": offset_samples,
    }
