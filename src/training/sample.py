"""Naive autoregressive generation, to look at what the model writes during the training.

Adapted from `GPT.generate` of nanochat/gpt.py (MIT, see THIRD_PARTY_NOTICES.md): batch size 1, and
the whole sequence is recomputed at every step (there is no KV cache yet).
"""

import torch
import torch.nn.functional as F


@torch.inference_mode()
def generate(model, tokens, max_tokens, temperature=1.0, top_k=None, seed=42):
    """Yields the ids of the generated tokens. `tokens` is a list of ids (it must have two or more)."""
    assert isinstance(tokens, list)
    device = model.get_device()
    rng = None
    if temperature > 0:
        rng = torch.Generator(device=device)
        rng.manual_seed(seed)
    ids = torch.tensor([tokens], dtype=torch.long, device=device)  # add the batch dim
    for _ in range(max_tokens):
        logits = model(ids)  # (B, T, vocab_size)
        logits = logits[:, -1, :]  # (B, vocab_size)
        if top_k is not None and top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("Inf")
        if temperature > 0:
            probs = F.softmax(logits / temperature, dim=-1)
            next_ids = torch.multinomial(probs, num_samples=1, generator=rng)
        else:
            next_ids = torch.argmax(logits, dim=-1, keepdim=True)
        ids = torch.cat((ids, next_ids), dim=1)
        yield next_ids.item()


def complete(model, tokenizer, prompt, bos_id=0, max_tokens=24, temperature=0.0):
    """The prompt followed by what the model writes, as text."""
    prompt_ids = [bos_id] + tokenizer.encode(prompt, add_special_tokens=False).ids
    new_ids = list(generate(model, prompt_ids, max_tokens, temperature=temperature))
    return tokenizer.decode(prompt_ids[1:] + new_ids)
