"""Distributed data loader over the pre-tokenized shards (see build_pretrain_shards.py).

Adapted from nanochat/dataloader.py (MIT, see THIRD_PARTY_NOTICES.md): the documents are already
tokenized, so there is no tokenizer here.

BOS-aligned best-fit packing:
   - Every row starts with the BOS token (<|endoftext|>), the first token of every document.
   - Documents are packed with a best-fit algorithm to minimize cropping.
   - When no document fits the remaining space, the shortest one in the buffer is cropped to fill
     it exactly, so there is no padding and every token is trained on.
   - The tokens of the cropped documents are discarded (about 21% with our data at T=2048).
"""

import json
import os
from pathlib import Path

import numpy as np
import torch

from src.model.common import get_dist_info

DATA_DIR = Path(os.environ.get("DATA_DIR", "~/data")).expanduser()
BOS_ID = 0  # <|endoftext|>


def resolve_dataset(dataset):
    """A directory path, or the name of a directory inside DATA_DIR."""
    path = Path(dataset)
    return path if path.is_absolute() else DATA_DIR / path


def shard_paths(data_dir, split):
    assert split in ["train", "val"], "split must be 'train' or 'val'"
    if split == "val":
        return [Path(data_dir) / "val.npy"]
    manifest = json.loads((Path(data_dir) / "manifest.json").read_text())
    return [Path(data_dir) / shard["file"] for shard in manifest["train"]["shards"]]


def load_token_bytes(data_dir, device: str | torch.device = "cpu"):
    """The bytes of every token id, 0 for the special ones (what evaluate_bpb needs)."""
    return torch.from_numpy(np.load(Path(data_dir) / "token_bytes.npy")).to(device)


def _next_doc_index(after, rank, world_size):
    """The smallest document index greater than `after` that belongs to `rank`."""
    return after + 1 + ((rank - after - 1) % world_size)


def documents(paths, rank, world_size, resume_state=None):
    """Infinite iterator over the documents of this rank, as (tokens, state).

    The documents of a shard are dealt out to the ranks by index (`i % world_size == rank`). The
    state is (shard_idx, doc_idx, epoch) of the document just yielded; resuming from it continues
    with the next document of the same rank.
    """
    shard0, doc0, epoch = resume_state if resume_state is not None else (0, -1, 1)
    first_pass = True
    while True:
        for shard_idx in range(shard0 if first_pass else 0, len(paths)):
            tokens = np.load(paths[shard_idx], mmap_mode="r")
            starts = np.flatnonzero(tokens == BOS_ID)
            ends = np.append(starts[1:], len(tokens))
            resuming_here = first_pass and shard_idx == shard0
            first = _next_doc_index(doc0 if resuming_here else -1, rank, world_size)
            for i in range(first, len(starts), world_size):
                yield tokens[starts[i] : ends[i]], (shard_idx, i, epoch)
        first_pass = False
        epoch += 1


def choose_document(lengths, remaining):
    """Which buffer slot goes next into a row with `remaining` free positions.

    Returns (slot, tokens to place, tokens cropped): the largest document that fits entirely, or,
    when none fits, the shortest one cropped to fill the space exactly (it wastes the least).
    """
    fitting = np.where(lengths <= remaining, lengths, -1)
    best = int(fitting.argmax())
    if fitting[best] > 0:
        return best, int(lengths[best]), 0
    best = int(lengths.argmin())
    return best, remaining, int(lengths[best]) - remaining


def packed_batches(
    dataset,
    B,
    T,
    split,
    device="cuda",
    resume_state=None,
    buffer_size=1000,
    rank=None,
    world_size=None,
    stats=None,
):
    """Infinite iterator of (inputs, targets, state), each of shape (B, T), on `device`.

    The inputs and targets are views into persistent buffers that are overwritten by the next
    batch, so use them (or copy them) before asking for the next one. `stats`, if given, is a dict
    that accumulates `tokens_used` and `tokens_cropped`.
    """
    if rank is None or world_size is None:
        _, rank, _, world_size = get_dist_info()
    paths = shard_paths(resolve_dataset(dataset), split)
    docs = documents(paths, rank, world_size, resume_state)
    row_capacity = T + 1
    if stats is not None:
        stats.setdefault("tokens_used", 0)
        stats.setdefault("tokens_cropped", 0)

    # a fixed number of slots, each with a document and its length
    slots = [np.empty(0, dtype=np.uint16) for _ in range(buffer_size)]
    lengths = np.zeros(buffer_size, dtype=np.int64)
    state = (0, 0, 1)  # overwritten by fill() below

    def fill(slot):
        nonlocal state
        doc, state = next(docs)
        slots[slot] = doc
        lengths[slot] = len(doc)

    for slot in range(buffer_size):
        fill(slot)

    # Pre-allocate buffers once: layout is [inputs (B*T) | targets (B*T)]
    # This gives us contiguous views and a single host-to-device transfer
    use_cuda = torch.device(device).type == "cuda"
    row_buffer = torch.empty((B, row_capacity), dtype=torch.long)
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=use_cuda)
    gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device=device)
    cpu_inputs = cpu_buffer[: B * T].view(B, T)
    cpu_targets = cpu_buffer[B * T :].view(B, T)
    inputs = gpu_buffer[: B * T].view(B, T)
    targets = gpu_buffer[B * T :].view(B, T)

    while True:
        for row in range(B):
            pos = 0
            while pos < row_capacity:
                remaining = row_capacity - pos
                best, n, cropped = choose_document(lengths, remaining)
                row_buffer[row, pos : pos + n] = torch.from_numpy(slots[best][:n].astype(np.int64))
                pos += n
                if stats is not None:
                    stats["tokens_used"] += n
                    stats["tokens_cropped"] += cropped
                fill(best)

        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])
        gpu_buffer.copy_(cpu_buffer, non_blocking=use_cuda)
        yield inputs, targets, state


def packed_batches_without_state(*args, **kwargs):
    """Like packed_batches, but yields (inputs, targets) only, as evaluate_bpb expects."""
    for inputs, targets, _ in packed_batches(*args, **kwargs):
        yield inputs, targets
