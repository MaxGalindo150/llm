"""Saving and loading model, optimizer and training state.

Adapted from nanochat/checkpoint_manager.py (MIT, see THIRD_PARTY_NOTICES.md). The optimizer state
is sharded across the ranks, so every rank saves its own file.
"""

import json
import os
import re

import torch


def save_checkpoint(checkpoint_dir, step, model_data, optimizer_data, meta_data, rank=0):
    if rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        torch.save(model_data, os.path.join(checkpoint_dir, f"model_{step:06d}.pt"))
        with open(
            os.path.join(checkpoint_dir, f"meta_{step:06d}.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(meta_data, f, indent=2)
    # the optimizer state is sharded across ranks, so each rank must save its own
    if optimizer_data is not None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        torch.save(
            optimizer_data, os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank:d}.pt")
        )


def load_checkpoint(checkpoint_dir, step, device, load_optimizer=False, rank=0):
    model_data = torch.load(
        os.path.join(checkpoint_dir, f"model_{step:06d}.pt"), map_location=device
    )
    optimizer_data = None
    if load_optimizer:
        optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank:d}.pt")
        optimizer_data = torch.load(optimizer_path, map_location=device)
    with open(os.path.join(checkpoint_dir, f"meta_{step:06d}.json"), encoding="utf-8") as f:
        meta_data = json.load(f)
    return model_data, optimizer_data, meta_data


def find_last_step(checkpoint_dir):
    """The highest step with a saved model in `checkpoint_dir`."""
    files = [f for f in os.listdir(checkpoint_dir) if re.search(r"model_(\d+)\.pt$", f)]
    if not files:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
    return max(int(f.split("_")[-1].split(".")[0]) for f in files)
