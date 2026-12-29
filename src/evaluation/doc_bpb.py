"""Bits per byte of a checkpoint, document by document, grouped by overlap with the training set.

Takes the fractions that overlap.py saved. Every document is cropped to the context length and
evaluated alone.

    python -m src.evaluation.doc_bpb --run-dir ~/data/runs/d12_latam_v0 --step 2808 \
        --eval-set ~/data/pretrain_latam_v0/val.npy --seen-fraction /tmp/val_seen_fraction.npy
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.model.model import ModelConfig, Transformer

BOS_ID = 0
BUCKETS = [  # (name, lower bound, upper bound of the seen fraction, the lower bound is excluded)
    ("nothing seen", -1.0, 0.0),
    ("(0, 0.1]", 0.0, 0.1),
    ("(0.1, 0.5]", 0.1, 0.5),
    ("(0.5, 0.9]", 0.5, 0.9),
    ("(0.9, 1]", 0.9, 1.0),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("~/data/pretrain_latam_v0"))
    parser.add_argument("--eval-set", type=Path, required=True)
    parser.add_argument("--seen-fraction", type=Path, required=True)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser()

    meta = json.loads((run_dir / f"meta_{args.step:06d}.json").read_text())
    with torch.device("meta"):
        model = Transformer(ModelConfig(**meta["model_config"]))
    model.to_empty(device="cuda")
    model.init_weights()
    state = torch.load(run_dir / f"model_{args.step:06d}.pt", map_location="cuda")
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()
    token_bytes = torch.from_numpy(np.load(args.dataset.expanduser() / "token_bytes.npy")).cuda()

    tokens = np.load(args.eval_set.expanduser())
    starts = np.flatnonzero(tokens == BOS_ID)
    ends = np.append(starts[1:], len(tokens))
    fraction = np.load(args.seen_fraction.expanduser())
    assert len(fraction) == len(starts), "the fractions are from another evaluation set"

    nats = np.zeros(len(starts))
    num_bytes = np.zeros(len(starts))
    num_tokens = np.zeros(len(starts), dtype=int)
    with torch.no_grad():
        for doc, (start, end) in enumerate(zip(starts, ends, strict=True)):
            ids = torch.from_numpy(
                tokens[start : min(end, start + args.max_seq_len + 1)].astype(np.int64)
            )
            if len(ids) < 3:
                continue
            x, y = ids[:-1][None].cuda(), ids[1:][None].cuda()
            loss = model(x, y, loss_reduction="none").view(-1)
            target_bytes = token_bytes[y.view(-1)]
            nats[doc] = (loss * (target_bytes > 0)).sum().item()
            num_bytes[doc] = target_bytes.sum().item()
            num_tokens[doc] = len(y.view(-1))

    def bpb(mask):
        return nats[mask].sum() / math.log(2) / num_bytes[mask].sum()

    known = ~np.isnan(fraction)
    print(f"all documents: {bpb(np.ones(len(fraction), bool)):.4f} bpb ({len(fraction)} docs)")
    print(f"{'seen fraction':16s} {'docs':>6s} {'% tokens':>9s} {'bpb':>7s}")
    for name, low, high in BUCKETS:
        mask = known & (fraction > low) & (fraction <= high)
        if mask.any():
            print(
                f"{name:16s} {mask.sum():6d} {num_tokens[mask].sum() / num_tokens.sum():9.1%} {bpb(mask):7.4f}"
            )
    low_overlap = known & (fraction <= 0.1)
    share = num_tokens[low_overlap].sum() / num_tokens.sum()
    print(
        f"documents with an overlap of at most 0.1: {bpb(low_overlap):.4f} bpb ({share:.1%} of the tokens)"
    )


if __name__ == "__main__":
    main()
