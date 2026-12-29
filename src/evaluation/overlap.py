"""How much of an evaluation set already appears in the training shards.

For every document of the evaluation set, the fraction of its 13-token windows (the usual
contamination test) that appear somewhere in the training tokens. Only the windows of the
evaluation set are kept in memory, and the training shards are streamed. It finds exact
repetitions, not paraphrases.

    python -m src.evaluation.overlap --eval-set ~/data/pretrain_latam_v0/val.npy \
        --out /tmp/val_seen_fraction.npy
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

BOS_ID = 0
WINDOW = 13
CHUNK = 20_000_000
MULTIPLIERS = np.random.default_rng(0).integers(1, 2**63, size=WINDOW, dtype=np.uint64) | np.uint64(
    1
)


def window_hashes(tokens):
    """The hash of every window of WINDOW tokens, and whether the window has no BOS inside."""
    n = len(tokens) - WINDOW + 1
    if n <= 0:
        return np.empty(0, np.uint64), np.empty(0, bool)
    hashes = np.zeros(n, dtype=np.uint64)
    for k in range(WINDOW):
        hashes += tokens[k : k + n].astype(np.uint64) * MULTIPLIERS[k]  # wraps around on purpose
    zeros = np.concatenate([[0], np.cumsum(tokens == BOS_ID, dtype=np.int32)])
    return hashes, (zeros[WINDOW:] - zeros[:-WINDOW]) == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("~/data/pretrain_latam_v0"))
    parser.add_argument("--eval-set", type=Path, required=True, help=".npy with BOS-delimited docs")
    parser.add_argument("--out", type=Path, required=True, help="where to save the fractions")
    args = parser.parse_args()
    dataset = args.dataset.expanduser()

    tokens = np.load(args.eval_set.expanduser())
    hashes, valid = window_hashes(tokens)
    doc_starts = np.flatnonzero(tokens == BOS_ID)
    doc_of_window = np.searchsorted(doc_starts, np.arange(len(hashes)), side="right") - 1
    distinct = np.unique(hashes[valid])
    print(f"{len(doc_starts):,} docs, {len(tokens):,} tokens, {len(distinct):,} distinct windows")

    found = np.zeros(len(distinct), dtype=bool)
    manifest = json.loads((dataset / "manifest.json").read_text())
    start = time.time()
    for shard in manifest["train"]["shards"]:
        shard_tokens = np.load(dataset / shard["file"], mmap_mode="r")
        for offset in range(0, len(shard_tokens), CHUNK):
            segment = np.asarray(shard_tokens[offset : offset + CHUNK + WINDOW - 1])
            segment_hashes, segment_valid = window_hashes(segment)
            segment_hashes = segment_hashes[segment_valid]
            index = np.minimum(np.searchsorted(distinct, segment_hashes), len(distinct) - 1)
            found[index[distinct[index] == segment_hashes]] = True
        print(
            f"  {shard['file']}: {found.mean():.1%} of the windows seen | {time.time() - start:.0f}s"
        )

    seen = np.zeros(len(hashes), dtype=bool)
    seen[valid] = found[np.searchsorted(distinct, hashes[valid])]
    fraction = np.full(
        len(doc_starts), np.nan
    )  # NaN: no valid window (a document that is too short)
    for doc in range(len(doc_starts)):
        mask = (doc_of_window == doc) & valid
        if mask.any():
            fraction[doc] = seen[mask].mean()
    args.out.expanduser().parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out.expanduser(), fraction)
    print(f"windows seen in the training set: {seen[valid].mean():.1%}")


if __name__ == "__main__":
    main()
