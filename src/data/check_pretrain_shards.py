"""Checks a dataset written by build_pretrain_shards.py.

For every shard: dtype and ids in range, every document starts with <|endoftext|> and no other
special token appears, the counts match the manifest, and on a sample of documents the sum of the
token bytes equals the bytes of the decoded text (so bits per byte can be computed from the
tokens). On the training shards it also checks that no document of the evaluation set is in a
sample of the shard.

Usage (from the repository root):
    python -m src.data.check_pretrain_shards pretrain_v1
"""

import argparse
import json
import sys

import numpy as np
import pyarrow.parquet as pq

from src.data.build_pretrain_shards import BOS_ID, DATA_DIR, load_tokenizer, special_ids
from src.data.build_tokenizer_corpus import doc_hash


def check_shard(name, tokens, tk, special, token_bytes, sample_docs, eval_hashes, rng):
    problems = []
    if tokens.dtype != np.uint16:
        problems.append(f"dtype {tokens.dtype}")
    if int(tokens.max()) >= tk.get_vocab_size():
        problems.append("token id out of range")
        print(f"{name}: {problems}")
        return 0, problems
    starts = np.flatnonzero(tokens == BOS_ID)
    if len(starts) == 0 or starts[0] != 0:
        problems.append("the shard does not start with <|endoftext|>")
    n_special = int(np.isin(tokens, list(special)).sum())
    if n_special != len(starts):
        problems.append(f"{n_special - len(starts)} special tokens inside the documents")
    ends = np.append(starts[1:], len(tokens))
    mismatches, overlaps = 0, 0
    for i in rng.choice(len(starts), size=min(sample_docs, len(starts)), replace=False):
        ids = tokens[starts[i] + 1 : ends[i]]
        text = tk.decode(ids.tolist(), skip_special_tokens=False)
        if len(text.encode("utf-8")) != int(token_bytes[ids].sum()):
            mismatches += 1
        if eval_hashes is not None and doc_hash(text) in eval_hashes:
            overlaps += 1
    if mismatches:
        problems.append(f"{mismatches} documents where the token bytes differ from the text bytes")
    if overlaps:
        problems.append(f"{overlaps} documents also in the evaluation set")
    print(
        f"{name}: {len(tokens):,} tokens, {len(starts):,} docs -> {'OK' if not problems else problems}"
    )
    return len(starts), problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="pretrain_v1")
    parser.add_argument("--sample-docs", type=int, default=2_000)
    args = parser.parse_args()
    data = DATA_DIR / args.dataset
    manifest = json.loads((data / "manifest.json").read_text())
    tk = load_tokenizer(manifest["tokenizer"])
    special = special_ids(manifest["tokenizer"])
    token_bytes = np.load(data / "token_bytes.npy")
    eval_texts = pq.read_table(DATA_DIR / "eval" / "eval.parquet", columns=["text"]).column("text")
    eval_hashes = {doc_hash(t) for t in eval_texts.to_pylist()}
    rng = np.random.default_rng(0)

    failures = []
    for shard in manifest["train"]["shards"]:
        tokens = np.load(data / shard["file"], mmap_mode="r")
        n_docs, problems = check_shard(
            shard["file"], tokens, tk, special, token_bytes, args.sample_docs, eval_hashes, rng
        )
        if n_docs != shard["docs"] or len(tokens) != shard["tokens"]:
            problems.append("the counts differ from the manifest")
        failures += problems
    val = np.load(data / manifest["val"]["file"], mmap_mode="r")
    n_docs, problems = check_shard(
        "val.npy", val, tk, special, token_bytes, args.sample_docs, None, rng
    )
    if n_docs != manifest["val"]["docs"] or len(val) != manifest["val"]["tokens"]:
        problems.append("the counts differ from the manifest")
    failures += problems
    print("ALL OK" if not failures else f"{len(failures)} PROBLEMS")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
