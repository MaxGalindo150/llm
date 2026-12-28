"""Stage 3: tokenize the pre-training text into shuffled `uint16` shards.

The input is the text corpus written by build_tokenizer_corpus.py (one parquet per bucket and
source, with the columns `bucket` and `text`), built with the pre-training byte budget:

    python src/data/build_tokenizer_corpus.py --total-gb 7.5 --informal-share 0.05 --out pretrain_text

Steps
  1. scatter: documents go to a random bin, so each shard mixes all the buckets (an external
     shuffle: the corpus does not need to fit in memory).
  2. tokenize: each bin is shuffled and tokenized, and written as one shard `train_XXXX.npy`.
     Every document starts with the token <|endoftext|> (id 0), which marks where it begins.
  3. the evaluation documents become the validation shard `val.npy` (they were removed from the
     training text by hash), with the same cleaning as the training text.
  4. `token_bytes.npy` has the number of bytes of each token (0 for the special tokens), which
     the bits per byte metric needs, and `manifest.json` records the counts.

Usage (from the repository root):
    python -m src.data.build_pretrain_shards --text-dir pretrain_text --out pretrain_v1
    python -m src.data.build_pretrain_shards --text-dir tokenizer_corpus --out pretrain_smoke \\
        --max-docs-per-file 2000 --bins 2
"""

import argparse
import hashlib
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from src.data.build_tokenizer_corpus import cap_text, clean_text

DATA_DIR = Path(os.environ.get("DATA_DIR", "~/data")).expanduser()
TOKENIZER_PATH = Path("artifacts/tokenizer/v1/tokenizer.json")
BOS_ID = 0  # <|endoftext|>
BYTES_PER_TOKEN_GUESS = 4.9  # to size the number of shards before tokenizing
CHUNK_DOCS = 2_000
SCHEMA = pa.schema([("bucket", pa.string()), ("text", pa.string())])


def load_tokenizer(path):
    tk = Tokenizer.from_file(str(path))
    # a literal "<|endoftext|>" inside a web page must be plain text, not the special token
    tk.encode_special_tokens = True
    return tk


def special_ids(path):
    added = json.loads(Path(path).read_text())["added_tokens"]
    return {t["id"] for t in added if t["special"]}


def token_byte_lengths(path, vocab_size):
    """Bytes of every token. The vocabulary is byte-level: each character is one byte."""
    spec = special_ids(path)
    lengths = np.zeros(vocab_size, dtype=np.int32)
    for token, i in json.loads(Path(path).read_text())["model"]["vocab"].items():
        if i not in spec:
            lengths[i] = len(token)
    missing = [i for i in range(vocab_size) if i not in spec and lengths[i] == 0]
    assert not missing, f"tokens without a byte length: {missing[:5]}"
    return lengths


def estimate_bytes(files):
    total = 0
    for f in files:
        meta = pq.ParquetFile(f).metadata
        col = meta.schema.names.index("text")
        total += sum(
            meta.row_group(g).column(col).total_uncompressed_size
            for g in range(meta.num_row_groups)
        )
    return total


def scatter(files, n_bins, seed, tmp_dir, max_docs_per_file):
    rng = np.random.default_rng(seed)
    writers = [None] * n_bins
    docs, bytes_ = Counter(), Counter()
    for f in files:
        seen = 0
        for batch in pq.ParquetFile(f).iter_batches(batch_size=5_000, columns=["bucket", "text"]):
            if max_docs_per_file:
                if seen >= max_docs_per_file:
                    break
                batch = batch.slice(0, max_docs_per_file - seen)
            seen += batch.num_rows
            table = pa.Table.from_batches([batch]).cast(SCHEMA)
            lengths = pc.binary_length(table.column("text")).to_numpy()
            for bucket, n in zip(table.column("bucket").to_pylist(), lengths):
                docs[bucket] += 1
                bytes_[bucket] += int(n)
            bins = rng.integers(0, n_bins, size=table.num_rows)
            for b in np.unique(bins):
                if writers[b] is None:
                    writers[b] = pq.ParquetWriter(tmp_dir / f"bin_{b:04d}.parquet", SCHEMA)
                writers[b].write_table(table.filter(pa.array(bins == b)))
        print(f"  scattered {f.parent.name}/{f.name}", flush=True)
    for w in writers:
        if w is not None:
            w.close()
    return docs, bytes_


def encode_docs(tk, texts):
    """Token arrays of the documents, each one starting with BOS."""
    arrays = []
    for enc in tk.encode_batch(texts, add_special_tokens=False):
        ids = np.empty(len(enc.ids) + 1, dtype=np.uint16)
        ids[0] = BOS_ID
        ids[1:] = enc.ids
        arrays.append(ids)
    return arrays


def tokenize_bin(path, tk, seed, out_path):
    table = pq.read_table(path)
    texts = table.column("text").to_pylist()
    buckets = table.column("bucket").to_pylist()
    order = np.random.default_rng(seed).permutation(len(texts))
    arrays, tokens = [], Counter()
    for start in range(0, len(order), CHUNK_DOCS):
        idx = order[start : start + CHUNK_DOCS]
        for i, ids in zip(idx, encode_docs(tk, [texts[i] for i in idx])):
            arrays.append(ids)
            tokens[buckets[i]] += len(ids)
    np.save(out_path, np.concatenate(arrays))
    return len(texts), tokens


def tokenize_validation(tk, eval_path, out_path):
    texts = pq.read_table(eval_path, columns=["text"]).column("text").to_pylist()
    texts = [cap_text(clean_text(t)) for t in texts]
    arrays = []
    for start in range(0, len(texts), CHUNK_DOCS):
        arrays += encode_docs(tk, texts[start : start + CHUNK_DOCS])
    np.save(out_path, np.concatenate(arrays))
    return len(texts), sum(len(a) for a in arrays)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text-dir", default="pretrain_text")
    parser.add_argument("--out", default="pretrain_v1")
    parser.add_argument("--tokenizer", default=str(TOKENIZER_PATH))
    parser.add_argument("--shard-tokens", type=int, default=100_000_000)
    parser.add_argument("--bins", type=int, default=0, help="number of shards (0: from the size)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=8, help="threads of the Rust tokenizer")
    parser.add_argument("--max-docs-per-file", type=int, default=0, help="for smoke tests")
    args = parser.parse_args()
    os.environ.setdefault("RAYON_NUM_THREADS", str(args.threads))
    start = time.time()

    text_dir, out_dir = DATA_DIR / args.text_dir, DATA_DIR / args.out
    files = sorted(text_dir.glob("*/*.parquet"))
    assert files, f"no parquet files in {text_dir}/<bucket>/"
    tk = load_tokenizer(args.tokenizer)
    vocab_size = tk.get_vocab_size()
    assert vocab_size <= 2**16, "the shards are uint16"

    est_bytes = estimate_bytes(files)
    n_bins = args.bins or max(1, round(est_bytes / BYTES_PER_TOKEN_GUESS / args.shard_tokens))
    print(f"{len(files)} files, ~{est_bytes / 1e9:.2f} GB of text -> {n_bins} shards", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_bins"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir()
    docs, bytes_ = scatter(files, n_bins, args.seed, tmp_dir, args.max_docs_per_file)

    shards, tokens_by_bucket = [], Counter()
    for b, bin_path in enumerate(sorted(tmp_dir.glob("bin_*.parquet"))):
        name = f"train_{b:04d}.npy"
        n_docs, tokens = tokenize_bin(bin_path, tk, args.seed + b, out_dir / name)
        tokens_by_bucket.update(tokens)
        shards.append({"file": name, "docs": n_docs, "tokens": sum(tokens.values())})
        print(f"  {name}: {n_docs:,} docs, {shards[-1]['tokens']:,} tokens", flush=True)
    shutil.rmtree(tmp_dir)

    val_docs, val_tokens = tokenize_validation(
        tk, DATA_DIR / "eval" / "eval.parquet", out_dir / "val.npy"
    )
    np.save(out_dir / "token_bytes.npy", token_byte_lengths(args.tokenizer, vocab_size))

    train_tokens = sum(s["tokens"] for s in shards)
    manifest = {
        "seed": args.seed,
        "text_dir": args.text_dir,
        "tokenizer": args.tokenizer,
        "tokenizer_sha256": hashlib.sha256(Path(args.tokenizer).read_bytes()).hexdigest(),
        "vocab_size": vocab_size,
        "bos_id": BOS_ID,
        "dtype": "uint16",
        "max_docs_per_file": args.max_docs_per_file,
        "train": {
            "shards": shards,
            "docs": sum(s["docs"] for s in shards),
            "tokens": train_tokens,
            "bytes": sum(bytes_.values()),
            "bytes_per_token": round(sum(bytes_.values()) / train_tokens, 4),
            "docs_by_bucket": dict(docs),
            "bytes_by_bucket": dict(bytes_),
            "tokens_by_bucket": dict(tokens_by_bucket),
        },
        "val": {"file": "val.npy", "docs": val_docs, "tokens": val_tokens},
        "seconds": round(time.time() - start),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("train", "val", "seconds")}, indent=2)[:1800])


if __name__ == "__main__":
    main()
