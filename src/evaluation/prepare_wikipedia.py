"""Build an out-of-distribution evaluation set from one shard of the Spanish Wikipedia.

Downloads one parquet file (167 MB) from wikimedia/wikipedia, samples articles at random, and
writes them in the format of the pretraining shards (uint16 tokens, `<|endoftext|>` at every
document start). The set is for evaluation only: it never goes into the repository or the training.

    python -m src.evaluation.prepare_wikipedia --out ~/data/eval/wikipedia_es_val.npy
"""

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

BOS_ID = 0
SHARD = "20231101.es/train-00010-of-00013.parquet"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("~/data/eval/wikipedia_es"))
    parser.add_argument(
        "--tokenizer", type=Path, default=Path("artifacts/tokenizer/v1/tokenizer.json")
    )
    parser.add_argument("--docs", type=int, default=5000)
    parser.add_argument("--min-chars", type=int, default=1500, help="skips the stubs")
    parser.add_argument("--max-tokens", type=int, default=2048, help="per document")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    path = hf_hub_download(
        "wikimedia/wikipedia",
        SHARD,
        repo_type="dataset",
        local_dir=args.cache_dir.expanduser(),
    )
    texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    print(f"{len(texts):,} articles in the shard")

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.encode_special_tokens = True
    docs = []
    for i in np.random.default_rng(args.seed).permutation(len(texts)):
        text = texts[i]
        if len(text) < args.min_chars:
            continue
        ids = tokenizer.encode(text[:12000], add_special_tokens=False).ids[: args.max_tokens]
        docs.append(np.concatenate([[BOS_ID], ids]).astype(np.uint16))
        if len(docs) == args.docs:
            break

    tokens = np.concatenate(docs)
    args.out.expanduser().parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out.expanduser(), tokens)
    print(f"{len(docs)} documents, {len(tokens):,} tokens -> {args.out}")


if __name__ == "__main__":
    main()
