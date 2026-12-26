"""Build the fixed evaluation set used to compare tokenizers.

Documents come from shard 0 of each corpus. Tokenizer training data must come
from other shards, so train and eval are disjoint at the file level.
"""

import hashlib
import json
import os
import random
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import pyarrow.parquet as pq

DATA_DIR = Path(os.environ.get("DATA_DIR", "~/data")).expanduser()
OUT_DIR = DATA_DIR / "eval"

SEED = 42
MIN_CHARS = 200
BATCH_SIZE = 50_000

FINEWEB_FILE = DATA_DIR / "fineweb-2/data/spa_Latn/train/000_00000.parquet"
LATAM_FILE = DATA_DIR / "latamgpt/train-00000-of-00101.parquet"
REVISIONS = {
    "HuggingFaceFW/fineweb-2": "af9c13333eb981300149d5ca60a8e9d659b276b9",
    "latam-gpt/LatamGPT-Corpus-1.0": "f29566d17128a96b9e172a156b0d8c92fe24b8d4",
}

# source name -> (documents wanted, candidates kept per batch)
TARGETS = {
    "latam_mx": (2000, 120),
    "fineweb_mx": (2000, 60),
    "fineweb_other": (1000, 30),
}


def url_tld(url):
    try:
        host = urlparse(url).hostname
    except ValueError:
        return None
    if not host:
        return None
    return host.rsplit(".", 1)[-1]


def is_latam_mx(df):
    countries = df["country"].fillna("")
    return (
        (df["language"] == "spanish")
        & countries.str.contains("Mexico")
        & (countries.str.count(",") <= 1)
    )


def collect(path, columns, keep, per_batch, rng):
    parts = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_SIZE, columns=columns):
        df = batch.to_pandas()
        df = df[keep(df) & (df["text"].str.len() >= MIN_CHARS)]
        if len(df):
            parts.append(df.sample(min(per_batch, len(df)), random_state=rng.randint(0, 10**6)))
    return pd.concat(parts, ignore_index=True)


def main():
    rng = random.Random(SEED)
    pools = {
        "latam_mx": collect(
            LATAM_FILE,
            ["id", "text", "country", "language"],
            is_latam_mx,
            TARGETS["latam_mx"][1],
            rng,
        ),
        "fineweb_mx": collect(
            FINEWEB_FILE,
            ["id", "text", "url"],
            lambda d: d["url"].map(url_tld) == "mx",
            TARGETS["fineweb_mx"][1],
            rng,
        ),
        "fineweb_other": collect(
            FINEWEB_FILE,
            ["id", "text", "url"],
            lambda d: d["url"].map(url_tld) != "mx",
            TARGETS["fineweb_other"][1],
            rng,
        ),
    }

    seen = set()
    parts = []
    counts = {}
    for source, pool in pools.items():
        wanted = TARGETS[source][0]
        pool = pool.sample(frac=1, random_state=SEED)
        rows = []
        for doc_id, text in zip(pool["id"], pool["text"]):
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            rows.append({"id": doc_id, "source": source, "text": text})
            if len(rows) == wanted:
                break
        counts[source] = len(rows)
        parts.append(pd.DataFrame(rows))

    eval_set = pd.concat(parts, ignore_index=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eval_set.to_parquet(OUT_DIR / "eval.parquet", index=False)

    manifest = {
        "seed": SEED,
        "min_chars": MIN_CHARS,
        "revisions": REVISIONS,
        "files": {
            "fineweb": str(FINEWEB_FILE.relative_to(DATA_DIR)),
            "latamgpt": str(LATAM_FILE.relative_to(DATA_DIR)),
        },
        "counts": counts,
        "total_chars": int(eval_set["text"].str.len().sum()),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
