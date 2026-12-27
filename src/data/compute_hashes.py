"""Stage 1 (partial): write a light per-document table with a text hash.

For every downloaded shard it writes `$DATA_DIR/features/hashes/<corpus>__<shard>.parquet` with
id, hash (xxh64 of the normalized text), number of characters and a group column
(top-level domain for the web corpora, `dataset_name` for LatamGPT). No text is stored.
The hash table is used to measure duplicates inside and across corpora.
"""

import os
import time
from multiprocessing import Pool
from pathlib import Path
from urllib.parse import urlparse

import pyarrow as pa
import pyarrow.parquet as pq
import xxhash

DATA_DIR = Path(os.environ.get("DATA_DIR", "~/data")).expanduser()
OUT_DIR = DATA_DIR / "features" / "hashes"
BATCH_SIZE = 20_000

FILES = (
    [
        ("fineweb2", p)
        for p in sorted((DATA_DIR / "fineweb-2/data/spa_Latn/train").glob("*.parquet"))
    ]
    + [("hq", p) for p in sorted((DATA_DIR / "fineweb2-hq/spa_Latn").glob("*.parquet"))]
    + [("latamgpt", p) for p in sorted((DATA_DIR / "latamgpt").glob("train-*.parquet"))]
)


def text_hash(text):
    return xxhash.xxh64_intdigest(" ".join(text.lower().split()).encode("utf-8", "replace"))


def url_tld(url):
    try:
        host = urlparse(url).hostname
    except ValueError:
        return None
    return host.rsplit(".", 1)[-1] if host else None


def process(item):
    corpus, path = item
    out = OUT_DIR / f"{corpus}__{path.stem}.parquet"
    if out.exists():
        return f"{corpus}/{path.stem}: already done"
    start = time.time()
    group_col = "dataset_name" if corpus == "latamgpt" else "url"
    parts = []
    n = 0
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=BATCH_SIZE, columns=["id", "text", group_col]
    ):
        ids = batch.column("id").to_pylist()
        texts = batch.column("text").to_pylist()
        groups = batch.column(group_col).to_pylist()
        if corpus != "latamgpt":
            groups = [url_tld(u) for u in groups]
        parts.append(
            pa.table(
                {
                    "id": ids,
                    "hash": pa.array([text_hash(t) for t in texts], type=pa.uint64()),
                    "nchars": pa.array([len(t) for t in texts], type=pa.int32()),
                    "group": groups,
                }
            )
        )
        n += len(ids)
    table = pa.concat_tables(parts)
    pq.write_table(table, out)
    return f"{corpus}/{path.stem}: {n:,} docs in {time.time() - start:.0f}s"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{len(FILES)} files", flush=True)
    with Pool(5) as pool:
        for line in pool.imap_unordered(process, FILES):
            print(line, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
