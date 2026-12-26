"""Stage 1 (informal pass): per-document signals of informal Mexican Spanish, plus the site hostname.

Writes `$DATA_DIR/features_informal/<corpus>__<shard>.parquet` (no text). Evaluation shards are skipped.
Stage 2 can combine these columns with the main feature tables through (corpus, shard, id).

Usage:
    python src/data/compute_informal_features.py --procs 4
"""

import argparse
import os
import re
import time
from multiprocessing import Pool
from pathlib import Path
from urllib.parse import urlparse

import pyarrow as pa
import pyarrow.parquet as pq

DATA_DIR = Path(os.environ.get("DATA_DIR", "~/data")).expanduser()
OUT_DIR = DATA_DIR / "features_informal"
BATCH_SIZE = 10_000
EVAL_SHARDS = {("fineweb2", "000_00000"), ("hq", "000_00000"), ("latamgpt", "train-00000-of-00101")}

FILES = (
    [
        ("fineweb2", p)
        for p in sorted((DATA_DIR / "fineweb-2/data/spa_Latn/train").glob("*.parquet"))
    ]
    + [("hq", p) for p in sorted((DATA_DIR / "fineweb2-hq/spa_Latn").glob("*.parquet"))]
    + [("latamgpt", p) for p in sorted((DATA_DIR / "latamgpt").glob("train-*.parquet"))]
)
FILES = [(c, p) for c, p in FILES if (c, p.stem) not in EVAL_SHARDS]

SLANG = re.compile(
    r"\b(?:wey(?:es)?|g[uü]ey(?:es)?|neta|chid[oa]s?|órale|orale|ahorita|chamba|chambear|chav[oa]s?|cuates?|carnal(?:es)?"
    r"|fresas?|padrísimo|no manches|no mames|qué onda|que onda|ni modo|chale|chingón|chingona|chingada|chingar|pinche"
    r"|morr[oa]s?|cabrón|cabron|pendej[oa]s?|güer[oa]s?|platicar|desmadre|chelas?|cheve)\b",
    re.IGNORECASE,
)
LAUGH = re.compile(r"\b(?:ja){2,}\b|\b(?:je){2,}\b|\bx+d+\b|\bjs{2,}\b|\blol\b", re.IGNORECASE)
CHAT_ABBR = re.compile(r"\b(?:xq|pq|tmb|tb|bn|mjr|q|k|ke|pls|plis|porfa|porfavor)\b", re.IGNORECASE)
EMOJI = re.compile("[\U0001f300-\U0001faff\u2600-\u27bf]")
ELONGATION = re.compile(r"([a-záéíóúñ])\1{3,}", re.IGNORECASE)
URL_FORUM = re.compile(
    r"foro|forum|comment|comentario|blogspot|wordpress|opinion|opiniones|review|resena|reseña|respuestas|answers|yahoo|chat|discusion|hilo|thread|tema",
    re.IGNORECASE,
)

SCHEMA = pa.schema(
    [
        ("corpus", pa.string()),
        ("shard", pa.string()),
        ("id", pa.string()),
        ("host", pa.string()),
        ("url_forum", pa.bool_()),
        ("n_words", pa.int32()),
        ("n_slang", pa.int32()),
        ("n_laugh", pa.int32()),
        ("n_chat_abbr", pa.int32()),
        ("n_emoji", pa.int32()),
        ("n_elongation", pa.int32()),
    ]
)


def host_of(url):
    try:
        h = urlparse(url).hostname or ""
    except ValueError:
        return None
    return h[4:] if h.startswith("www.") else h or None


def process(item):
    corpus, path = item
    out = OUT_DIR / f"{corpus}__{path.stem}.parquet"
    if out.exists():
        return f"{corpus}/{path.stem}: already done"
    start = time.time()
    columns = ["id", "text"] + ([] if corpus == "latamgpt" else ["url"])
    tmp = out.with_suffix(".tmp")
    n = 0
    with pq.ParquetWriter(tmp, SCHEMA) as writer:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_SIZE, columns=columns):
            d = batch.to_pydict()
            rows = []
            for i, text in enumerate(d["text"]):
                url = d["url"][i] if "url" in d else None
                rows.append(
                    {
                        "corpus": corpus,
                        "shard": path.stem,
                        "id": d["id"][i],
                        "host": host_of(url) if url else None,
                        "url_forum": bool(url and URL_FORUM.search(url)),
                        "n_words": len(text.split()),
                        "n_slang": len(SLANG.findall(text)),
                        "n_laugh": len(LAUGH.findall(text)),
                        "n_chat_abbr": len(CHAT_ABBR.findall(text)),
                        "n_emoji": len(EMOJI.findall(text)),
                        "n_elongation": len(ELONGATION.findall(text)),
                    }
                )
            writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
            n += len(rows)
    tmp.rename(out)
    return f"{corpus}/{path.stem}: {n:,} docs in {time.time() - start:.0f}s"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--procs", type=int, default=4)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{len(FILES)} files", flush=True)
    with Pool(args.procs) as pool:
        for line in pool.imap_unordered(process, FILES):
            print(line, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
