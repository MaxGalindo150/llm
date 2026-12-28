"""Stage 2: build the tokenizer training corpus from the stage 1 feature tables.

Steps
  1. select: filter, assign dialect buckets, remove duplicates and evaluation documents,
     and sample documents per bucket until each byte budget is filled. Writes selected.parquet.
  2. extract: read the chosen documents, repair encoding, normalize to NFC, drop documents that are
     mostly in another language, cap the length, and write one parquet per bucket and shard.

Usage:
    python src/data/build_tokenizer_corpus.py --total-gb 1 --out tokenizer_corpus_proto
    python src/data/build_tokenizer_corpus.py --total-gb 5 --out tokenizer_corpus
    python src/data/build_tokenizer_corpus.py --total-gb 5 --dry-run     # selection only
"""

import argparse
import json
import os
import random
import re
import time
import unicodedata
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import xxhash

DATA_DIR = Path(os.environ.get("DATA_DIR", "~/data")).expanduser()
EVAL_SHARDS = {("fineweb2", "000_00000"), ("hq", "000_00000"), ("latamgpt", "train-00000-of-00101")}
CAP_BYTES = 20_000
MARGIN = 1.05  # select a little more than the budget to absorb the text-level filters
MIN_CHARS = 200
MIN_TILDES, TILDES_MIN_CHARS = 0.005, 1000
MAX_RESIDUAL = 3
MIN_LANGUAGE_SCORE = 0.98
MAX_NON_ES_WINDOWS = 0.5
EN_MIN_SCORE = 0.9
BASE_MIX = {"mexico": 0.35, "general": 0.45, "spain": 0.07, "voseo": 0.02, "english": 0.08}
INFORMAL_MARGIN = 2.0  # the text-level informal score drops many candidates
INFORMAL_MIN_SCORE = 2
INFORMAL_MIN_WORDS = 20
INFORMAL_COLUMNS = [
    "corpus",
    "shard",
    "id",
    "n_words",
    "n_slang",
    "n_laugh",
    "n_chat_abbr",
    "n_emoji",
    "n_elongation",
]

SOURCE_PATHS = {
    "fineweb2": lambda shard: DATA_DIR / "fineweb-2/data/spa_Latn/train" / f"{shard}.parquet",
    "hq": lambda shard: DATA_DIR / "fineweb2-hq/spa_Latn" / f"{shard}.parquet",
    "latamgpt": lambda shard: DATA_DIR / "latamgpt" / f"{shard}.parquet",
}
ENGLISH_PATH = DATA_DIR / "fineweb/sample/10BT/000_00000.parquet"

# ---- text helpers (same logic as src/data/compute_features.py) ----
ESCAPE = re.compile(r"\\u[0-9a-fA-F]{4}")
ANY_ENCODING = re.compile(r"\\u[0-9a-fA-F]{4}|Ã|Â[¿¡«»]|â€|√|¬[ø°]")


def fix_escapes(t):
    t = ESCAPE.sub(lambda m: chr(int(m.group(0)[2:], 16)), t)  # noqa: FURB166 (strips a backslash-u prefix, not 0x)
    return t.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def fix_mojibake_runs(t):
    def repl(m):
        s = m.group(0)
        for codec in ("cp1252", "mac_roman", "mac_latin2"):
            try:
                return s.encode(codec).decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
        return s

    return re.sub(r"[^\x00-\x7f]+", repl, t)


def clean_text(text):
    t = unicodedata.normalize("NFC", text)
    if ANY_ENCODING.search(t):
        t = unicodedata.normalize("NFC", fix_mojibake_runs(fix_escapes(t)))
    return t


def cap_text(t, cap=CAP_BYTES):
    b = t.encode("utf-8")
    if len(b) <= cap:
        return t
    cut = b[:cap].decode("utf-8", "ignore")
    i = cut.rfind(" ")
    return cut[:i] if i > len(cut) - 500 else cut


def doc_hash(text):
    return xxhash.xxh64_intdigest(
        " ".join(unicodedata.normalize("NFC", text).lower().split()).encode("utf-8", "replace")
    )


# ---- language windows (same lists as notebooks/corpus_language.ipynb) ----
LISTS = {
    "es": "el la los las un una unos unas del al lo que y o pero porque como cuando donde muy más menos sin sobre entre desde hasta también ya hay es son está están fue ser su sus mi tu nuestro esta este esto esos esas con para por se me te le les nos ha han he has va van vas ver hacer hace tiene tienen puede pueden si sí así aquí allí todo todos toda todas cada otro otra otros otras mismo misma mucho mucha muchos muchas poco poca años año día días vez veces parte partes tiempo gran después antes ahora siempre nunca solo sólo además aunque mientras durante según través hacia contra bajo tras sino pues entonces donde quien quienes cual cuales qué quién cómo cuándo dónde estoy estamos estaba estaban será serán sido siendo había habían tengo tenemos",
    "pt": "o a os as um uma uns umas do da dos das no na nos nas ao aos que e ou mas porque como quando onde muito mais menos sem sobre entre desde até também já há é são está estão foi ser seu sua seus suas meu minha teu nosso esta este isto com para por se me te lhe lhes não você vocês pelo pela pelos pelas",
    "ca": "el la els les un una uns unes del al dels amb per que i o però perquè com quan on molt més menys sense sobre entre des de fins també ja hi ha és són està estan va ser seu seva meu aquest aquesta això aquell no",
    "gl": "o a os as un unha uns unhas do da dos das no na nos nas ao aos que e ou pero porque como cando onde moi máis menos sen sobre entre desde ata tamén xa hai é son está están foi ser seu súa meu esta este isto con para por se me te lle lles non vostede",
    "en": "the a an and or but because as when where very more less without about between from until also already there is are was were be his her its my your our this that these those with for by of in on at to it you he she they we not",
    "fr": "le la les un une des du de et ou mais parce comme quand où très plus moins sans sur entre depuis jusqu aussi déjà il y a est sont était être son sa ses mon ma ce cette ces avec pour par se me te lui nous vous ne pas",
    "it": "il lo la i gli le un uno una del della dei delle e o ma perché come quando dove molto più meno senza su tra fra da fino anche già è sono era essere suo sua mio questo questa con per non",
}
_sets = {k: set(v.split()) for k, v in LISTS.items()}
_count = Counter(w for s in _sets.values() for w in s)
WORD_TO_LANG = {w: k for k, s in _sets.items() for w in s if _count[w] == 1}
WORDS = re.compile(r"[^\W\d_]+")
WINDOW = 40


def share_non_spanish(text):
    words = WORDS.findall(text.lower())
    non_es = determined = 0
    for i in range(0, len(words) - WINDOW + 1, WINDOW):
        hits = Counter(WORD_TO_LANG[w] for w in words[i : i + WINDOW] if w in WORD_TO_LANG)
        if not hits:
            continue
        best = hits.most_common(2)
        lang, n = best[0]
        second = best[1][1] if len(best) > 1 else 0
        if n >= 3 and n > second:
            determined += 1
            non_es += lang != "es"
    return non_es / determined if determined else 0.0


# ---- strict informal score (computed on the text of informal candidates only) ----
STRICT_SLANG = re.compile(
    r"\b(?:wey(?:es)?|g[uü]ey(?:es)?|órale|orale|chid[oa]s?|no manches|no mames|qué onda|que onda|chale|chingón|chingona|chingada"
    r"|chingar|cuates?|platicar|desmadre|chelas?|chambear|chamba|pendej[oa]s?|cabrón|cabron|la neta|neta que|ahorita)\b",
    re.IGNORECASE,
)
STRICT_LAUGH = re.compile(r"\b(?:ja){2,}\b|\b(?:je){2,}\b|\bx+d+\b|\blol\b", re.IGNORECASE)
STRICT_CHAT = re.compile(r"\b(?:xq|pq|tmb|porfa|porfavor|ke)\b", re.IGNORECASE)
EMOJI = re.compile("[\U0001f300-\U0001faff\u2600-\u27bf]")
ELONGATION = re.compile(r"([a-záéíóúñ])\1{3,}", re.IGNORECASE)


def informal_score(text):
    return (
        len(STRICT_SLANG.findall(text))
        + len(STRICT_LAUGH.findall(text))
        + len(STRICT_CHAT.findall(text))
        + len(EMOJI.findall(text))
        + len(ELONGATION.findall(text))
    )


# ---- step 1: selection ----
FEATURE_COLUMNS = [
    "corpus", "shard", "id", "hash", "nchars", "nbytes", "prop_tildes", "n_residual", "n_voseo", "n_spain",
    "n_mexico", "language", "group", "country", "n_countries", "language_score",
]  # fmt: skip


def load_features(feature_dir):
    parts = []
    for f in sorted(feature_dir.glob("*.parquet")):
        corpus, shard = f.stem.split("__", 1)
        if (corpus, shard) in EVAL_SHARDS:
            continue
        parts.append(pq.read_table(f, columns=FEATURE_COLUMNS).to_pandas())
    return pd.concat(parts, ignore_index=True)


def assign_buckets(df):
    web = df["corpus"] != "latamgpt"
    country = df["country"].fillna("")
    mx_label = (~web) & country.str.contains("Mexico") & (df["n_countries"] <= 2)
    return np.select(
        [
            df["n_voseo"] >= 3,
            (df["n_spain"] >= 3) | (web & (df["group"] == "es")),
            (df["n_mexico"] >= 3) | (web & (df["group"] == "mx")) | mx_label,
        ],
        ["voseo", "spain", "mexico"],
        "general",
    )


def parse_mix(text):
    """`mexico=0.2,general=0.64,...` -> dict. The shares of the buckets must add up to 1."""
    mix = {}
    for part in text.split(","):
        name, value = part.split("=")
        mix[name.strip()] = float(value)
    assert set(mix) == set(BASE_MIX), f"the buckets must be exactly {sorted(BASE_MIX)}"
    assert abs(sum(mix.values()) - 1) < 1e-6, f"the shares add up to {sum(mix.values())}, not 1"
    return mix


def select(args, report):
    df = load_features(DATA_DIR / args.features)
    report["candidates_before_filters"] = len(df)
    web = df["corpus"] != "latamgpt"
    keep = df["nchars"] >= MIN_CHARS
    keep &= ~((df["nchars"] >= TILDES_MIN_CHARS) & (df["prop_tildes"] < MIN_TILDES))
    keep &= df["n_residual"] < MAX_RESIDUAL
    keep &= (web & (df["language_score"] >= MIN_LANGUAGE_SCORE)) | (
        ~web & (df["language"] == "spanish")
    )
    df = df[keep].copy()
    report["after_quality_filters"] = len(df)

    eval_texts = (
        pq.read_table(DATA_DIR / "eval" / "eval.parquet", columns=["text"])
        .column("text")
        .to_pylist()
    )
    eval_hashes = np.array([doc_hash(t) for t in eval_texts], dtype=np.uint64)
    df = df[~df["hash"].isin(eval_hashes)]
    report["after_eval_removal"] = len(df)

    df = df.sample(frac=1, random_state=args.seed).drop_duplicates("hash", keep="first")
    report["after_dedup"] = len(df)

    df["bucket"] = assign_buckets(df)
    mix = dict(args.mix or BASE_MIX)
    if args.informal_share > 0:
        inf = pd.concat(
            [
                pq.read_table(f, columns=INFORMAL_COLUMNS).to_pandas()
                for f in sorted((DATA_DIR / "features_informal").glob("*.parquet"))
            ],
            ignore_index=True,
        )
        df = df.merge(inf, on=["corpus", "shard", "id"], how="left")
        signals = df[["n_slang", "n_laugh", "n_chat_abbr", "n_emoji", "n_elongation"]].sum(axis=1)
        density = signals / df["n_words"].clip(lower=1) * 1000
        candidate = (
            (df["n_laugh"] >= 2)
            | (df["n_slang"] >= 3)
            | ((density >= 8) & (df["n_words"] >= INFORMAL_MIN_WORDS * 2))
        )
        web = df["corpus"] != "latamgpt"
        country = df["country"].fillna("")
        mexican = (
            (web & (df["group"] == "mx"))
            | (~web & country.str.contains("Mexico") & (df["n_countries"] <= 2))
            | (df["n_mexico"] >= 3)
        )
        df.loc[candidate & mexican & df["bucket"].isin(["mexico", "general"]), "bucket"] = (
            "informal"
        )
        mix["informal"] = args.informal_share
        mix["general"] = round(mix["general"] - args.informal_share, 4)
    report["mix"] = mix
    df["usable"] = df["nbytes"].clip(upper=CAP_BYTES)
    total = args.total_gb * 1e9
    picked = []
    report["buckets"] = {}
    for bucket, share in mix.items():
        if bucket == "english":
            continue
        quota = total * share * (INFORMAL_MARGIN if bucket == "informal" else MARGIN)
        sub = df[df["bucket"] == bucket]
        cum = sub["usable"].cumsum()
        chosen = sub[(cum - sub["usable"]) < quota]
        picked.append(chosen[["corpus", "shard", "id", "bucket", "usable"]])
        if bucket == "informal":
            report["informal_candidates_available_gb"] = round(sub["usable"].sum() / 1e9, 3)
        report["buckets"][bucket] = {
            "quota_gb": round(total * share / 1e9, 3),
            "available_gb": round(sub["usable"].sum() / 1e9, 2),
            "selected_docs": len(chosen),
            "selected_gb": round(chosen["usable"].sum() / 1e9, 3),
        }
    selected = pd.concat(picked, ignore_index=True)
    return selected


# ---- step 2: extraction ----
def extract_file(task):
    (corpus, shard), ids_by_bucket, out_dir = task
    path = SOURCE_PATHS[corpus](shard)
    id_to_bucket = {i: b for b, ids in ids_by_bucket.items() for i in ids}
    id_array = pa.array(list(id_to_bucket))
    writers, stats = {}, Counter()
    try:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=5_000, columns=["id", "text"]):
            mask = pc.is_in(batch.column("id"), value_set=id_array)
            if not pc.any(mask).as_py():
                continue
            sub = batch.filter(mask).to_pydict()
            rows = {b: [] for b in ids_by_bucket}
            for doc_id, text in zip(sub["id"], sub["text"]):
                bucket = id_to_bucket[doc_id]
                text = clean_text(text)
                if share_non_spanish(text) >= MAX_NON_ES_WINDOWS:
                    stats[f"dropped_language_{bucket}"] += 1
                    continue
                if bucket == "informal" and (
                    informal_score(text) < INFORMAL_MIN_SCORE
                    or len(text.split()) < INFORMAL_MIN_WORDS
                ):
                    stats["dropped_informal_score"] += 1
                    continue
                text = cap_text(text)
                rows[bucket].append(
                    {"id": doc_id, "corpus": corpus, "shard": shard, "bucket": bucket, "text": text}
                )
                stats[f"docs_{bucket}"] += 1
                stats[f"bytes_{bucket}"] += len(text.encode("utf-8"))
            for bucket, r in rows.items():
                if not r:
                    continue
                if bucket not in writers:
                    d = out_dir / bucket
                    d.mkdir(parents=True, exist_ok=True)
                    writers[bucket] = pq.ParquetWriter(
                        d / f"{corpus}__{shard}.parquet", pa.Table.from_pylist(r).schema
                    )
                writers[bucket].write_table(pa.Table.from_pylist(r))
    finally:
        for w in writers.values():
            w.close()
    return f"{corpus}/{shard}", dict(stats)


def extract_english(args, out_dir):
    total = args.total_gb * 1e9 * (args.mix or BASE_MIX)["english"]
    table = pq.read_table(ENGLISH_PATH, columns=["id", "text", "language_score"]).to_pandas()
    table = table[
        (table["language_score"] >= EN_MIN_SCORE) & (table["text"].str.len() >= MIN_CHARS)
    ]
    table = table.sample(frac=1, random_state=args.seed)
    rows, size = [], 0
    for doc_id, text in zip(table["id"], table["text"]):
        text = cap_text(unicodedata.normalize("NFC", text))
        rows.append(
            {
                "id": doc_id,
                "corpus": "fineweb_en",
                "shard": "000_00000",
                "bucket": "english",
                "text": text,
            }
        )
        size += len(text.encode("utf-8"))
        if size >= total * MARGIN:
            break
    d = out_dir / "english"
    d.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), d / "fineweb_en__000_00000.parquet")
    return {"docs_english": len(rows), "bytes_english": size}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="features")
    parser.add_argument("--out", default="tokenizer_corpus")
    parser.add_argument("--total-gb", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--procs", type=int, default=5)
    parser.add_argument(
        "--informal-share",
        type=float,
        default=0.0,
        help="share of bytes for the informal Mexican bucket (taken from general)",
    )
    parser.add_argument(
        "--mix",
        type=parse_mix,
        default=None,
        help="byte shares per bucket, e.g. mexico=0.2,general=0.64,spain=0.05,voseo=0.03,english=0.08",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    random.seed(args.seed)
    out_dir = DATA_DIR / args.out
    report = {
        "seed": args.seed,
        "total_gb": args.total_gb,
        "informal_share": args.informal_share,
        "cap_bytes": CAP_BYTES,
    }
    start = time.time()

    selected = select(args, report)
    print(json.dumps(report, indent=2), flush=True)
    if args.dry_run:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    selected.to_parquet(out_dir / "selected.parquet", index=False)

    tasks = []
    for (corpus, shard), g in selected.groupby(["corpus", "shard"]):
        ids_by_bucket = {b: sub["id"].tolist() for b, sub in g.groupby("bucket")}
        tasks.append(((corpus, shard), ids_by_bucket, out_dir))
    totals = Counter()
    with Pool(args.procs) as pool:
        for name, stats in pool.imap_unordered(extract_file, tasks):
            totals.update(stats)
            print(f"{name}: {stats}", flush=True)
    totals.update(extract_english(args, out_dir))
    report["written"] = dict(totals)
    report["seconds"] = round(time.time() - start)
    (out_dir / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["written"], indent=2))


if __name__ == "__main__":
    main()
