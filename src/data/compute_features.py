"""Stage 1: write a light per-document feature table for every downloaded shard.

No text is stored. Output: `<out>/<corpus>__<shard>.parquet`. Stage 2 (sampling) is a query over these tables.

Usage:
    python src/data/compute_features.py                 # every row group
    python src/data/compute_features.py --stride 8 --out features_sample   # every 8th row group, for quick estimates
"""

import argparse
import os
import re
import time
import unicodedata
from multiprocessing import Pool
from pathlib import Path
from urllib.parse import urlparse

import pyarrow as pa
import pyarrow.parquet as pq
import xxhash

DATA_DIR = Path(os.environ.get("DATA_DIR", "~/data")).expanduser()
BATCH_SIZE = 10_000

FILES = (
    [
        ("fineweb2", p)
        for p in sorted((DATA_DIR / "fineweb-2/data/spa_Latn/train").glob("*.parquet"))
    ]
    + [("hq", p) for p in sorted((DATA_DIR / "fineweb2-hq/spa_Latn").glob("*.parquet"))]
    + [("latamgpt", p) for p in sorted((DATA_DIR / "latamgpt").glob("train-*.parquet"))]
)

COLUMNS = {
    "fineweb2": ["id", "text", "url", "language_score"],
    "hq": ["id", "text", "url", "language_score", "quality_score"],
    "latamgpt": ["id", "text", "language", "country", "dataset_name"],
}

ESCAPE = re.compile(r"\\u[0-9a-fA-F]{4}")
MOJI_CP1252 = re.compile(r"Ã[\u00a0-\u00bf]|Â[¿¡«»]|â€[™œ”“¦]")
MOJI_MAC = re.compile(r"√[±©°≠≥∫]|¬[ø°]|√[Ī]")
LOST_E_MAC = re.compile(r"(?<=[A-Za-z])√(?=[a-z])")
LOST_E_CP = re.compile(r"(?<=[a-z])Ã(?=[a-z])")
ANY_ENCODING = re.compile(r"\\u[0-9a-fA-F]{4}|Ã|Â[¿¡«»]|â€|√|¬[ø°]")
NON_LETTER = re.compile(r"[\W\d_]+")
ACCENTED = "áéíóúüñÁÉÍÓÚÜÑ"

VOSEO = re.compile(
    r"\b(?:vos|tenés|querés|podés|sabés|decís|hacés|vivís|andás|venís|salís|ponés|mirás|escribís|pedís|(?-i:sos)"
    r"|andá|mirá|vení|salí|poné|hacé|decime|dejá|pensá|esperá|escuchá|fijate|acordate|quedate|sentate|contame)\b",
    re.IGNORECASE,
)
SPAIN = re.compile(
    r"\b(?:vosotros|vosotras|habéis|tenéis|estáis|podéis|queréis|vuestr[oa]s?|ordenador(?:es)?|aparca\w*"
    r"|zumos?|patatas?|guay|mogollón|gilipollas|joder|chavales?|chaval|currar)\b",
    re.IGNORECASE,
)
MEXICO = re.compile(
    r"\b(?:méxico|mexico|mexicanos?|mexicanas?|cdmx|ahorita|chamba|chido|órale|güey|wey|no manches|neta|chavos?|platicar"
    r"|imss|issste|curp|clabe|pemex|jalisco|nuevo león|veracruz|oaxaca|chiapas|sinaloa|tamaulipas|guanajuato|yucatán"
    r"|michoacán|guadalajara|monterrey|tijuana|oxxo|telmex|amlo)\b",
    re.IGNORECASE,
)
MEXICO_ACRONYMS = re.compile(r"\b(?:SAT|RFC|INE|CFE|MXN)\b")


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


def encoding_markers(t):
    return (
        len(ESCAPE.findall(t)),
        len(MOJI_CP1252.findall(t))
        + len(MOJI_MAC.findall(t))
        + len(LOST_E_MAC.findall(t))
        + len(LOST_E_CP.findall(t)),
    )


def url_tld(url):
    try:
        host = urlparse(url).hostname
    except ValueError:
        return None
    return host.rsplit(".", 1)[-1] if host else None


def doc_features(text):
    norm = unicodedata.normalize("NFC", text)
    letters = len(NON_LETTER.sub("", norm))
    accented = sum(norm.count(c) for c in ACCENTED)
    n_esc = n_moji = n_resid = 0
    if ANY_ENCODING.search(norm):
        n_esc, n_moji = encoding_markers(norm)
        if n_esc or n_moji:
            a, b = encoding_markers(fix_mojibake_runs(fix_escapes(norm)))
            n_resid = a + b
    return {
        "hash": xxhash.xxh64_intdigest(" ".join(norm.lower().split()).encode("utf-8", "replace")),
        "nchars": len(text),
        "nbytes": len(text.encode("utf-8", "replace")),
        "prop_tildes": accented / letters if letters else 0.0,
        "n_escapes": n_esc,
        "n_mojibake": n_moji,
        "n_residual": n_resid,
        "n_voseo": len(VOSEO.findall(norm)),
        "n_spain": len(SPAIN.findall(norm)),
        "n_mexico": len(MEXICO.findall(norm)) + len(MEXICO_ACRONYMS.findall(norm)),
    }


SCHEMA = pa.schema(
    [
        ("corpus", pa.string()),
        ("shard", pa.string()),
        ("id", pa.string()),
        ("hash", pa.uint64()),
        ("nchars", pa.int32()),
        ("nbytes", pa.int32()),
        ("prop_tildes", pa.float32()),
        ("n_escapes", pa.int32()),
        ("n_mojibake", pa.int32()),
        ("n_residual", pa.int32()),
        ("n_voseo", pa.int32()),
        ("n_spain", pa.int32()),
        ("n_mexico", pa.int32()),
        ("language", pa.string()),
        ("group", pa.string()),
        ("country", pa.string()),
        ("n_countries", pa.int32()),
        ("language_score", pa.float32()),
        ("quality_score", pa.float32()),
    ]
)


def process(args):
    (corpus, path), stride, out_dir = args
    out = out_dir / f"{corpus}__{path.stem}.parquet"
    if out.exists():
        return f"{corpus}/{path.stem}: already done"
    start = time.time()
    pf = pq.ParquetFile(path)
    groups = list(range(0, pf.metadata.num_row_groups, stride))
    tmp = out.with_suffix(".tmp")
    n = 0
    with pq.ParquetWriter(tmp, SCHEMA) as writer:
        for batch in pf.iter_batches(
            batch_size=BATCH_SIZE, columns=COLUMNS[corpus], row_groups=groups
        ):
            d = batch.to_pydict()
            rows = []
            for i, text in enumerate(d["text"]):
                row = {"corpus": corpus, "shard": path.stem, "id": d["id"][i]}
                row.update(doc_features(text))
                if corpus == "latamgpt":
                    country = d["country"][i]
                    row.update(
                        language=d["language"][i],
                        group=d["dataset_name"][i],
                        country=country,
                        n_countries=0 if not country else country.count(",") + 1,
                        language_score=None,
                        quality_score=None,
                    )
                else:
                    row.update(
                        language=None,
                        group=url_tld(d["url"][i]),
                        country=None,
                        n_countries=0,
                        language_score=d["language_score"][i],
                        quality_score=d["quality_score"][i] if corpus == "hq" else None,
                    )
                rows.append(row)
            writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
            n += len(rows)
    tmp.rename(out)
    return f"{corpus}/{path.stem}: {n:,} docs in {time.time() - start:.0f}s"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stride", type=int, default=1, help="keep every Nth row group")
    parser.add_argument("--out", default="features", help="output directory name under DATA_DIR")
    parser.add_argument("--procs", type=int, default=5)
    args = parser.parse_args()
    out_dir = DATA_DIR / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(FILES)} files, stride {args.stride}", flush=True)
    with Pool(args.procs) as pool:
        for line in pool.imap_unordered(process, [(f, args.stride, out_dir) for f in FILES]):
            print(line, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
