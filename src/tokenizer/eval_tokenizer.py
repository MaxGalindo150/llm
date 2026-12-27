"""Evaluate trained tokenizers (and tiktoken baselines) on the evaluation set.

Usage:
    python src/tokenizer/eval_tokenizer.py d1_32k d3l_32k d3r_32k --baselines
"""

import argparse
import json
import os
import random
import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import tiktoken
from tokenizers import Tokenizer

DATA_DIR = Path(os.environ.get("DATA_DIR", "~/data")).expanduser()
NUMBER = re.compile(r"\d[\d.,]*\d|\d")
EXAMPLES = [
    "$1,250.00",
    "55 1234 5678",
    "12/03/2021",
    "1234567",
    "¿Cómo estás?",
    "canción",
    "Ciudad de México",
    "no manches, güey",
]


class HFTokenizer:
    def __init__(self, name):
        self.name = name
        self.tok = Tokenizer.from_file(str(DATA_DIR / "tokenizers" / name / "tokenizer.json"))

    def encode_many(self, texts):
        return [e.ids for e in self.tok.encode_batch(texts, add_special_tokens=False)]

    def pieces(self, text):
        return [self.tok.decode([i]) for i in self.tok.encode(text, add_special_tokens=False).ids]

    def vocab_texts(self):
        return [self.tok.decode([i]) for i in range(self.tok.get_vocab_size())]

    def round_trip_failures(self, texts):
        bad = 0
        for t in texts:
            n = unicodedata.normalize("NFC", t)
            if self.tok.decode(self.tok.encode(n, add_special_tokens=False).ids) != n:
                bad += 1
        return bad


class TiktokenBaseline:
    def __init__(self, name):
        self.name = name
        self.enc = tiktoken.get_encoding(name)

    def encode_many(self, texts):
        return [self.enc.encode(t, disallowed_special=()) for t in texts]

    def pieces(self, text):
        return [self.enc.decode([i]) for i in self.enc.encode(text, disallowed_special=())]

    def vocab_texts(self):
        return []

    def round_trip_failures(self, texts):
        return None


def evaluate(tk, df, numbers):
    result: dict[str, Any] = {"vocab_size": None}
    all_ids = tk.encode_many(df["text"].tolist())
    df = df.assign(n_tokens=[len(i) for i in all_ids])
    df["n_words"] = df["text"].str.split().str.len()
    df["n_bytes"] = df["text"].map(lambda t: len(t.encode("utf-8")))
    for source, g in list(df.groupby("source")) + [("all", df)]:
        result[source] = {
            "tokens_per_word": round(g["n_tokens"].sum() / g["n_words"].sum(), 4),
            "bytes_per_token": round(g["n_bytes"].sum() / g["n_tokens"].sum(), 4),
        }
    num_ids = tk.encode_many(numbers)
    result["numbers"] = {
        "avg_tokens_per_number": round(sum(len(i) for i in num_ids) / len(numbers), 4),
        "avg_tokens_per_digit": round(
            sum(len(i) for i in num_ids) / sum(sum(c.isdigit() for c in n) for n in numbers), 4
        ),
    }
    result["examples"] = {e: tk.pieces(e) for e in EXAMPLES}
    vocab = tk.vocab_texts()
    if vocab:
        result["vocab_size"] = len(vocab)
        result["pct_vocab_digit_only"] = round(
            sum(bool(v) and v.strip().isdigit() for v in vocab) / len(vocab) * 100, 2
        )
    result["round_trip_failures"] = tk.round_trip_failures(df["text"].tolist())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*")
    parser.add_argument("--baselines", action="store_true")
    args = parser.parse_args()

    df = pq.read_table(DATA_DIR / "eval" / "eval.parquet", columns=["source", "text"]).to_pandas()
    rng = random.Random(0)
    numbers = sorted({m for t in df["text"] for m in NUMBER.findall(t)})
    numbers = rng.sample(numbers, min(20_000, len(numbers)))
    print(
        f"documentos de evaluacion: {len(df):,} | numeros distintos muestreados: {len(numbers):,}"
    )

    tokenizers = [HFTokenizer(n) for n in args.names]
    if args.baselines:
        tokenizers += [TiktokenBaseline("o200k_base"), TiktokenBaseline("cl100k_base")]

    results = {}
    for tk in tokenizers:
        results[tk.name] = evaluate(tk, df, numbers)
        if isinstance(tk, HFTokenizer):
            (DATA_DIR / "tokenizers" / tk.name / "eval.json").write_text(
                json.dumps(results[tk.name], indent=2, ensure_ascii=False) + "\n"
            )

    rows = {}
    for name, r in results.items():
        rows[name] = {
            "vocab": r["vocab_size"],
            "tok/palabra (todo)": r["all"]["tokens_per_word"],
            "tok/palabra latam_mx": r["latam_mx"]["tokens_per_word"],
            "tok/palabra fineweb_mx": r["fineweb_mx"]["tokens_per_word"],
            "tok/palabra otros": r["fineweb_other"]["tokens_per_word"],
            "bytes/token": r["all"]["bytes_per_token"],
            "tok/numero": r["numbers"]["avg_tokens_per_number"],
            "tok/digito": r["numbers"]["avg_tokens_per_digit"],
            "% vocab solo digitos": r.get("pct_vocab_digit_only"),
            "fallos ida y vuelta": r["round_trip_failures"],
        }
    print(pd.DataFrame(rows).T.to_string())
    print()
    for name, r in results.items():
        print("##", name)
        for e, pieces in r["examples"].items():
            print(f"   {e!r:24} -> {pieces}")


if __name__ == "__main__":
    main()
