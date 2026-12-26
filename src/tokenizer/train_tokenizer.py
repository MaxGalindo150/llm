"""Train a byte-level BPE tokenizer on the tokenizer corpus.

Usage:
    python src/tokenizer/train_tokenizer.py --digits d3l --vocab-size 32768 --name d3l_32k
Digit policies (the only difference between experiments):
    d1   one digit per pre-token
    d3l  groups of up to 3 digits, split left to right (GPT-4 style)
    d3r  groups of up to 3 digits, aligned from the right (1234567 -> 1 234 567)
"""

import argparse
import json
import os
import time
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

DATA_DIR = Path(os.environ.get("DATA_DIR", "~/data")).expanduser()

SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end_turn|>",
] + [f"<|reserved_{i}|>" for i in range(26)]

WORD = r" ?\p{L}+"
PUNCTUATION = r" ?[^\s\p{L}\p{N}]+[\r\n]*"
# With --emoji-isolated every symbol (including emojis) is its own pre-token, with an optional leading space,
# so BPE merges can never cross emoji boundaries and each emoji can be forced into the vocabulary reliably.
EMOJI = " ?\\p{So}\ufe0f?"
PUNCTUATION_NO_SYMBOLS = r" ?[^\s\p{L}\p{N}\p{So}]+[\r\n]*"
WHITESPACE = r"\s*[\r\n]+|\s+(?!\S)|\s+"
DIGITS = {
    "d1": r"\p{N}",
    "d3l": r"\p{N}{1,3}",
    "d3r": r"\p{N}{1,3}(?=(?:\p{N}{3})+(?!\p{N}))|\p{N}{1,3}",
}


def split_pattern(digits, emoji_isolated=False):
    if emoji_isolated:
        return "|".join([WORD, DIGITS[digits], EMOJI, PUNCTUATION_NO_SYMBOLS, WHITESPACE])
    return "|".join([WORD, DIGITS[digits], PUNCTUATION, WHITESPACE])


def build_tokenizer(digits, emoji_isolated=False):
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                Regex(split_pattern(digits, emoji_isolated)), behavior="isolated", invert=False
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    return tok


def corpus_files(corpus_dir):
    return sorted(Path(corpus_dir).glob("*/*.parquet"))


def texts(files, repeats):
    for f in files:
        times = repeats.get(f.parent.name, 1)
        for batch in pq.ParquetFile(f).iter_batches(batch_size=2_000, columns=["text"]):
            docs = batch.column("text").to_pylist()
            for _ in range(times):
                yield from docs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--digits", choices=sorted(DIGITS), required=True)
    parser.add_argument("--vocab-size", type=int, default=32_768)
    parser.add_argument("--corpus", default="tokenizer_corpus_proto")
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--emoji-isolated",
        action="store_true",
        help="isolate every symbol/emoji as its own pre-token",
    )
    parser.add_argument(
        "--repeat",
        action="append",
        default=[],
        metavar="BUCKET:N",
        help="count the documents of a bucket N times (up-weighting)",
    )
    args = parser.parse_args()

    files = corpus_files(DATA_DIR / args.corpus)
    repeats = {b: int(n) for b, n in (r.split(":") for r in args.repeat)}
    n_docs = sum(pq.ParquetFile(f).metadata.num_rows * repeats.get(f.parent.name, 1) for f in files)
    tok = build_tokenizer(args.digits, args.emoji_isolated)
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    start = time.time()
    tok.train_from_iterator(texts(files, repeats), trainer, length=n_docs)
    seconds = round(time.time() - start)

    out = DATA_DIR / "tokenizers" / args.name
    out.mkdir(parents=True, exist_ok=True)
    tok.save(str(out / "tokenizer.json"))
    meta = {
        "digits": args.digits,
        "pattern": split_pattern(args.digits, args.emoji_isolated),
        "emoji_isolated": args.emoji_isolated,
        "requested_vocab_size": args.vocab_size,
        "vocab_size": tok.get_vocab_size(),
        "corpus": args.corpus,
        "documents": n_docs,
        "repeats": repeats,
        "special_tokens": SPECIAL_TOKENS,
        "train_seconds": seconds,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {k: v for k, v in meta.items() if k not in ("pattern", "special_tokens")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
