"""Force digit groups and frequent emojis into a trained byte-level BPE tokenizer as single tokens.

The tokenizer must have been trained with `--emoji-isolated`, so emojis are separate pre-tokens and merges
cannot cross their boundaries. For every target string the script follows the current BPE decomposition and
appends the missing merges at the lowest priority, so existing encodings are unchanged. Finally it pads the
vocabulary with reserved special tokens up to the target size.

Usage:
    python src/tokenizer/force_tokens.py --src d3l_31k --out d3l_32k_forced --digits d3l --emojis 200 --target-vocab 32768
    python src/tokenizer/force_tokens.py ... --dry-run     # only report how many tokens would be added
"""

import argparse
import json
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

DATA_DIR = Path(os.environ.get("DATA_DIR", "~/data")).expanduser()
EMOJI_RE = re.compile(
    "[\u2600-\u27bf\U0001f300-\U0001faff]\ufe0f?"
)  # symbols, dingbats and pictographs; no arrows, boxes or shapes
CURATED = list(
    "😂❤😍🤣😊🙏💕😭😘👍😅👏😁🔥😉🥰💔💯🤔🙄😎💪😢👀🎉✨😔🤗😋💙💜💚😡😴🤩😜😱🙌😏😬😒😞🤷🤦💀🤝👌🤞😆😃😄😀😇😈🥳🥲😪😤😩😫🤤😳😐😑🙃😝😛🤪😌😓😥😰😨😮🤭🤫🤐🤡👋🙈🙉🙊💋💖💗💓💞💝💘💩⭐🌟💥🎂🎁🍻🍺🍕🌮⚽🏆"
)


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


BYTE_MAP = bytes_to_unicode()


def emojis_from_file(path):
    """Parse an emoji list. Returns (with_space_variants, without_space_variants)."""
    with_space, no_space, target = [], [], None
    target = with_space
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("# nospace"):
            target = no_space
            continue
        if line.startswith("#") or not line.strip():
            continue
        for e in line.split():
            variants = {e}
            if e.endswith("\ufe0f"):
                variants.add(e[:-1])
            elif len(e) == 1 and ord(e) < 0x1F000:
                variants.add(e + "\ufe0f")
            for v in sorted(variants):
                if v not in target:
                    target.append(v)
    return with_space, no_space


def digit_strings(policy):
    if policy == "d1":
        return [str(i) for i in range(10)]
    return [f"{i:0{n}d}" for n in (1, 2, 3) for i in range(10**n)]


def top_emojis(corpus_dir, n, max_docs=300_000):
    counts = Counter()
    seen = 0
    for f in sorted(Path(corpus_dir).glob("*/*.parquet")):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=2_000, columns=["text"]):
            for t in batch.column("text").to_pylist():
                for m in EMOJI_RE.findall(t):
                    if unicodedata.category(m[0]) == "So":
                        counts[m] += 1
                seen += 1
            if seen >= max_docs:
                break
        if seen >= max_docs:
            break
    chosen = [e for e, _ in counts.most_common(n)]
    for e in CURATED:
        if len(chosen) >= n:
            break
        if unicodedata.category(e) == "So" and e not in chosen and e + "\ufe0f" not in chosen:
            chosen.append(e)
    return chosen[:n], counts


class BPE:
    def __init__(self, vocab, merges):
        self.vocab = vocab
        self.merges = merges
        self.ranks = {tuple(m): i for i, m in enumerate(merges)}
        self.next_id = max(vocab.values()) + 1
        self.added = 0

    def decompose(self, text):
        symbols = [BYTE_MAP[b] for b in text.encode("utf-8")]
        while len(symbols) > 1:
            best, best_rank = None, None
            for i in range(len(symbols) - 1):
                r = self.ranks.get((symbols[i], symbols[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            symbols[best : best + 2] = [symbols[best] + symbols[best + 1]]
        return symbols

    def force(self, text):
        pieces = self.decompose(text)
        while len(pieces) > 1:
            a, b = pieces[0], pieces[1]
            new = a + b
            if new not in self.vocab:
                self.vocab[new] = self.next_id
                self.next_id += 1
                self.added += 1
            self.merges.append([a, b])
            self.ranks[(a, b)] = len(self.merges) - 1
            pieces = [new] + pieces[2:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--digits", choices=["d1", "d3l", "d3r"], required=True)
    parser.add_argument("--emojis", type=int, default=200)
    parser.add_argument("--target-vocab", type=int, default=32_768)
    parser.add_argument("--corpus", default="tokenizer_corpus_proto_inf10")
    parser.add_argument(
        "--emoji-file", default=None, help="curated emoji list (replaces the corpus frequencies)"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    src = DATA_DIR / "tokenizers" / args.src / "tokenizer.json"
    spec = json.loads(src.read_text())
    bpe = BPE(spec["model"]["vocab"], spec["model"]["merges"])
    start_size = len(bpe.vocab)

    if args.emoji_file:
        emojis, plain = emojis_from_file(args.emoji_file)
    else:
        emojis, _ = top_emojis(DATA_DIR / args.corpus, args.emojis)
        plain = []
    targets = digit_strings(args.digits) + emojis + [" " + e for e in emojis] + plain
    # shorter strings first so longer ones reuse the intermediate tokens
    for t in sorted(targets, key=lambda s: (len(s.encode("utf-8")), s)):
        bpe.force(t)
    needed = len(bpe.vocab) - start_size
    print(
        f"vocabulario base: {start_size} | tokens nuevos: {needed} | total: {len(bpe.vocab)} | objetivo: {args.target_vocab}"
    )
    if len(bpe.vocab) > args.target_vocab:
        raise SystemExit(
            f"se pasa del objetivo por {len(bpe.vocab) - args.target_vocab}; entrena la base con vocab_size={args.target_vocab - needed - 5} o menos"
        )
    if args.dry_run:
        return

    out = DATA_DIR / "tokenizers" / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False))
    tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    pad = args.target_vocab - tok.get_vocab_size()
    if pad:
        tok.add_special_tokens([f"<|reserved_pad_{i}|>" for i in range(pad)])
    tok.save(str(out / "tokenizer.json"))

    tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    bad = [t for t in targets if len(tok.encode(t, add_special_tokens=False).ids) != 1]
    meta = {
        "source": args.src,
        "digits": args.digits,
        "emojis": emojis,
        "forced_new_tokens": needed,
        "padding_tokens": pad,
        "vocab_size": tok.get_vocab_size(),
        "targets": len(targets),
        "targets_not_single_token": bad,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps({k: v for k, v in meta.items() if k != "emojis"}, indent=2, ensure_ascii=False)
    )
    print("primeros emojis:", "".join(emojis[:40]))


if __name__ == "__main__":
    main()
