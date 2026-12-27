"""Measure tokenizers on a private WhatsApp chat export. Prints aggregates only, never text.

Usage:
    python src/tokenizer/eval_private_chat.py d3l_32k d3l_48k --baselines
    python src/tokenizer/eval_private_chat.py d3l_32k --chat ~/data/private_eval/chat.txt

The chat file must stay outside the repository (default: $DATA_DIR/private_eval/chat.txt).
Supported formats: iOS `[12/03/21, 10:15:23] Name: text` and Android `12/03/21, 10:15 - Name: text`.
"""

import argparse
import os
import random
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_tokenizer import HFTokenizer, TiktokenBaseline

DATA_DIR = Path(os.environ.get("DATA_DIR", "~/data")).expanduser()
LINE = re.compile(
    r"^\u200e?\[?(\d{1,2}[/.]\d{1,2}[/.]\d{2,4}),?\s+\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AaPp]\.?\s?[Mm]\.?)?\]?\s*(?:-\s*)?([^:]{1,80}):\s(.*)$"
)
URL = re.compile(r"https?://\S+")
SKIP = re.compile(
    r"omitid[oa]|<multimedia|se elimin[oó] este mensaje|mensaje eliminado|cifrad|<adjunto",
    re.IGNORECASE,
)
WORD = re.compile(r"[^\W\d_]+")


def load_messages(path):
    messages, current = [], None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = LINE.match(raw)
        if m:
            if current is not None:
                messages.append(current)
            current = m.group(3)
        elif current is not None:
            current += "\n" + raw
    if current is not None:
        messages.append(current)
    cleaned = []
    for text in messages:
        if SKIP.search(text):
            continue
        text = URL.sub("", unicodedata.normalize("NFC", text)).strip()
        if text:
            cleaned.append(text)
    return cleaned


def per_message_counts(tk, messages):
    ids = tk.encode_many(messages)
    return [(len(i), len(m.split()), len(m.encode("utf-8"))) for i, m in zip(ids, messages)]


def ratio(rows, a, b):
    return sum(r[a] for r in rows) / max(sum(r[b] for r in rows), 1)


def bootstrap_ci(rows, a, b, n=300, seed=0):
    rng = random.Random(seed)
    values = sorted(ratio([rows[rng.randrange(len(rows))] for _ in rows], a, b) for _ in range(n))
    return values[int(n * 0.025)], values[int(n * 0.975)]


def word_cost_distribution(tk, words):
    ids = tk.encode_many([" " + w for w in words])
    lengths = [len(i) for i in ids]
    n = len(lengths)
    return {
        k: sum(1 for x in lengths if (x == k if k < 4 else x >= 4)) / n * 100 for k in (1, 2, 3, 4)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*")
    parser.add_argument("--baselines", action="store_true")
    parser.add_argument("--chat", default=str(DATA_DIR / "private_eval" / "chat.txt"))
    args = parser.parse_args()

    path = Path(args.chat).expanduser()
    messages = load_messages(path)
    words = [w for m in messages for w in WORD.findall(m)]
    distinct = sorted({w.lower() for w in words})
    print(
        f"mensajes: {len(messages):,} | palabras: {sum(len(m.split()) for m in messages):,} | palabras distintas: {len(distinct):,}"
    )
    print(
        f"caracteres por mensaje (mediana): {sorted(len(m) for m in messages)[len(messages) // 2]}"
    )
    if len(messages) < 200:
        print("AVISO: menos de 200 mensajes; los intervalos seran muy anchos.")

    tokenizers = [HFTokenizer(n) for n in args.names]
    if args.baselines:
        tokenizers += [TiktokenBaseline("o200k_base"), TiktokenBaseline("cl100k_base")]

    print(
        f"\n{'tokenizador':14s} {'tok/palabra':>12s} {'IC 95%':>16s} {'bytes/token':>12s} | % de palabras distintas por costo en tokens: 1 / 2 / 3 / 4+"
    )
    for tk in tokenizers:
        rows = per_message_counts(tk, messages)
        lo, hi = bootstrap_ci(rows, 0, 1)
        cost = word_cost_distribution(tk, distinct)
        print(
            f"{tk.name:14s} {ratio(rows, 0, 1):12.3f} {f'[{lo:.3f}, {hi:.3f}]':>16s} {ratio(rows, 2, 0):12.2f} | "
            f"{cost[1]:5.1f} / {cost[2]:5.1f} / {cost[3]:5.1f} / {cost[4]:5.1f}"
        )


if __name__ == "__main__":
    main()
