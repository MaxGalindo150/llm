# Tokenizer v1

Byte-level BPE tokenizer for Spanish (Mexican Spanish first), with some English. Vocabulary: 49,152 tokens. Format: Hugging Face `tokenizers` JSON (`artifacts/tokenizer/v1/tokenizer.json`, trained with `tokenizers` 0.23.3).

Status: prototype. Built and measured on a 4.94 GB corpus; see `docs/tokenizer_experiments.md` for every experiment and `docs/corpus_design.md` for how the corpus was made.

## Layout of the vocabulary

| ids | content |
|---|---|
| 0-5 | `<|endoftext|>`, `<|pad|>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end_turn|>` |
| 6-31 | `<|reserved_0|>` to `<|reserved_25|>` |
| 32-287 | the 256 bytes |
| then | BPE merges learned from the corpus |
| end | 1,319 forced tokens (every 1-3 digit group, 1,605 digit and emoji strings in total) and 8 padding tokens |

## Design

- NFC normalization.
- Pre-tokenization: letters with one optional leading space, digits in groups of up to 3 (left to right), every symbol or emoji as its own piece, punctuation runs, newlines and whitespace. No English contractions, and `¿` and `¡` never stick to the next word.
- Every digit group from `0` to `999` is a single token, so a given group always tokenizes the same way. A number is split from the left (`1234567` is `123 456 7`).
- 200 chat-oriented emojis (`src/tokenizer/emojis_chat_es.txt`) are single tokens, with and without a leading space.
- The informal Mexican bucket of the corpus was counted 4 times when training (`--repeat informal:4`).

## Measured results (5,000-document evaluation set and a private chat)

| | v1 | `o200k_base` |
|---|---|---|
| Web and news Spanish, tokens per word | 1.280 | 1.399 |
| Informal chat, tokens per word | 1.417 | 1.394 |
| Tokens per number | 2.46 | 2.46 |
| Emoji (16 common), tokens each | 1.00 | 1.81 |

The evaluation set comes from the same sources as the training corpus, so the web figure is in-distribution. The private chat was used only to measure and to pick the up-weighting factor; its text was never used for training and is not in this repository.

## Reproduce

```
python src/data/build_tokenizer_corpus.py --total-gb 5 --informal-share 0.05 --out tokenizer_corpus
TRAIN_EXTRA="--repeat informal:4" EMOJI_FILE=src/tokenizer/emojis_chat_es.txt \
  src/tokenizer/train_forced_tokenizer.sh 49152 v1_48k d3l tokenizer_corpus
python src/tokenizer/check_tokenizer.py artifacts/tokenizer/v1/tokenizer.json
```

## Things to know

- A special-token string written in the input text (for example `<|endoftext|>`) is encoded as the special token. Sanitize user input before encoding, for example by inserting a zero-width character after `<`.
- Left-aligned digit groups are a first choice. Right-aligned groups cost the same in tokens and may be better for arithmetic; that needs a trained model to decide.
- `tokenizers` 1.0 cannot train yet. This file loads in both 0.23 and 1.0.

## Data attribution

The vocabulary was learned from FineWeb-2 (`spa_Latn`, ODC-By 1.0), FineWeb2-HQ (ODC-By 1.0), LatamGPT-Corpus-1.0 (per-document licenses, see its dataset card) and FineWeb (English, ODC-By 1.0). See `DATA.md` for revisions and files.
