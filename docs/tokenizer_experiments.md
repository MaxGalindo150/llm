# Tokenizer experiments

Status: first round on the 1 GB prototype corpus. All numbers come from `src/tokenizer/eval_tokenizer.py` and `src/tokenizer/eval_private_chat.py`.

## Setup

- Library: Hugging Face `tokenizers` pinned to `>=0.22,<1.0` (resolved to 0.23.3). Version 1.0.0 does not ship a training API yet.
- Model: byte-level BPE, NFC normalizer, special tokens first (6 named plus 26 reserved ids, 32 in total).
- Training corpus: `tokenizer_corpus_proto`, 1.017 GB, 280,751 documents (Mexico 36%, general 46%, Spain 7%, voseo 2%, English 8%). See `docs/corpus_design.md`.
- Pre-tokenization pattern (the part specific to Spanish):

  ```
  ` ?\p{L}+` | <digits> | ` ?[^\s\p{L}\p{N}]+[\r\n]*` | `\s*[\r\n]+` | `\s+(?!\S)` | `\s+`
  ```

  No English contractions, no punctuation glued to the next word (`¿` stays separate), and one optional space attached to words.
- Training takes about 28 seconds per tokenizer.
- Evaluation set: 5,000 documents (`$DATA_DIR/eval/eval.parquet`), disjoint from the training shards but drawn from the same sources, so it is **in-distribution**. Metrics are tokens per whitespace-separated word and bytes per token. Every compared tokenizer sees the same text.

Reproduce:

```
python src/tokenizer/train_tokenizer.py --digits d3l --vocab-size 32768 --name d3l_32k
python src/tokenizer/eval_tokenizer.py d3l_32k --baselines
```

## Experiment 1: how to split digits (vocabulary 32,768)

| Policy | tokens / word | bytes / token | tokens / number | digit-only share of vocab |
|---|---|---|---|---|
| `d1` one digit per token | 1.344 | 4.66 | 4.56 | 0.03% |
| `d3l` groups of 3, left to right | 1.326 | 4.73 | 2.95 | 0.74% |
| `d3r` groups of 3, aligned right | 1.326 | 4.73 | 3.01 | 0.87% |
| `o200k_base` | 1.399 | 4.48 | 2.46 | |
| `cl100k_base` | 1.650 | 3.80 | 2.46 | |

- Round trip (`decode(encode(x)) == x` after NFC) fails on 0 of 5,000 documents.
- `d3l` and `d3r` cost the same. Their difference would be in how a model learns to copy and add numbers, which a tokenizer metric cannot show.
- With 32,768 tokens many 3-digit groups are missing from the vocabulary (only about 240 of the 1,110 possible digit tokens exist), so `5678` becomes `56 7 8` instead of `567 8`. Forcing all 1-3 digit groups into the vocabulary is the next step.

## Experiment 2: vocabulary size (`d3l`)

| Vocabulary | tokens / word | bytes / token | embeddings share of a 125M model (d=768, tied) |
|---|---|---|---|
| 16,384 | 1.436 | 4.36 | ~10% |
| 24,576 | 1.366 | 4.59 | ~15% |
| 32,768 | 1.326 | 4.73 | ~20% |
| 40,960 | 1.299 | 4.82 | ~25% |
| 49,152 | 1.280 | 4.90 | ~30% |
| 65,536 | 1.254 | 5.00 | ~40% |

Returns diminish: each extra 8k tokens saves 3% of tokens at first and about 1.5% around 48k, and costs about 5% of the parameters of a 125M model. These numbers will move with the larger final corpus.

Per source at 32,768 (`d3l`): Mexican LatamGPT 1.321, Mexican FineWeb-2 1.315, other domains 1.356, against `o200k_base` 1.409, 1.381 and 1.395.

## Experiment 3: informal Mexican chat (private)

A private WhatsApp export of two people who agreed to its use for measurement only: 27,837 messages, 129,662 words, median 16 characters per message. The text is never committed, never used for training, and the script prints aggregates only.

| Tokenizer | tokens / word | 95% interval | bytes / token | share of distinct words costing 4+ tokens |
|---|---|---|---|---|
| ours 16k | 1.597 | 1.540 to 1.671 | 3.08 | 8.9% |
| ours 24k | 1.542 | 1.486 to 1.611 | 3.20 | 7.0% |
| ours 32k | 1.501 | 1.447 to 1.568 | 3.28 | 6.1% |
| ours 48k | 1.440 | 1.390 to 1.501 | 3.42 | 4.9% |
| ours 64k | 1.394 | 1.348 to 1.449 | 3.53 | 4.1% |
| `o200k_base` | 1.394 | 1.371 to 1.422 | 3.53 | 3.4% |
| `cl100k_base` | 1.541 | 1.518 to 1.567 | 3.20 | 6.8% |

The advantage over `o200k_base` on web text (about 5% fewer tokens) reverses on informal chat (about 8% more tokens at 32k). The corpus has almost no conversational text, so the gap is a data gap. It is a single chat, so it does not represent all informal Mexican Spanish. Emojis were not measured separately.

Spot check of Mexican slang (cost in tokens of ` word`, ours 32k): `ahorita`, `platicar`, `neta` take 1 token (3, 3 and 2 with `o200k_base`); `wey`, `chido`, `órale`, `chamba`, `cuate` take 2; `no manches` and `chingón` take 3. `wey` appears only 64 times in 914 MB of text.

## Experiment 4: adding informal Mexican text to the corpus

Informal candidates were found with a second pass over the shards (`src/data/compute_informal_features.py`, hostname plus counts of slang, laughter, chat abbreviations, emojis and letter elongation) and then re-scored on the text with a stricter slang list (`src/data/build_tokenizer_corpus.py --informal-share`). A document enters the `informal` bucket if it passes the candidate rule, has Mexican identity (`.mx` domain, country label Mexico, or 3 or more Mexican markers) and is not already voseo or Spain.

Findings about the candidates:

- Only 0.17 GB of usable text qualifies (about 19,000 documents) out of 13.1 M documents. The loose first-pass slang list is noisy (`fresa`, `morro`, `neta` as in "utilidad neta" and similar words match ordinary text), so the bucket is re-scored on text and about 37% of candidates are dropped.
- Without the Mexican-identity requirement, most informal documents come from Spain and Argentina (bandaancha.eu, elkonsultorio.es, taringa.net, forosperu.net), not from Mexico.
- Reading 14 candidates by hand: about 5 were truly informal (personal blogs, gaming comments with laughter, emoji-heavy posts); the rest were columns, news or technical text.

Training on the 1 GB prototype with an informal share (`d3l`, 32,768 tokens):

| Corpus | informal bytes | web evaluation tokens / word | private chat tokens / word |
|---|---|---|---|
| no informal bucket | 0% | 1.3260 | 1.501 |
| informal 05 | 6.6% | 1.3246 | 1.488 |
| informal 10 | 11.5% | 1.3241 | 1.474 |
| `o200k_base` | | 1.3993 | 1.394 |

- The informal bucket does not hurt the web evaluation and lowers the chat cost by about 1.8% at 11.5% informal text. The gain is small and the bootstrap intervals overlap (a paired interval was not computed).
- The remaining gap to `o200k_base` on chat (about 6%) is not closed by this data. At 64,000 tokens the chat cost matches `o200k_base`, so vocabulary size matters more than this amount of informal text.
- The actual share ended above the requested one because informal documents are long.

Emoji cost (tokens for ` <emoji>`, average over 16 common emojis): ours 32k 2.69, ours 32k with informal text 2.50, ours 64k 2.38, `o200k_base` 1.81. Emojis are frequent in chat, so they explain part of the chat gap. As with digits, forcing the most common emojis into the vocabulary is a cheap fix (about 150 to 200 tokens).

## Experiment 5: forcing digit groups and emojis into the vocabulary

`src/tokenizer/force_tokens.py` appends merges at the lowest priority so that every 1-3 digit string (1,110) and the 200 most frequent symbols and emojis of the corpus (each with and without a leading space) become single tokens. Existing encodings are unchanged. The base tokenizer is trained with `--emoji-isolated` (every symbol is its own pre-token, so merges cannot cross emoji boundaries) at 31,400 tokens; 1,344 tokens are added and 24 reserved tokens pad the vocabulary to exactly 32,768. All 1,510 targets encode to a single token.

Corpus: prototype with 11.5% informal text. Vocabulary 32,768, `d3l`.

| | web tokens / word | tokens / number | emoji cost (16 common emojis) | chat tokens / word |
|---|---|---|---|---|
| not forced | 1.3241 | 2.98 | 2.50 | 1.474 |
| forced digits and emojis | 1.3285 | 2.46 | 1.12 | 1.464 |
| `o200k_base` | 1.3993 | 2.46 | 1.81 | 1.394 |

- Numbers now cost exactly what they cost in `o200k_base`, and a given digit group always tokenizes the same way. Emojis cost 1.12 tokens on average, below `o200k_base`.
- The price is 0.3% more tokens on ordinary text, because 1,344 slots no longer go to words.
- The isolation of emojis alone changes nothing: the prototype corpus has too few emojis for BPE to learn any emoji merge, so the vocabularies are identical.
- The private chat barely improves (1.474 to 1.464) because only 0.4% of its messages contain an emoji. Its remaining gap to `o200k_base` is therefore not about emojis or numbers.
- The emoji list is taken from frequencies in web text, so it includes decorative symbols (check marks, bullets, arrows) next to faces and hearts. A curated list closer to chat usage would be better.

## Experiment 6: candidates trained on the 5 GB corpus

Corpus `tokenizer_corpus`: 4.94 GB, 1.29 M documents (Mexico 37.1%, general 42.5%, informal 2.4%, Spain 7.4%, voseo 2.1%, English 8.5%). The informal bucket is limited by availability: only 0.17 GB of candidates exist and 0.119 GB survive the text-level score. Built with `src/data/build_tokenizer_corpus.py --total-gb 5 --informal-share 0.05` in 214 seconds.

Each size was trained twice, unforced (`u_*`) and with forced digit groups and emojis (`f_*`, `src/tokenizer/train_forced_tokenizer.sh`), all with `d3l` and isolated emojis. Training takes about 2 minutes each.

| Vocabulary | forced tokens added | web tokens / word (unforced / forced) | chat tokens / word (unforced / forced) | tokens / number (forced) | embeddings share of 125M (d=768) |
|---|---|---|---|---|---|
| 32,768 | 1,336 | 1.3251 / 1.3293 | 1.494 / 1.496 | 2.46 | ~20% |
| 49,152 | 1,222 | 1.2793 / 1.2810 | 1.441 / 1.440 | 2.46 | ~30% |
| 65,536 | 1,015 | 1.2530 / 1.2538 | 1.392 / 1.391 | 2.46 | ~40% |
| `o200k_base` (reference) | | 1.3993 | 1.394 | 2.46 | |

- Forcing digits and emojis costs 0.3% at 32k, 0.13% at 48k and 0.06% at 65k, because fewer slots are needed as the vocabulary grows (more digit groups already exist). Emojis cost 1.12 tokens on average in all forced variants (2.62 unforced).
- Chat: only the 64k tokenizer matches `o200k_base` (1.391 against 1.394). The 32k and 48k variants use about 7% and 3% more tokens.
- The 5 GB corpus did not improve the chat over the 1 GB prototype with 11.5% informal text (1.474 at 32k, unforced). The chat cost follows the share of informal text, not the corpus size. Up-weighting the informal bucket in the tokenizer corpus is the cheapest next test.
- Round trip: 0 failures in 5,000 documents for every variant.

Pending choices: vocabulary size (32,768 if the tokenizer only serves a ~125M model; 49,152 or 65,536 if it will also serve a ~1B model, where embeddings weigh less), left or right digit alignment, and a curated emoji list.

## Experiment 7: up-weighting the informal bucket (49,152 tokens, forced)

Training with `--repeat informal:N` counts each informal document N times. Only word frequencies change; the corpus stays the same.

| Variant | effective informal weight | web tokens / word | chat tokens / word (95% interval) | distinct chat words costing 4+ tokens |
|---|---|---|---|---|
| `f_48k` (no repeat) | 2.4% | 1.2810 | 1.440 (1.390 to 1.502) | 5.1% |
| `f_48k_inf4` | about 9% | 1.2802 | 1.416 (1.369 to 1.473) | 4.8% |
| `f_48k_inf8` | about 17% | 1.2796 | 1.407 (1.359 to 1.464) | 4.6% |
| `o200k_base` | | 1.3993 | 1.394 (1.371 to 1.422) | 3.4% |

- The chat cost falls monotonically, from 3.3% above `o200k_base` to 0.9% above, and the web evaluation does not get worse (it improves by 0.1%).
- Returns diminish: x4 gives most of the gain.
- Caveats: the repetition factor was chosen among three values looking at the private chat, and the bucket has only about 12,000 distinct documents, so a high factor makes the vocabulary lean on a few sites. The web evaluation shows no damage so far.


## Conclusions so far

1. Digits: groups of 3 are 1.3% cheaper than single digits overall and about 35% cheaper on numbers. Left or right alignment is a tie on cost.
2. Vocabulary: 32,768 is a reasonable size for a 125M model; 49,152 becomes attractive if the same tokenizer serves a model of 1B parameters, where embeddings weigh less.
3. The tokenizer is tuned to web and news text. Informal conversation needs its own training data (forums, comments, reviews, later synthetic customer-service dialogue). Reddit is not an option: its terms forbid AI training without explicit written permission.

## Next

- Curate the forced emoji list for chat usage (the current one comes from web frequencies).
- Choose the vocabulary size and the digit alignment, then export the final `tokenizer.json` into the repository with its test cases.
- Look for more conversational text with a clean license (the informal bucket is limited to 0.17 GB).
