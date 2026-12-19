# Tokenizer corpus design

Status: draft, decisions so far. Exploration notebooks: `notebooks/corpus_features.ipynb`, `notebooks/corpus_dialect.ipynb`.

## Goal

A sample of a few GB that looks like the pretraining data of the model, used to train the tokenizer. Mexican Spanish is the core, other Latin American Spanish is kept, Peninsular Spanish is reduced, and some English is included. No code.

## Two stages

1. **Features.** One pass over every shard writes a light per-document table (no text): source, shard, document id, domain, country label, length, language score, accent ratio, encoding markers, dialect marker counts, text hash.
2. **Sampling.** Filtering and sampling are queries over that table, so thresholds and mix can change without re-reading the shards. The same design is meant to scale to the pretraining corpus.

Shard 0 of FineWeb-2 and LatamGPT is reserved for the evaluation set. Training data comes from other shards.

## Filters decided

| Filter | Decision |
|---|---|
| Minimum length | 200 characters (1,000 for the accent ratio feature) |
| Accent ratio | drop documents with fewer than 0.5% accented letters (median is about 2.2%) |
| Encoding | repair literal `\uXXXX` escapes and clean mojibake (cp1252 / mac_roman / mac_latin2 re-decoding); drop documents that keep 3 or more markers afterwards |
| Unicode | normalize to NFC |
| Duplicates | exact hash of normalized text, within and across corpora |
| Language | LatamGPT: `language == "spanish"` (the label is reliable: 99.9% of those documents are mostly Spanish by stopword windows). FineWeb-2 and FineWeb2-HQ: `language_score >= 0.98` (drops about 1.7%) and drop documents with 50% or more of their 40-word windows detected as another language (0.1-0.4%). Notebook: `notebooks/corpus_language.ipynb` |

Lost-character mojibake (`Ã` or `√` followed by nothing) is not repaired: the missing byte can be `é` or `í`, so any rule is a guess.

## Dialect buckets

Documents are assigned to buckets by markers in the text, not by country. Country exclusion would discard formal Argentine or Uruguayan text, which has almost no voseo.

| Bucket | Rule (exploratory) |
|---|---|
| voseo | 3 or more voseo markers |
| spain | 3 or more Peninsular markers, or `.es` domain |
| mexico | 3 or more Mexican markers, or `.mx` domain, or LatamGPT country label Mexico (at most 2 labels) |
| general | everything else |

Measured on 5,000-document samples of long documents:

| | voseo | spain | mexico | general |
|---|---|---|---|---|
| FineWeb-2 | 0.3% | 16.3% | 7.6% | 75.8% |
| LatamGPT | 0.8% | 0.2% | 28.3% | 70.6% |
| FineWeb2-HQ | 0.2% | 9.0% | 5.0% | 85.8% |

Notes:

- Voseo is rare (under 1% of documents), so down-weighting it is cheap.
- The `mexico` bucket mixes dialect and topic: entity names (México, CDMX, IMSS, state names) fire on texts about Mexico written in neutral Spanish. Lexical markers (ahorita, chamba, chido, güey) are the strict dialect signal and are rarer.
- Spain markers also catch religious and Vatican texts that use `vosotros`.
- Recall of the voseo markers is not yet verified.

## Language contamination

Measured on 5,000-document samples. Documents with 20% or more of their windows in another language: FineWeb-2 1.5%, HQ 1.6%, LatamGPT 0.9%; with 50% or more: 0.4%, 0.2%, 0.08%. More than 85% of that is English (bilingual pages, quotes, reviews); Portuguese inside `spa_Latn` is about 0.1%. The stopword classifier cannot tell Spanish with English passages from truly bilingual pages, so only the 50% cut is used.

## Duplicates (exact hash of normalized text)

Measured with `src/data/compute_hashes.py` over the 11 downloaded shards (13.5M FineWeb-2, 0.34M HQ and 5.8M LatamGPT documents).

| | Result |
|---|---|
| Inside FineWeb-2 (4 shards) | 10 duplicates (0.000%): already deduplicated |
| Inside FineWeb2-HQ (3 shards) | 0 |
| Inside LatamGPT (4 shards) | 24,123 duplicates (0.415%; 0.04% to 0.9% depending on the source) |
| LatamGPT against FineWeb-2 / HQ | 0.02% / 0.00%: no overlap (chance would be about 2.7% if a source were derived from FineWeb-2) |
| HQ against FineWeb-2 | HQ shard `N` is a subset of FineWeb-2 shard `N` (HQ `000_00000` matches FineWeb-2 `000_00000` in 114,448 of 115,787 documents) |
| Training shards against the evaluation set | FineWeb-2: 0; LatamGPT: 31; HQ: 96 (all from HQ `000_00000`) |

Consequences:

- Exact deduplication is needed inside LatamGPT only.
- HQ `000_00000` must not be used for training, because it is a subset of the evaluation shard. HQ `000_00001` and `000_00002` are subsets of FineWeb-2 shards we have not downloaded; if those FineWeb-2 shards are ever added, HQ shard `N` and FineWeb-2 shard `N` must not be used together.
- The sampling stage removes every document whose hash matches the evaluation set.
- The earlier hypothesis that LatamGPT source `latamgpt_17` derives from FineWeb-2 is not supported by exact hashes. A different crawl with different extraction could still overlap; that would need near-duplicate detection.

## Mix (hypothesis, to be tuned with the evaluation set)

| Bucket | Share of bytes |
|---|---|
| Mexico | ~35% |
| Latin America general | ~45% |
| Spain | ~7% |
| Voseo | ~2% |
| English | ~8% |

## Open questions

- Recall of the voseo markers (read informal `.ar` documents that were not flagged).
- Near-duplicate detection (MinHash). Only exact duplicates were measured.
- Byte budget per bucket and per-document length cap.
