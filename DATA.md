# Data

Datasets are never committed. Scripts download them into a directory given by the `DATA_DIR` environment variable (default: `~/data`).

Licenses below are taken from the dataset cards and are not legal advice. Review them before releasing a model.

| Corpus | Use | License | Notes |
|---|---|---|---|
| FineWeb-2 (spa_Latn) | Base Spanish web text | ODC-By 1.0 | Common Crawl derived. Has a `url` field, so `.mx` domains can be filtered. |
| LatamGPT-Corpus-1.0 | Mexican / Latin American Spanish | Per-document license | Gated. Restriction for entities with more than USD 1B revenue or raised capital. May contain statistical watermarks. |

## Revisions and downloads

Downloaded on 2026-12-16 with `hf download`, pinned to these revisions:

| Corpus | Revision | Files |
|---|---|---|
| HuggingFaceFW/fineweb-2 | `af9c13333eb981300149d5ca60a8e9d659b276b9` | `data/spa_Latn/train/000_00000.parquet` |
| latam-gpt/LatamGPT-Corpus-1.0 | `f29566d17128a96b9e172a156b0d8c92fe24b8d4` | `train-00000-of-00101.parquet` |

## Findings from shard 0

Exploration notebook: `notebooks/explore_data.ipynb`.

- FineWeb-2 shard 0: 3,329,000 documents. Top domain endings: `.com` 57.0%, `.es` 14.0%, `.org` 4.8%, `.mx` 4.4%, `.ar` 4.1%.
- LatamGPT shard 0: 1,471,329 documents. `country` is multi-label. Mexico appears in 23.1% of documents. About 72% of documents are Spanish; the rest is mostly Portuguese and English. 6.1% have no country and 26.4% have no topic.
- Mexico filter: use `language == "spanish"` and at most 2 country labels. Otherwise Portuguese documents tagged with many countries leak in.
- The number of LatamGPT documents under ODC-By (120,848) equals the number from source `latamgpt_17`. An exact-hash comparison against four FineWeb-2 shards found no overlap, so that source does not look derived from FineWeb-2 (see `docs/corpus_design.md`).
- FineWeb2-HQ shard `N` is a subset of FineWeb-2 shard `N`.
- Some LatamGPT documents have no accents ("presentacion", "musica").

## Baseline: `o200k_base` on Mexican Spanish

Measured on random samples from shard 0, whitespace-split words.

| | LatamGPT (es, MX) | FineWeb-2 `.mx` |
|---|---|---|
| Documents | 600 | 1,340 |
| Tokens per word | 1.405 | 1.385 |
| Bytes per token | 4.49 | 4.52 |

`o200k_base` has a vocabulary of about 200k tokens. Our tokenizer will be much smaller, so it should be compared at equal vocabulary size, not against this number directly.

## Evaluation set

Built by `src/data/make_eval_set.py` (seed 42) and written to `$DATA_DIR/eval/eval.parquet` with a `manifest.json`.

- 5,000 documents of at least 200 characters, deduplicated by text hash: 2,000 LatamGPT (es, MX), 2,000 FineWeb-2 `.mx`, 1,000 FineWeb-2 other domains.
- Taken only from shard 0 of each corpus. Tokenizer training data must come from other shards, so train and eval stay disjoint at the file level. Exact and near duplicates across shards still need to be removed from the training data.

## FineWeb2-HQ (epfml/FineWeb2-HQ)

Model-filtered high-quality subset of FineWeb-2 (about 10% retention). License ODC-By per the dataset card. Spanish: 504 files, about 553 GB.

Downloaded on 2026-12-17, revision `c0c06e94fd3a44ae9e802b2b0fc533817601eb5e`, file `spa_Latn/000_00000.parquet` (1.6 GB, 115,787 documents). It has a heavy `embeddings` column that must never be read.

Comparison with the raw FineWeb-2 shard 0 (domain endings, share of documents):

| | raw | HQ |
|---|---|---|
| `.com` | 57.0% | 63.3% |
| `.es` | 14.0% | 7.5% |
| `.org` | 4.8% | 10.2% |
| `.mx` | 4.4% | 2.9% |
| `.ar` | 4.1% | 2.1% |

- The filter does not favor Spain: `.es` halves. But `.mx` also drops, so Mexican content is relatively scarcer in HQ.
- `quality_score` has median 0.30 and ranges from 0.12 to 1.0; low scores still appear in the subset.
- Language identification is not perfect: Portuguese documents appear in `spa_Latn`.
- Tokens per word with `o200k_base`: 1.370 (HQ `.mx`), 1.403 (HQ general), against 1.385 (raw `.mx`). Fertility barely changes.

## Shards for the tokenizer corpus

Downloaded on 2026-12-17 with `src/data/download_tokenizer_corpus.sh` (revisions pinned in the script). Shard 0 of FineWeb-2 and LatamGPT is reserved for the evaluation set and is not used for training.

| Corpus | Revision | Files |
|---|---|---|
| HuggingFaceFW/fineweb-2 | `af9c13333eb981300149d5ca60a8e9d659b276b9` | `spa_Latn/train/000_00003`, `001_00000`, `002_00000` |
| latam-gpt/LatamGPT-Corpus-1.0 | `f29566d17128a96b9e172a156b0d8c92fe24b8d4` | `train-00017`, `train-00040`, `train-00077` |
| epfml/FineWeb2-HQ | `c0c06e94fd3a44ae9e802b2b0fc533817601eb5e` | `spa_Latn/000_00001`, `000_00002` (plus `000_00000` from the exploration) |
| HuggingFaceFW/fineweb (English) | `9bb295ddab0e05d785b879661af7260fed5140fc` | `sample/10BT/000_00000` |

Total on disk: about 42 GB under `$DATA_DIR`.

## Pending

English and code sources, tokenizer training mix, deduplication across corpora.
