#!/usr/bin/env bash
# Download the shards used to build the tokenizer training corpus.
# Shard 0 of FineWeb-2 and LatamGPT is reserved for the evaluation set
# (see src/data/make_eval_set.py), so it is not listed here.
# Requires `hf` and a Hugging Face login with access to LatamGPT-Corpus-1.0.
set -euo pipefail

DATA_DIR="${DATA_DIR:-$HOME/data}"

FINEWEB2_REV="af9c13333eb981300149d5ca60a8e9d659b276b9"
LATAMGPT_REV="f29566d17128a96b9e172a156b0d8c92fe24b8d4"
FINEWEB2_HQ_REV="c0c06e94fd3a44ae9e802b2b0fc533817601eb5e"
FINEWEB_REV="9bb295ddab0e05d785b879661af7260fed5140fc"

hf download HuggingFaceFW/fineweb-2 --repo-type dataset --revision "$FINEWEB2_REV" \
  --include "data/spa_Latn/train/000_00003.parquet" \
  --include "data/spa_Latn/train/001_00000.parquet" \
  --include "data/spa_Latn/train/002_00000.parquet" \
  --local-dir "$DATA_DIR/fineweb-2"

hf download latam-gpt/LatamGPT-Corpus-1.0 --repo-type dataset --revision "$LATAMGPT_REV" \
  --include "train-00017-of-00101.parquet" \
  --include "train-00040-of-00101.parquet" \
  --include "train-00077-of-00101.parquet" \
  --local-dir "$DATA_DIR/latamgpt"

hf download epfml/FineWeb2-HQ --repo-type dataset --revision "$FINEWEB2_HQ_REV" \
  --include "spa_Latn/000_00001.parquet" \
  --include "spa_Latn/000_00002.parquet" \
  --local-dir "$DATA_DIR/fineweb2-hq"

hf download HuggingFaceFW/fineweb --repo-type dataset --revision "$FINEWEB_REV" \
  --include "sample/10BT/000_00000.parquet" \
  --local-dir "$DATA_DIR/fineweb"

echo "All downloads finished."
