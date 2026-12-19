#!/usr/bin/env bash
# Train a byte-level BPE tokenizer with forced digit groups and emojis, sized to exactly V tokens.
# Usage: [TRAIN_EXTRA='--repeat informal:4'] src/tokenizer/train_forced_tokenizer.sh <vocab_size> <name> <digits: d1|d3l|d3r> <corpus_dir_name>
set -euo pipefail

V="$1"
NAME="$2"
DIGITS="$3"
CORPUS="$4"
RESERVE=1400

train_base() {
  uv run --group tokenizer python src/tokenizer/train_tokenizer.py --digits "$DIGITS" --vocab-size "$1" \
    --corpus "$CORPUS" --emoji-isolated --name "${NAME}_base" ${TRAIN_EXTRA:-} > /dev/null
}

force() {
  uv run --group tokenizer --group data python src/tokenizer/force_tokens.py --src "${NAME}_base" --out "$NAME" \
    --digits "$DIGITS" --emojis 200 --target-vocab "$V" --corpus "$CORPUS" ${EMOJI_FILE:+--emoji-file "$EMOJI_FILE"} "$@"
}

# First pass: see how many tokens must be added, then retrain the base so the total lands on V.
train_base $((V - RESERVE))
NEEDED=$(force --dry-run | sed -n 's/.*tokens nuevos: \([0-9]*\).*/\1/p' | head -1)
BASE=$((V - NEEDED - 8))
echo "tokens a forzar (aprox.): $NEEDED -> base de $BASE tokens"
train_base "$BASE"
force
