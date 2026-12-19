# llm

Open source LLM optimized for Spanish, Mexican Spanish in particular, with some English and no code. A first model of about 125M parameters validates the whole pipeline; a model of about 1B parameters comes later. Training code is meant to be written in C and CUDA, and the tokenizer implementation in Rust once the design is frozen.

Status: early work. The data pipeline and the tokenizer (v1, 49,152 tokens) are done as a prototype. Next: PyTorch reference model and a throughput benchmark on a single RTX 4060.

Everything (code, tests, decisions and data provenance) is documented in this repository.

## Layout

```
src/
  data/        download, evaluation set, per-document features and the tokenizer corpus builder
  tokenizer/   training, forced tokens, evaluation and checks, with its own README (design and results)
artifacts/     small versioned artifacts (tokenizer/v1/tokenizer.json); large ones go to Hugging Face
docs/          corpus_design.md (how the tokenizer corpus is built) and tokenizer_experiments.md (every measurement)
experiments/   template for experiment logs: prediction first, result after
notebooks/     exploration notebooks for the data, dialects, language and accents
DATA.md        corpora, pinned revisions, files and licenses
```

Model code (PyTorch reference, C, CUDA) and training code will live in `src/model/` and `src/training/` when they exist.

## Setup

The Python environment is managed with [uv](https://docs.astral.sh/uv/). Dependencies are split into groups so that training machines do not install what they do not need:

```
uv sync --group data --group tokenizer --group notebooks
```

Data is never committed. Scripts read and write under `DATA_DIR` (default `~/data`). Downloading the corpora needs a Hugging Face login with access to LatamGPT-Corpus-1.0.

## Tokenizer

Byte-level BPE, 49,152 tokens, groups of 3 digits, curated chat emojis, chat special tokens. See [src/tokenizer/README.md](src/tokenizer/README.md) and [docs/tokenizer_experiments.md](docs/tokenizer_experiments.md).

```
python src/tokenizer/check_tokenizer.py artifacts/tokenizer/v1/tokenizer.json
```

## License

Apache 2.0 for the code. Data and model weights have their own terms; see [DATA.md](DATA.md).

An earlier scaffold of this repository (EigenCore Mini Lab, a 4.6M-parameter model plan) is preserved in the branch `archive/eigencore-mini-lab`.
