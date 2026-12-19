# llm

Open source LLM optimized for Spanish, Mexican Spanish in particular, with some English and no code. A first model of about 125M parameters validates the whole pipeline; a model of about 1B parameters comes later. Training code is meant to be written in C and CUDA, and the tokenizer implementation in Rust once the design is frozen.

Status: early work. The data pipeline and the tokenizer (v1, 49,152 tokens) are done as a prototype. Next: PyTorch reference model and a throughput benchmark on a single RTX 4060.

Everything (code, tests, decisions and data provenance) is documented in this repository.

## Layout

```
tokenizer/    tokenizer v1 (tokenizer.json) with its README and results
scripts/      data and tokenizer pipeline: download, features, corpus builder, training, evaluation, checks
docs/         corpus_design.md (how the tokenizer corpus is built) and tokenizer_experiments.md (every measurement)
notebooks/    exploration notebooks for the data, dialects, language and accents
DATA.md       corpora, pinned revisions, files and licenses
```

## Setup

The Python environment is managed with [uv](https://docs.astral.sh/uv/). Dependencies are split into groups so that training machines do not install what they do not need:

```
uv sync --group data --group tokenizer --group notebooks
```

Data is never committed. Scripts read and write under `DATA_DIR` (default `~/data`). Downloading the corpora needs a Hugging Face login with access to LatamGPT-Corpus-1.0.

## Tokenizer

Byte-level BPE, 49,152 tokens, groups of 3 digits, curated chat emojis, chat special tokens. See [tokenizer/README.md](tokenizer/README.md) and [docs/tokenizer_experiments.md](docs/tokenizer_experiments.md).

```
python scripts/check_tokenizer.py tokenizer/v1/tokenizer.json
```

## License

Apache 2.0 for the code. Data and model weights have their own terms; see [DATA.md](DATA.md).

An earlier scaffold of this repository (EigenCore Mini Lab, a 4.6M-parameter model plan) is preserved in the branch `archive/eigencore-mini-lab`.
