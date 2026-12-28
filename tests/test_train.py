"""Runs the training script end to end on a synthetic dataset (needs a GPU)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

ROOT = Path(__file__).resolve().parent.parent
VOCAB = 49152  # the dataset must match the tokenizer


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    path = tmp_path_factory.mktemp("train_dataset")
    rng = np.random.default_rng(0)

    def docs(n):
        out = []
        for _ in range(n):
            length = int(np.clip(rng.lognormal(4.5, 0.8), 20, 400))
            out.append(
                np.concatenate([[0], rng.integers(40, 2000, size=length - 1)]).astype(np.uint16)
            )
        return np.concatenate(out)

    for i in range(2):
        np.save(path / f"train_{i:04d}.npy", docs(300))
    np.save(path / "val.npy", docs(60))
    token_bytes = np.full(VOCAB, 3, dtype=np.int32)
    token_bytes[:40] = 0  # the special tokens
    np.save(path / "token_bytes.npy", token_bytes)
    manifest = {
        "tokenizer": str(ROOT / "artifacts/tokenizer/v1/tokenizer.json"),
        "vocab_size": VOCAB,
        "train": {"shards": [{"file": f"train_{i:04d}.npy"} for i in range(2)]},
    }
    (path / "manifest.json").write_text(json.dumps(manifest))
    return path


def train(dataset, runs_dir, *extra):
    args = [
        sys.executable, "-m", "src.training.train",
        "--dataset", str(dataset), "--runs-dir", str(runs_dir), "--model-tag", "t",
        "--depth", "2", "--max-seq-len", "128", "--device-batch-size", "2",
        "--total-batch-size", "512", "--num-iterations", "6", "--warmup-steps", "2",
        "--eval-every", "3", "--eval-tokens", "1024", "--sample-every", "-1",
        "--no-compile", *extra,
    ]  # fmt: skip
    result = subprocess.run(
        args, check=False, cwd=ROOT, capture_output=True, text=True, timeout=900
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-3000:]
    return result.stdout


def events(runs_dir):
    lines = (runs_dir / "t" / "log.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_a_run_trains_evaluates_and_saves(dataset, tmp_path):
    out = train(dataset, tmp_path)
    assert "gradient accumulation steps: 2" in out  # 512 tokens / (2 x 128 per micro-batch)
    evals = [e for e in events(tmp_path) if e["event"] == "eval"]
    assert [e["step"] for e in evals] == [0, 3, 6]
    assert all(np.isfinite(e["val_bpb"]) for e in evals)
    assert evals[0]["val_bpb"] > 1.0  # an untrained model
    assert (tmp_path / "t" / "model_000006.pt").exists()
    assert events(tmp_path)[-1]["event"] == "end"


def test_it_stops_and_resumes_where_it_left_off(dataset, tmp_path):
    train(dataset, tmp_path, "--stop-at-step", "3")
    for name in ("model_000003.pt", "optim_000003_rank0.pt", "meta_000003.json"):
        assert (tmp_path / "t" / name).exists()
    assert not (tmp_path / "t" / "model_000006.pt").exists()

    out = train(dataset, tmp_path, "--resume-from-step", "3")
    assert "Resuming optimization from step 3" in out
    assert "step 00003/00006" in out and "step 00002/00006" not in out
    assert (tmp_path / "t" / "model_000006.pt").exists()
    meta = json.loads((tmp_path / "t" / "meta_000006.json").read_text())
    assert meta["step"] == 6
