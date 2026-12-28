import json

import numpy as np
import pytest
import torch

from src.model.common import get_dist_info
from src.training.dataloader import (
    BOS_ID,
    choose_document,
    documents,
    packed_batches,
    packed_batches_without_state,
    shard_paths,
)

N_SHARDS, DOCS_PER_SHARD, N_VAL_DOCS = 3, 400, 100


def make_docs(rng, n):
    lengths = np.clip(rng.lognormal(mean=4.0, sigma=0.9, size=n).astype(int), 6, 600)
    docs = []
    for length in lengths:
        body = rng.integers(1, 1000, size=length - 1, dtype=np.uint16)
        docs.append(np.concatenate([[BOS_ID], body]).astype(np.uint16))
    return docs


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """A small synthetic dataset with the layout of build_pretrain_shards.py."""
    path = tmp_path_factory.mktemp("dataset")
    rng = np.random.default_rng(0)
    shards = []
    for i in range(N_SHARDS):
        docs = make_docs(rng, DOCS_PER_SHARD)
        np.save(path / f"train_{i:04d}.npy", np.concatenate(docs))
        shards.append({"file": f"train_{i:04d}.npy", "docs": len(docs)})
    np.save(path / "val.npy", np.concatenate(make_docs(rng, N_VAL_DOCS)))
    (path / "manifest.json").write_text(json.dumps({"train": {"shards": shards}}))
    return path


def all_docs(dataset, split="train"):
    docs = []
    for p in shard_paths(dataset, split):
        tokens = np.load(p)
        starts = np.flatnonzero(tokens == BOS_ID)
        ends = np.append(starts[1:], len(tokens))
        docs += [tokens[s:e] for s, e in zip(starts, ends)]
    return docs


def take(loader, n):
    out = []
    for _ in range(n):
        x, y, state = next(loader)
        out.append((x.clone(), y.clone(), state))
    return out


def test_rows_are_bos_aligned_and_targets_are_shifted(dataset):
    B, T = 4, 64
    loader = packed_batches(dataset, B, T, "train", device="cpu", rank=0, world_size=1)
    for x, y, _ in take(loader, 20):
        assert x.shape == (B, T) and y.shape == (B, T)
        assert (x[:, 0] == BOS_ID).all()
        assert torch.equal(x[:, 1:], y[:, :-1])


def test_rows_hold_whole_documents_or_a_cropped_prefix(dataset):
    B, T = 4, 128
    by_key = {tuple(d[:4]): d for d in all_docs(dataset)}
    loader = packed_batches(dataset, B, T, "train", device="cpu", rank=0, world_size=1)
    checked = 0
    for x, y, _ in take(loader, 20):
        for row in torch.cat([x, y[:, -1:]], dim=1).numpy():
            starts = np.flatnonzero(row == BOS_ID)
            ends = np.append(starts[1:], len(row))
            for k, (s, e) in enumerate(zip(starts, ends)):
                segment = row[s:e]
                if len(segment) < 4:
                    continue
                doc = by_key[tuple(segment[:4])]
                if k < len(starts) - 1:
                    assert np.array_equal(segment, doc)  # a document that fit entirely
                else:
                    assert np.array_equal(segment, doc[: len(segment)])  # possibly cropped
                checked += 1
    assert checked > 100


def test_no_padding_every_row_is_full(dataset):
    B, T, n_batches = 4, 100, 25
    stats = {}
    loader = packed_batches(dataset, B, T, "train", device="cpu", rank=0, world_size=1, stats=stats)
    take(loader, n_batches)
    assert stats["tokens_used"] == n_batches * B * (T + 1)
    assert stats["tokens_cropped"] > 0


def test_loader_is_deterministic(dataset):
    def run():
        loader = packed_batches(dataset, 2, 64, "train", device="cpu", rank=0, world_size=1)
        return take(loader, 5)

    for (x1, y1, s1), (x2, y2, s2) in zip(run(), run()):
        assert torch.equal(x1, x2) and torch.equal(y1, y2) and s1 == s2


def test_ranks_partition_the_documents_of_an_epoch(dataset):
    paths = shard_paths(dataset, "train")
    world_size, seen = 3, []
    for rank in range(world_size):
        stream = documents(paths, rank, world_size)
        mine = set()
        for _, (shard, doc, epoch) in stream:
            if epoch > 1:
                break
            mine.add((shard, doc))
        seen.append(mine)
    assert sum(len(s) for s in seen) == N_SHARDS * DOCS_PER_SHARD
    assert len(set.union(*seen)) == N_SHARDS * DOCS_PER_SHARD  # disjoint and complete


def test_the_stream_starts_a_new_epoch_with_the_first_document(dataset):
    paths = shard_paths(dataset, "train")
    stream = documents(paths, 0, 1)
    first, _ = next(stream)
    for _ in range(N_SHARDS * DOCS_PER_SHARD - 1):
        next(stream)
    doc, (shard, i, epoch) = next(stream)
    assert epoch == 2 and (shard, i) == (0, 0)
    assert np.array_equal(doc, first)


@pytest.mark.parametrize("world_size,rank", [(1, 0), (3, 1)])
def test_resume_continues_with_the_next_document(dataset, world_size, rank):
    paths = shard_paths(dataset, "train")
    reference = []
    stream = documents(paths, rank, world_size)
    for _ in range(300):
        reference.append(next(stream))
    k = 137
    resumed = documents(paths, rank, world_size, resume_state=reference[k][1])
    for expected_doc, expected_state in reference[k + 1 :]:
        doc, state = next(resumed)
        assert state == expected_state and np.array_equal(doc, expected_doc)


def test_resume_of_the_batch_loader_does_not_repeat_documents(dataset):
    B, T = 2, 64
    loader = packed_batches(dataset, B, T, "train", device="cpu", rank=0, world_size=1)
    first = take(loader, 4)
    state = first[-1][2]
    resumed = packed_batches(
        dataset, B, T, "train", device="cpu", rank=0, world_size=1, resume_state=state
    )
    _, _, new_state = next(resumed)
    # the stream continues after the last document that was read: (epoch, shard, doc) moves forward
    assert (new_state[2], new_state[0], new_state[1]) > (state[2], state[0], state[1])


def test_validation_split_reads_val_npy(dataset):
    loader = packed_batches(dataset, 2, 64, "val", device="cpu", rank=0, world_size=1)
    x, _, state = next(loader)
    assert x.shape == (2, 64) and state[0] == 0


def test_get_dist_info_reads_the_torchrun_variables(monkeypatch):
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    assert get_dist_info() == (False, 0, 0, 1)
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "8")
    assert get_dist_info() == (True, 3, 1, 8)


def test_choose_the_largest_document_that_fits():
    assert choose_document(np.array([10, 50, 30, 45]), 40) == (2, 30, 0)
    assert choose_document(np.array([10, 50, 30, 45]), 30) == (2, 30, 0)  # an exact fit


def test_when_nothing_fits_crop_the_shortest_document():
    assert choose_document(np.array([60, 50, 80, 55]), 20) == (1, 20, 30)
    assert choose_document(np.array([60, 50, 80, 55]), 49) == (1, 49, 1)


def test_the_stateless_wrapper_yields_pairs(dataset):
    loader = packed_batches_without_state(dataset, 2, 32, "val", device="cpu", rank=0, world_size=1)
    batch = next(loader)
    assert len(batch) == 2 and batch[0].shape == (2, 32)
