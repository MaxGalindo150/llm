import json

import pytest
import torch

from src.model.model import ModelConfig, Transformer
from src.training.checkpoint import find_last_step, load_checkpoint, save_checkpoint


def test_save_and_load_roundtrip(tmp_path):
    model_data = {"w": torch.arange(6.0).view(2, 3)}
    optimizer_data = {"state": {0: {"m": torch.ones(3)}}}
    meta = {"step": 7, "loop_state": {"min_val_bpb": 1.5}, "dataloader_state_dict": [1, 2, 3]}
    save_checkpoint(tmp_path, 7, model_data, optimizer_data, meta, rank=0)
    loaded_model, loaded_optimizer, loaded_meta = load_checkpoint(
        tmp_path, 7, "cpu", load_optimizer=True, rank=0
    )
    assert loaded_optimizer is not None
    assert torch.equal(loaded_model["w"], model_data["w"])
    assert torch.equal(loaded_optimizer["state"][0]["m"], torch.ones(3))
    assert loaded_meta == meta
    assert json.loads((tmp_path / "meta_000007.json").read_text()) == meta


def test_every_rank_saves_its_optimizer_but_only_rank_0_saves_the_model(tmp_path):
    save_checkpoint(tmp_path, 3, {"w": torch.zeros(1)}, {"s": 1}, {"step": 3}, rank=0)
    save_checkpoint(tmp_path, 3, {"w": torch.zeros(1)}, {"s": 2}, {"step": 3}, rank=1)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == [
        "meta_000003.json",
        "model_000003.pt",
        "optim_000003_rank0.pt",
        "optim_000003_rank1.pt",
    ]


def test_find_last_step(tmp_path):
    for step in (5, 120, 30):
        save_checkpoint(tmp_path, step, {"w": torch.zeros(1)}, None, {"step": step})
    assert find_last_step(tmp_path) == 120


def test_find_last_step_without_checkpoints_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_last_step(tmp_path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_resuming_from_a_checkpoint_continues_exactly(tmp_path):
    """Model and optimizer state survive a save and a load: the next step is the same."""
    config = ModelConfig(
        d_model=128, n_heads=2, n_kv_heads=2, n_layers=2, d_ff=512, vocab_size=256, max_seq_len=64
    )

    def build_model():
        with torch.device("meta"):
            model = Transformer(config)
        model.to_empty(device="cuda")
        model.init_weights()
        return model

    def train_step(model, optimizer, x, y):
        loss = model(x, y)
        loss.backward()
        optimizer.step()
        model.zero_grad(set_to_none=True)
        return loss.item()

    g = torch.Generator(device="cuda").manual_seed(0)
    batches = [
        (
            torch.randint(0, 256, (2, 64), device="cuda", generator=g),
            torch.randint(0, 256, (2, 64), device="cuda", generator=g),
        )
        for _ in range(5)
    ]
    model = build_model()
    optimizer = model.setup_optimizer()
    for x, y in batches[:3]:
        train_step(model, optimizer, x, y)
    save_checkpoint(tmp_path, 3, model.state_dict(), optimizer.state_dict(), {"step": 3})

    # the same order as train.py: load_state_dict(assign=True) replaces the Parameter objects, so
    # the optimizer has to be created after it
    model2 = build_model()
    model_data, optimizer_data, _ = load_checkpoint(tmp_path, 3, "cuda", load_optimizer=True)
    model2.load_state_dict(model_data, strict=True, assign=True)
    optimizer2 = model2.setup_optimizer()
    assert optimizer_data is not None
    optimizer2.load_state_dict(optimizer_data)
    for k, v in model.state_dict().items():
        assert torch.equal(v, model2.state_dict()[k]), k

    losses = [train_step(model, optimizer, x, y) for x, y in batches[3:]]
    losses2 = [train_step(model2, optimizer2, x, y) for x, y in batches[3:]]
    assert losses2 == pytest.approx(losses, rel=1e-4)
    for k, v in model.state_dict().items():
        torch.testing.assert_close(model2.state_dict()[k].float(), v.float(), rtol=1e-4, atol=1e-6)
