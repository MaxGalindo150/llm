import math

import torch

from src.training.loss_eval import evaluate_bpb

VOCAB = 50


class FakeModel:
    """Per-token loss is a known function of the input and the target; -1 targets are ignored."""

    def get_device(self):
        return torch.device("cpu")

    def __call__(self, x, y, loss_reduction="mean"):
        assert loss_reduction == "none"
        loss = ((x * 3 + y * 7) % 11).float() / 10 + 0.5
        return torch.where(y >= 0, loss, torch.zeros_like(loss))


def token_bytes():
    tb = torch.arange(VOCAB, dtype=torch.int32) % 5 + 1
    tb[0] = 0  # <|endoftext|> weighs 0 bytes
    return tb


def batches(n, with_ignored=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        x = torch.randint(0, VOCAB, (3, 16), generator=g)
        y = torch.randint(0, VOCAB, (3, 16), generator=g)
        y[:, 0] = 0  # some targets are the special token
        if with_ignored:
            y[0, 5:9] = -1
        out.append((x, y))
    return out


def direct_bpb(data, tb):
    nats, total_bytes = 0.0, 0
    for x, y in data:
        for loss, target in zip(FakeModel()(x, y, loss_reduction="none").view(-1), y.view(-1)):
            if target < 0:
                continue
            n = int(tb[target])
            if n > 0:
                nats += float(loss)
                total_bytes += n
    return nats / (math.log(2) * total_bytes)


def test_bpb_matches_a_direct_computation():
    data, tb = batches(5), token_bytes()
    assert math.isclose(evaluate_bpb(FakeModel(), data, 5, tb), direct_bpb(data, tb), rel_tol=1e-5)


def test_bpb_ignores_the_masked_targets():
    data, tb = batches(5, with_ignored=True), token_bytes()
    assert math.isclose(evaluate_bpb(FakeModel(), data, 5, tb), direct_bpb(data, tb), rel_tol=1e-5)


def test_special_tokens_do_not_count():
    tb = token_bytes()
    only_special = [(torch.randint(0, VOCAB, (2, 8)), torch.zeros(2, 8, dtype=torch.long))]
    assert evaluate_bpb(FakeModel(), only_special, 1, tb) == float("inf")


def test_it_uses_exactly_the_requested_steps():
    data, tb = batches(6), token_bytes()
    assert math.isclose(
        evaluate_bpb(FakeModel(), data, 3, tb), direct_bpb(data[:3], tb), rel_tol=1e-5
    )
