import torch

from src.training.sample import generate

VOCAB = 20


class CountingModel:
    """Predicts the token that follows the last one: (last + 1) % VOCAB."""

    def get_device(self):
        return torch.device("cpu")

    def __call__(self, ids):
        logits = torch.zeros(ids.shape[0], ids.shape[1], VOCAB)
        logits.scatter_(2, ((ids + 1) % VOCAB).unsqueeze(-1), 10.0)
        return logits


def test_greedy_generation_follows_the_model():
    assert list(generate(CountingModel(), [0, 5], 4, temperature=0)) == [6, 7, 8, 9]


def test_it_yields_python_ints_and_stops_at_max_tokens():
    out = list(generate(CountingModel(), [0, 17], 5, temperature=0))
    assert out == [18, 19, 0, 1, 2] and all(isinstance(t, int) for t in out)


def test_sampling_with_the_same_seed_is_reproducible():
    a = list(generate(CountingModel(), [0, 3], 6, temperature=1.0, seed=7))
    b = list(generate(CountingModel(), [0, 3], 6, temperature=1.0, seed=7))
    assert a == b


def test_top_k_one_is_greedy():
    greedy = list(generate(CountingModel(), [0, 3], 5, temperature=0))
    top1 = list(generate(CountingModel(), [0, 3], 5, temperature=1.0, top_k=1))
    assert top1 == greedy
