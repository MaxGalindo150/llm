import math

import pytest

from src.training.schedule import (
    B_REF,
    batch_plan,
    get_lr_multiplier,
    get_muon_momentum,
    get_weight_decay,
)

N, WARMUP, RATIO, FINAL = 100, 10, 0.65, 0.05  # 65 steps of warmdown: it > 35


def lrm(it):
    return get_lr_multiplier(it, WARMUP, RATIO, N, FINAL)


def test_the_lr_warms_up_linearly_then_stays_constant():
    assert lrm(0) == pytest.approx(1 / WARMUP)
    assert lrm(WARMUP - 1) == pytest.approx(1.0)
    assert all(lrm(it) == 1.0 for it in range(WARMUP, 36))


def test_the_lr_warms_down_linearly_to_the_final_fraction():
    assert lrm(35) == 1.0
    assert lrm(N) == pytest.approx(FINAL)
    progress = (N - 68) / 65
    assert lrm(68) == pytest.approx(progress + (1 - progress) * FINAL)
    values = [lrm(it) for it in range(35, N + 1)]
    assert values == sorted(values, reverse=True)


def test_muon_momentum_warms_up_and_down():
    n = 10_000
    assert get_muon_momentum(0, RATIO, n) == pytest.approx(0.85)
    assert get_muon_momentum(200, RATIO, n) == pytest.approx(0.91)  # halfway through the warmup
    assert get_muon_momentum(400, RATIO, n) == pytest.approx(0.97)
    assert get_muon_momentum(3000, RATIO, n) == pytest.approx(0.97)
    assert get_muon_momentum(n, RATIO, n) == pytest.approx(0.90)


def test_weight_decay_follows_a_cosine_to_zero():
    assert get_weight_decay(0, 0.28, N) == pytest.approx(0.28)
    assert get_weight_decay(N // 2, 0.28, N) == pytest.approx(0.14)
    assert get_weight_decay(N, 0.28, N) == pytest.approx(0.0, abs=1e-12)


def test_the_d12_trains_with_the_reference_batch_and_unscaled_hyperparameters():
    tokens, batch, lr_scale, wd = batch_plan(12, 100_000_000, 100_000_000, -1, 0.28)
    assert tokens == 1_200_000_000
    assert batch == B_REF == 524_288
    assert lr_scale == 1.0
    assert wd == pytest.approx(0.28)


def test_a_longer_horizon_grows_the_batch_and_rescales_lr_and_weight_decay():
    # 4x the tokens of the reference: B = B_REF * 4^0.383 = 1.70 * B_REF, rounded to a power of 2
    tokens, batch, lr_scale, wd = batch_plan(12, 400_000_000, 100_000_000, -1, 0.28)
    assert tokens == 4_800_000_000
    assert batch == 2 * B_REF
    assert lr_scale == pytest.approx(math.sqrt(2))
    assert wd == pytest.approx(0.28 * math.sqrt(2) * (1 / 4))


def test_an_explicit_batch_size_is_respected():
    _, batch, lr_scale, _ = batch_plan(12, 100_000_000, 100_000_000, 131_072, 0.28)
    assert batch == 131_072
    assert lr_scale == pytest.approx(0.5)  # sqrt(1/4)


def test_the_scaling_law_mode_with_a_negative_ratio_still_gives_a_batch_size():
    # base_train.py uses --target-param-data-ratio=-1 together with --target-flops
    _, batch, _, _ = batch_plan(-1, 100_000_000, 100_000_000, -1, 0.28)
    assert batch == B_REF
