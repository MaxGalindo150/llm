"""Training horizon, batch size and schedules, as computed by nanochat/scripts/base_train.py.

The formulas are the ones of nanochat (MIT, see THIRD_PARTY_NOTICES.md), moved here as pure
functions so that they can be tested.
"""

import math

# nanochat tunes the hyperparameters on its d12 and transfers them to other depths
B_REF = 2**19  # the optimal batch size of the d12 is ~524,288 tokens (measured by nanochat)


def batch_plan(
    target_param_data_ratio, scaling_params, scaling_params_d12, total_batch_size, weight_decay
):
    """The training horizon, the batch size and the corrections of the LR and the weight decay.

    1) The compute-optimal horizon is `ratio * scaling_params` tokens. The reference horizon D_REF is
       the one of the d12.
    2) The optimal batch size grows as D^0.383 (Power Lines paper, https://arxiv.org/abs/2505.13738).
    3) A bigger batch allows a higher LR: eta ~ sqrt(B / B_REF), as for AdamW (Muon is assumed to
       behave the same; nanochat did not study it carefully).
    4) The weight decay keeps T_epoch = B / (eta * lambda * D) constant (https://arxiv.org/abs/2405.13698):
       lambda = lambda_ref * sqrt(B / B_REF) * (D_REF / D).

    Returns (target_tokens, total_batch_size, batch_lr_scale, weight_decay_scaled).
    """
    target_tokens = int(target_param_data_ratio * scaling_params)
    d_ref = target_param_data_ratio * scaling_params_d12
    if total_batch_size == -1:
        predicted = B_REF * (target_tokens / d_ref) ** 0.383
        total_batch_size = 2 ** round(math.log2(predicted))  # nearest power of 2
    batch_ratio = total_batch_size / B_REF
    batch_lr_scale = batch_ratio**0.5 if batch_ratio != 1.0 else 1.0
    weight_decay_scaled = (
        weight_decay * math.sqrt(total_batch_size / B_REF) * (d_ref / target_tokens)
    )
    return target_tokens, total_batch_size, batch_lr_scale, weight_decay_scaled


def get_lr_multiplier(it, warmup_steps, warmdown_ratio, num_iterations, final_lr_frac):
    """Linear warmup, constant, linear warmdown to `final_lr_frac` of the initial LR."""
    warmdown_iters = round(warmdown_ratio * num_iterations)
    if it < warmup_steps:
        return (it + 1) / warmup_steps
    if it <= num_iterations - warmdown_iters:
        return 1.0
    progress = (num_iterations - it) / warmdown_iters
    return progress * 1.0 + (1 - progress) * final_lr_frac


def get_muon_momentum(it, warmdown_ratio, num_iterations):
    """Momentum of Muon: warms up to 0.97 in 400 steps, and warms down to 0.90 with the LR."""
    warmdown_iters = round(warmdown_ratio * num_iterations)
    warmdown_start = num_iterations - warmdown_iters
    if it < 400:
        frac = it / 400
        return (1 - frac) * 0.85 + frac * 0.97
    if it >= warmdown_start:
        progress = (it - warmdown_start) / warmdown_iters
        return 0.97 * (1 - progress) + 0.90 * progress
    return 0.97


def get_weight_decay(it, weight_decay_scaled, num_iterations):
    """Weight decay of Muon: cosine decay to zero over the training."""
    return weight_decay_scaled * 0.5 * (1 + math.cos(math.pi * it / num_iterations))
