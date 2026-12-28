"""Pre-train the base model. From the root of the repository:

    python -m src.training.train --depth=12 --device-batch-size=1

or distributed (nothing else changes; the gradient accumulation adapts to the number of GPUs):

    torchrun --standalone --nproc_per_node=8 -m src.training.train -- --depth=12 --device-batch-size=32

Adapted from nanochat/scripts/base_train.py (MIT, see THIRD_PARTY_NOTICES.md). What changes: the
data are the pre-tokenized shards of build_pretrain_shards.py, the metrics go to a local JSON lines
file instead of wandb, the samples are in Spanish and use a naive generation (there is no KV cache
yet), and there is no CORE evaluation (its tasks are in English) and no FP8.
"""

import argparse
import gc
import json
import os
import time
from dataclasses import asdict
from typing import cast

import torch
import torch._dynamo
import torch.distributed as dist
from tokenizers import Tokenizer

from src.model.common import COMPUTE_DTYPE, COMPUTE_DTYPE_REASON
from src.model.flash_attention import HAS_FA3, USE_FA3
from src.model.model import ModelConfig, Transformer
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.common import (
    MetricsLog,
    autodetect_device_type,
    compute_cleanup,
    compute_init,
    get_peak_flops,
    is_ddp_initialized,
    print0,
)
from src.training.dataloader import (
    DATA_DIR,
    load_token_bytes,
    packed_batches,
    packed_batches_without_state,
    resolve_dataset,
)
from src.training.loss_eval import evaluate_bpb
from src.training.sample import complete
from src.training.schedule import (
    batch_plan,
    get_lr_multiplier,
    get_muon_momentum,
    get_weight_decay,
)

# The optimizer functions are compiled once per (shape, rank, dtype) of the parameters, and the
# default limit of 8 recompilations is too tight for the number of distinct parameters of the model.
torch._dynamo.config.recompile_limit = 32

SAMPLE_PROMPTS = [
    "La capital de México es",
    "El símbolo químico del oro es",
    "Si ayer fue viernes, mañana será",
    "Lo opuesto de caliente es",
    "Los planetas del sistema solar son:",
    "Mi color favorito es",
    "Si 5*x + 3 = 13, entonces x es",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Pretrain the base model")
    parser.add_argument("--dataset", type=str, default="pretrain_latam_v0", help="dataset dir")
    parser.add_argument("--runs-dir", type=str, default=str(DATA_DIR / "runs"))
    parser.add_argument(
        "--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)"
    )
    # Model architecture
    parser.add_argument("--depth", type=int, default=12, help="depth of the Transformer model")
    parser.add_argument(
        "--aspect-ratio", type=int, default=64, help="model_dim = depth * aspect_ratio"
    )
    parser.add_argument(
        "--head-dim", type=int, default=128, help="target head dimension for attention"
    )
    parser.add_argument("--max-seq-len", type=int, default=2048, help="max context length")
    parser.add_argument("--window-pattern", type=str, default="SSSL", help="sliding window pattern")
    # Training horizon (only one used, in order of precedence)
    parser.add_argument("--num-iterations", type=int, default=-1, help="explicit number of steps")
    parser.add_argument(
        "--target-flops", type=float, default=-1.0, help="steps to reach these FLOPs"
    )
    parser.add_argument(
        "--target-param-data-ratio",
        type=float,
        default=12,
        help="steps to keep this data:param ratio (Chinchilla=20)",
    )
    # Optimization
    parser.add_argument("--device-batch-size", type=int, default=32, help="per-device batch size")
    parser.add_argument("--total-batch-size", type=int, default=-1, help="tokens (-1 = automatic)")
    parser.add_argument(
        "--embedding-lr", type=float, default=0.3, help="LR of the embeddings (Adam)"
    )
    parser.add_argument("--unembedding-lr", type=float, default=0.008, help="LR of lm_head (Adam)")
    parser.add_argument(
        "--weight-decay", type=float, default=0.28, help="cautious weight decay of Muon"
    )
    parser.add_argument("--matrix-lr", type=float, default=0.02, help="LR of the matrices (Muon)")
    parser.add_argument("--scalar-lr", type=float, default=0.5, help="LR of the scalars")
    parser.add_argument("--warmup-steps", type=int, default=40, help="steps of LR warmup")
    parser.add_argument(
        "--warmdown-ratio", type=float, default=0.65, help="fraction of the warmdown"
    )
    parser.add_argument("--final-lr-frac", type=float, default=0.05, help="final LR / initial LR")
    parser.add_argument("--resume-from-step", type=int, default=-1, help="-1 = disable")
    # Evaluation
    parser.add_argument(
        "--eval-every", type=int, default=250, help="val bpb every N steps (-1 = off)"
    )
    parser.add_argument("--eval-tokens", type=int, default=4 * 524288, help="tokens of the val bpb")
    parser.add_argument(
        "--sample-every", type=int, default=2000, help="samples every N steps (-1 = off)"
    )
    parser.add_argument(
        "--save-every", type=int, default=-1, help="checkpoint every N steps (-1 = end)"
    )
    # Not in nanochat
    parser.add_argument(
        "--stop-at-step", type=int, default=-1, help="save a checkpoint and stop here"
    )
    parser.add_argument("--no-compile", action="store_true", help="do not torch.compile the model")
    # Output
    parser.add_argument("--model-tag", type=str, default=None, help="name of the run directory")
    return parser.parse_args()


def build_model_meta(depth, args, vocab_size):
    """The model on the meta device (shapes only, no data) for a given depth."""
    config = ModelConfig.from_depth(
        depth,
        aspect_ratio=args.aspect_ratio,
        head_dim=args.head_dim,
        vocab_size=vocab_size,
        max_seq_len=args.max_seq_len,
        window_pattern=args.window_pattern,
    )
    with torch.device("meta"):
        return Transformer(config)


def main():
    args = parse_args()
    user_config = vars(args).copy()  # for logging

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    _ddp, ddp_rank, _ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    master_process = ddp_rank == 0
    synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
    get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0
    if device_type == "cuda":
        gpu_device_name = torch.cuda.get_device_name(0)
        gpu_peak_flops = get_peak_flops(gpu_device_name)
        print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
    else:
        gpu_peak_flops = float("inf")  # MFU is not meaningful for the CPU or MPS
    print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")
    assert COMPUTE_DTYPE != torch.float16, "fp16 needs a GradScaler, which is not implemented here"
    if USE_FA3:
        print0("Using Flash Attention 3")
    else:
        print0("!" * 80)
        print0(
            f"WARNING: Flash Attention 3 is not used (available: {HAS_FA3}), falling back to SDPA"
        )
        if args.window_pattern != "L":
            print0(f"WARNING: SDPA is slow with the sliding window pattern '{args.window_pattern}'")
        print0("!" * 80)

    # Data, tokenizer and the bytes of every token (for the bits per byte)
    data_dir = resolve_dataset(args.dataset)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    tokenizer = Tokenizer.from_file(manifest["tokenizer"])
    tokenizer.encode_special_tokens = True
    vocab_size = tokenizer.get_vocab_size()
    assert vocab_size == manifest["vocab_size"], "the tokenizer does not match the dataset"
    token_bytes = load_token_bytes(data_dir, device)
    print0(f"Vocab size: {vocab_size:,}")

    # Initialize the model: meta device, empty storage on the device, then the weights
    model = build_model_meta(args.depth, args, vocab_size)
    model_config = model.config
    model_config_kwargs = asdict(model_config)
    print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")
    model.to_empty(device=device)
    model.init_weights()

    # If we are resuming, overwrite the model parameters with those of the checkpoint
    output_dirname = args.model_tag if args.model_tag else f"d{args.depth}"
    checkpoint_dir = os.path.join(args.runs_dir, output_dirname)
    resuming = args.resume_from_step != -1
    optimizer_data = None
    meta_data: dict = {}
    if resuming:
        print0(f"Resuming optimization from step {args.resume_from_step}")
        model_data, optimizer_data, meta_data = load_checkpoint(
            checkpoint_dir, args.resume_from_step, device, load_optimizer=True, rank=ddp_rank
        )
        model.load_state_dict(model_data, strict=True, assign=True)
        del model_data  # free up this memory after the copy
    metrics = MetricsLog(os.path.join(checkpoint_dir, "log.jsonl"), enabled=master_process)
    metrics.log(event="config", **user_config, model=model_config_kwargs)

    # Compile the model; orig_model is the original, for the checkpoints and the samples
    orig_model = model
    if not args.no_compile:
        model = cast(Transformer, torch.compile(model, dynamic=False))

    # Parameter counts, horizon, batch size and corrections of the hyperparameters
    param_counts = orig_model.num_scaling_params()
    print0("Parameter counts:")
    for key, value in param_counts.items():
        print0(f"{key:24s}: {value:,}")
    num_flops_per_token = orig_model.estimate_flops()
    print0(f"Estimated FLOPs per token: {num_flops_per_token:e}")

    def scaling_params(counts):
        # transformer matrices + lm_head gives the cleanest scaling laws (nanochat, dev/LOG.md)
        return counts["transformer_matrices"] + counts["lm_head"]

    d12_counts = build_model_meta(12, args, vocab_size).num_scaling_params()  # the reference
    target_tokens, total_batch_size, batch_lr_scale, weight_decay_scaled = batch_plan(
        args.target_param_data_ratio,
        scaling_params(param_counts),
        scaling_params(d12_counts),
        args.total_batch_size,
        args.weight_decay,
    )
    if args.total_batch_size == -1:
        print0(f"Auto-computed optimal batch size: {total_batch_size:,} tokens")
    if batch_lr_scale != 1.0:
        print0(f"Scaling LRs by {batch_lr_scale:.4f} for batch size {total_batch_size:,}")
    if weight_decay_scaled != args.weight_decay:
        print0(f"Scaling weight decay from {args.weight_decay:.6f} to {weight_decay_scaled:.6f}")

    optimizer = orig_model.setup_optimizer(
        unembedding_lr=args.unembedding_lr * batch_lr_scale,
        embedding_lr=args.embedding_lr * batch_lr_scale,
        scalar_lr=args.scalar_lr * batch_lr_scale,
        matrix_lr=args.matrix_lr * batch_lr_scale,
        weight_decay=weight_decay_scaled,
    )
    if resuming:
        assert optimizer_data is not None
        optimizer.load_state_dict(optimizer_data)
        del optimizer_data

    # Data loaders for train/val
    B, T = args.device_batch_size, args.max_seq_len
    dataloader_resume_state_dict = None if not resuming else meta_data["dataloader_state_dict"]
    loader_stats = {}
    train_loader = packed_batches(
        args.dataset,
        B,
        T,
        "train",
        device=device_type,
        resume_state=dataloader_resume_state_dict,
        stats=loader_stats,
    )

    def build_val_loader():
        return packed_batches_without_state(args.dataset, B, T, "val", device=device_type)

    x, y, dataloader_state_dict = next(train_loader)  # kick off the load of the first batch

    # Number of iterations: given, or from the target FLOPs, or from the data:param ratio
    assert args.num_iterations > 0 or args.target_param_data_ratio > 0 or args.target_flops > 0
    if args.num_iterations > 0:
        num_iterations = args.num_iterations
        print0(f"Using user-provided number of iterations: {num_iterations:,}")
    elif args.target_flops > 0:
        num_iterations = round(args.target_flops / (num_flops_per_token * total_batch_size))
        print0(f"Calculated number of iterations from target FLOPs: {num_iterations:,}")
    else:
        num_iterations = target_tokens // total_batch_size
        print0(f"Calculated number of iterations from target data:param ratio: {num_iterations:,}")
    total_tokens = total_batch_size * num_iterations
    num_scaling_params = scaling_params(param_counts)
    print0(f"Total number of training tokens: {total_tokens:,}")
    print0(f"Tokens : Scaling params ratio: {total_tokens / num_scaling_params:.2f}")
    print0(f"Total training FLOPs estimate: {num_flops_per_token * total_tokens:e}")

    # Loop state (updated by the training loop)
    if not resuming:
        step = 0
        val_bpb = None  # will be set if eval_every > 0
        min_val_bpb = float("inf")
        smooth_train_loss = 0  # EMA of the training loss
        total_training_time = 0  # total wall-clock time of the training
    else:
        step = meta_data["step"]
        loop_state = meta_data["loop_state"]
        val_bpb = meta_data["val_bpb"]
        min_val_bpb = loop_state["min_val_bpb"]
        smooth_train_loss = loop_state["smooth_train_loss"]
        total_training_time = loop_state["total_training_time"]

    # Gradient accumulation steps to reach the total batch size
    tokens_per_fwdbwd = B * T  # per rank
    world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size
    assert total_batch_size % world_tokens_per_fwdbwd == 0, (
        f"total_batch_size ({total_batch_size}) must be a multiple of {world_tokens_per_fwdbwd}."
    )
    grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
    print0(f"Tokens / micro-batch / rank: {B} x {T} = {tokens_per_fwdbwd:,}")
    print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
    print0(
        f"Total batch size {total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}"
    )

    # Go!
    while True:
        last_step = (
            step == num_iterations
        )  # the loop runs num_iterations+1 times to eval/save at the end
        stop_now = args.stop_at_step > 0 and step == args.stop_at_step
        flops_so_far = num_flops_per_token * total_batch_size * step

        # once in a while: the val bpb (all ranks participate)
        if args.eval_every > 0 and (last_step or step % args.eval_every == 0):
            model.eval()
            val_loader = build_val_loader()
            eval_steps = args.eval_tokens // (B * T * ddp_world_size)
            val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes)
            print0(f"Step {step:05d} | Validation bpb: {val_bpb:.6f}")
            min_val_bpb = min(min_val_bpb, val_bpb)
            metrics.log(
                event="eval",
                step=step,
                total_training_flops=flops_so_far,
                total_training_time=total_training_time,
                val_bpb=val_bpb,
            )
            model.train()

        # once in a while: samples from the model (only on the master process)
        if (
            args.sample_every > 0
            and master_process
            and (last_step or (step > 0 and step % args.sample_every == 0))
        ):
            orig_model.eval()
            for prompt in SAMPLE_PROMPTS:
                print0(complete(orig_model, tokenizer, prompt))
            orig_model.train()

        # save a checkpoint: at the end, or every save_every steps, except at the first step
        if (
            last_step
            or stop_now
            or (
                step > 0
                and step != args.resume_from_step
                and args.save_every > 0
                and step % args.save_every == 0
            )
        ):
            save_checkpoint(
                checkpoint_dir,
                step,
                orig_model.state_dict(),  # model parameters
                optimizer.state_dict(),
                {  # metadata saved as json
                    "step": step,
                    "val_bpb": val_bpb,  # loss at the last evaluation
                    "model_config": model_config_kwargs,
                    "user_config": user_config,  # inputs to the training script
                    "device_batch_size": args.device_batch_size,
                    "max_seq_len": args.max_seq_len,
                    "total_batch_size": total_batch_size,
                    "dataloader_state_dict": dataloader_state_dict,
                    "loop_state": {  # all the loop state (other than the step) to resume
                        "min_val_bpb": min_val_bpb,
                        "smooth_train_loss": smooth_train_loss,
                        "total_training_time": total_training_time,
                    },
                },
                rank=ddp_rank,
            )

        if last_step or stop_now:
            break

        # -------------------------------------------------------------------------
        # single training step: evaluate the gradient
        synchronize()
        t0 = time.time()
        train_loss = torch.zeros((), device=device)
        for _micro_step in range(grad_accum_steps):
            loss = model(x, y)
            train_loss = loss.detach()  # for logging
            loss = loss / grad_accum_steps  # each .backward() is a grad sum => normalize here
            loss.backward()
            x, y, dataloader_state_dict = next(train_loader)  # prefetch while the GPU is busy
        # step the optimizer
        lrm = get_lr_multiplier(
            step, args.warmup_steps, args.warmdown_ratio, num_iterations, args.final_lr_frac
        )
        muon_momentum = get_muon_momentum(step, args.warmdown_ratio, num_iterations)
        muon_weight_decay = get_weight_decay(step, weight_decay_scaled, num_iterations)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
            if group["kind"] == "muon":
                group["momentum"] = muon_momentum
                group["weight_decay"] = muon_weight_decay
        optimizer.step()
        model.zero_grad(set_to_none=True)
        train_loss_f = train_loss.item()  # .item() is a CPU-GPU sync point
        synchronize()
        dt = time.time() - t0
        # -------------------------------------------------------------------------

        # logging (CPU action only)
        ema_beta = 0.9  # EMA decay factor, just for nicer logging
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
        debiased_smooth_loss = smooth_train_loss / (1 - ema_beta ** (step + 1))
        pct_done = 100 * step / num_iterations
        tok_per_sec = int(total_batch_size / dt)
        flops_per_sec = num_flops_per_token * total_batch_size / dt
        mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size)
        if step > 10:
            total_training_time += dt  # only count the time after the first 10 steps
        steps_done = step - 10
        if steps_done > 0:
            avg_time_per_step = total_training_time / steps_done
            eta_str = f" | eta: {(num_iterations - step) * avg_time_per_step / 60:.1f}m"
        else:
            eta_str = ""
        seen = loader_stats["tokens_used"] + loader_stats["tokens_cropped"]
        cropped = loader_stats["tokens_cropped"] / seen
        epoch = (
            f"{dataloader_state_dict[2]} shard: {dataloader_state_dict[0]} cropped: {cropped:.1%}"
        )
        print0(
            f"step {step:05d}/{num_iterations:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f}"
            f" | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,}"
            f" | bf16_mfu: {mfu:.2f} | epoch: {epoch} | total time: {total_training_time / 60:.2f}m{eta_str}"
        )
        if step % 100 == 0:
            metrics.log(
                event="train",
                step=step,
                total_training_flops=flops_so_far,
                total_training_time=total_training_time,
                loss=debiased_smooth_loss,
                lrm=lrm,
                dt=dt,
                tok_per_sec=tok_per_sec,
                mfu=mfu,
                cropped=cropped,
            )

        # state update
        first_step_of_run = (step == 0) or (resuming and step == args.resume_from_step)
        step += 1

        # The garbage collector is overactive and, for some poorly understood reason, spends
        # ~500ms scanning for cycles quite frequently, so it is managed manually (as in nanochat).
        if first_step_of_run:
            gc.collect()  # manually collect a lot of garbage from the setup
            gc.freeze()  # exclude all the currently surviving objects from the GC
            gc.disable()
        elif step % 5000 == 0:
            gc.collect()  # just to be safe for very, very long runs

    print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
    print0(f"Total training time: {total_training_time / 60:.2f}m")
    if val_bpb is not None:
        print0(f"Minimum validation bpb: {min_val_bpb:.6f}")
    metrics.log(
        event="end", step=step, total_training_time=total_training_time, min_val_bpb=min_val_bpb
    )

    if is_ddp_initialized():
        dist.barrier()
    compute_cleanup()


if __name__ == "__main__":
    main()
