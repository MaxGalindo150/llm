import os

import torch

# The dtype used for compute (matmuls, activations). Master weights stay fp32 for optimizer precision.
# Linear layers cast their weights to this dtype in forward, replacing torch.amp.autocast.
# Override with CUSTOM_DTYPE env var: "bfloat16", "float16", "float32"
# Taken from nanochat :)
_DTYPE_MAP = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def _detect_compute_dtype():
    env = os.environ.get("CUSTOM_DTYPE")
    if env is not None:
        return _DTYPE_MAP[env], f"set via CUSTOM_DTYPE={env}"
    if torch.cuda.is_available():
        # bf16 requires SM 80+ (Ampere: A100, A10, etc.)
        # Older GPUs like V100 (SM 70) and T4 (SM 75) only have fp16 tensor cores
        capability = torch.cuda.get_device_capability()
        if capability >= (8, 0):
            return (
                torch.bfloat16,
                f"auto-detected: CUDA SM {capability[0]}{capability[1]} (bf16 supported)",
            )
        # fp16 training requires GradScaler (not yet implemented), so fall back to fp32.
        # Users can still force fp16 via CUSTOM_DTYPE=float16 if they know what they're doing.
        return (
            torch.float32,
            f"auto-detected: CUDA SM {capability[0]}{capability[1]} (pre-Ampere, bf16 not supported, using fp32)",
        )
    # Note: MPS on recent macOS also handles bf16 fine, opt in via CUSTOM_DTYPE=bfloat16
    return torch.float32, "auto-detected: no CUDA (CPU/MPS)"


COMPUTE_DTYPE, COMPUTE_DTYPE_REASON = _detect_compute_dtype()


def get_dist_info():
    """(is_ddp, rank, local_rank, world_size), from the variables that torchrun sets."""
    if all(k in os.environ for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE")):
        return (
            True,
            int(os.environ["RANK"]),
            int(os.environ["LOCAL_RANK"]),
            int(os.environ["WORLD_SIZE"]),
        )
    return False, 0, 0, 1
