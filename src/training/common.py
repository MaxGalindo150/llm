"""Utilities shared by the training scripts.

Adapted from nanochat/common.py (MIT, see THIRD_PARTY_NOTICES.md).
"""

import json
import logging
import os
import time

import torch
import torch.distributed as dist

from src.model.common import get_dist_info

logger = logging.getLogger(__name__)


def print0(s="", **kwargs):
    if int(os.environ.get("RANK", "0")) == 0:
        print(s, **kwargs)


def is_ddp_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def autodetect_device_type():
    # prefer CUDA, then MPS, then the CPU
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def compute_init(device_type="cuda"):
    """Seeds, matmul precision and, under torchrun, the process group."""
    assert device_type in ["cuda", "mps", "cpu"], "Invalid device type"
    if device_type == "cuda":
        assert torch.cuda.is_available(), "PyTorch is not configured for CUDA"
    if device_type == "mps":
        assert torch.backends.mps.is_available(), "PyTorch is not configured for MPS"

    # Reproducibility: most of the code uses explicit rng objects. The only place where the global
    # rng may be used is the initialization of the weights.
    torch.manual_seed(42)
    if device_type == "cuda":
        torch.cuda.manual_seed(42)
        torch.set_float32_matmul_precision("high")  # TF32 instead of fp32 for the matmuls

    is_ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
    if is_ddp and device_type == "cuda":
        device = torch.device("cuda", ddp_local_rank)
        torch.cuda.set_device(device)  # make "cuda" default to this device
        dist.init_process_group(backend="nccl", device_id=device)
        dist.barrier()
    else:
        device = torch.device(device_type)
    if ddp_rank == 0:
        logger.info(f"Distributed world size: {ddp_world_size}")
    return is_ddp, ddp_rank, ddp_local_rank, ddp_world_size, device


def compute_cleanup():
    if is_ddp_initialized():
        dist.destroy_process_group()


class MetricsLog:
    """Appends one JSON line per event to a file (only on the master process)."""

    def __init__(self, path, enabled=True):
        self.path, self.enabled = path, enabled
        if enabled:
            os.makedirs(os.path.dirname(path), exist_ok=True)

    def log(self, **values):
        if self.enabled:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": round(time.time(), 1), **values}) + "\n")


# Peak bf16 FLOPS (dense) of some GPUs, to compute the MFU. Adapted from nanochat, which took it
# from torchtitan. More specific patterns come first.
_PEAK_FLOPS_TABLE = (
    (["h200", "nvl"], 836e12),
    (["h200", "pcie"], 836e12),
    (["h200"], 989e12),
    (["h100", "nvl"], 835e12),
    (["h100", "pcie"], 756e12),
    (["h100"], 989e12),
    (["a100"], 312e12),
    (["l40s"], 362e12),
    (["4090"], 165.2e12),
    (["3090"], 71e12),
    # not in nanochat: the sustained bf16 matmul throughput measured on this GPU (30.7 to 31.0
    # TFLOPs for 2048 to 8192 square matrices), which also matches the 4090 scaled by SMs
    (["4060"], 31e12),
)


def get_peak_flops(device_name: str) -> float:
    name = device_name.lower()
    for patterns, flops in _PEAK_FLOPS_TABLE:
        if all(p in name for p in patterns):
            return flops
    # unknown GPU: infinity, so the MFU shows as 0% rather than a wrong guess
    logger.warning(f"Peak flops undefined for: {device_name}, MFU will show as 0%")
    return float("inf")
