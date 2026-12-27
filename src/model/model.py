from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from src.model.common import COMPUTE_DTYPE
from src.model.flash_attention import flash_attn
from src.model.optim import MuonAdamW

SMEAR_CHANNELS = 24
VE_GATE_CHANNELS = 12


@dataclass
class ModelConfig:
    """The defaults are nanochat's d12 (see from_depth)."""

    d_model: int = 768
    vocab_size: int = 49152
    n_heads: int = 6
    n_layers: int = 12
    # equal to n_heads means no GQA (as nanochat); a divisor of n_heads gives grouped-query attention
    n_kv_heads: int = 6
    max_seq_len: int = 2048
    rope_theta: float = 100000.0
    # MLP: "relu2" (nanochat) with d_ff = 4 * d_model, or "swiglu" with d_ff = 8/3 * d_model
    # (2048 for d_model=768). Both have the same number of parameters.
    mlp: str = "relu2"
    d_ff: int = 3072
    # Sliding window attention pattern, tiled across layers. The final layer is always L.
    # L = long (full context), S = short (quarter of the context).
    # Examples: "L" = all full context, "SL" = alternating, "SSL" = two short then one long.
    window_pattern: str = "SSSL"

    @classmethod
    def from_depth(
        cls, depth: int, aspect_ratio: int = 64, head_dim: int = 128, **kwargs
    ) -> "ModelConfig":
        """nanochat's single dial: the depth fixes the width, the heads and the MLP size."""
        base_dim = depth * aspect_ratio
        d_model = ((base_dim + head_dim - 1) // head_dim) * head_dim  # up to a multiple of head_dim
        n_heads = d_model // head_dim
        return cls(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_heads,
            n_layers=depth,
            d_ff=4 * d_model,
            **kwargs,
        )

    def __post_init__(self):
        assert (self.d_model % self.n_heads) == 0, (
            "The number of heads must divide the dimension of the embeddings."
        )
        assert (self.n_heads % self.n_kv_heads) == 0, (
            "The number of KV heads must divide the number of heads."
        )
        assert ((self.d_model // self.n_heads) % 2) == 0, "The head dimension must be even."
        assert self.mlp in ("relu2", "swiglu"), 'mlp must be "relu2" or "swiglu".'
        assert self.d_model >= SMEAR_CHANNELS, f"d_model must be at least {SMEAR_CHANNELS}."


def has_ve(layer_idx: int, n_layer: int) -> bool:
    """Whether a layer has a value embedding (alternating layers, the last one always included)."""
    return layer_idx % 2 == (n_layer - 1) % 2


def norm(x: torch.Tensor) -> torch.Tensor:
    # RMSNorm without learnable parameters. Runs in the dtype of `x`.
    return F.rms_norm(x, (x.size(-1),))


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # Note: this rotates by -theta, the transpose of the textbook convention. Functionally
    # equivalent (only the relative q/k rotation matters).
    assert x.ndim == 4  # (B, T, H, D)
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]  # split the last dim into two halves
    y1 = x1 * cos + x2 * sin  # rotate pairs of dims
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)


class Linear(nn.Linear):
    """Linear that casts its weights to the input dtype in forward.

    Replaces autocast: master weights stay fp32 for optimizer precision,
    but matmuls run in the activation dtype (typically bf16).
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input, self.weight.to(dtype=input.dtype))


class SelfAttention(nn.Module):
    """Grouped-query attention (GQA) with RoPE, QK-norm and optional value embeddings.

    The attention runs through `flash_attn`, which uses FlashAttention 3 when available
    and falls back to `F.scaled_dot_product_attention` otherwise.
    """

    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads or self.n_heads
        self.head_dim = config.d_model // self.n_heads

        self.Wq = Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.Wk = Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.Wv = Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.Wo = Linear(self.n_heads * self.head_dim, config.d_model, bias=False)

        self.ve_gate = (
            Linear(VE_GATE_CHANNELS, self.n_kv_heads, bias=False)
            if has_ve(layer_idx, config.n_layers)
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        ve: torch.Tensor | None,
        cos_sin: tuple[torch.Tensor, torch.Tensor],
        window_size: tuple[int, int],
        kv_cache=None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        xq = self.Wq(x).view(bsz, seq_len, self.n_heads, self.head_dim)
        xk = self.Wk(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim)
        xv = self.Wv(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim)

        # Value residual (ResFormer): mix in a value embedding with an input-dependent gate per head
        if ve is not None and self.ve_gate is not None:
            ve = ve.view(bsz, seq_len, self.n_kv_heads, self.head_dim)
            # (B, T, n_kv_heads), range (0, 3)
            gate = 3 * torch.sigmoid(self.ve_gate(x[..., :VE_GATE_CHANNELS]))
            xv = xv + gate.unsqueeze(-1) * ve

        cos, sin = cos_sin
        xq, xk = apply_rotary_emb(xq, cos, sin), apply_rotary_emb(xk, cos, sin)
        xq, xk = norm(xq), norm(xk)  # QK norm
        # Sharper attention: QK-norm bounds the logits, so scale q and k (1.2 * 1.2 = 1.44 on q.k)
        xq = xq * 1.2
        xk = xk * 1.2

        if kv_cache is not None:
            # TODO: port the KV cache path after the first training run
            raise NotImplementedError("KV cache is not implemented yet.")

        # Training: causal attention with an optional sliding window, layout (B, T, H, D)
        y = flash_attn.flash_attn_func(xq, xk, xv, causal=True, window_size=window_size)

        # Re-assemble the heads and project back to the residual stream
        y = y.contiguous().view(bsz, seq_len, -1)
        return self.Wo(y)


class FeedForward(nn.Module):
    """relu^2 feed-forward (as nanochat): c_proj(relu(c_fc(x))^2)."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.c_fc = Linear(config.d_model, config.d_ff, bias=False)
        self.c_proj = Linear(config.d_ff, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = F.relu(x).square()
        return self.c_proj(x)


class SwiGLUFeedForward(nn.Module):
    """SwiGLU feed-forward: w2(silu(w1(x)) * w3(x)). Kept as an experiment against relu^2."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.w1 = Linear(config.d_model, config.d_ff, bias=False)
        self.w2 = Linear(config.d_ff, config.d_model, bias=False)
        self.w3 = Linear(config.d_model, config.d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.attention = SelfAttention(config, layer_idx)
        self.ff: FeedForward | SwiGLUFeedForward = (
            SwiGLUFeedForward(config) if config.mlp == "swiglu" else FeedForward(config)
        )

    def forward(
        self,
        x: torch.Tensor,
        ve: torch.Tensor | None,
        cos_sin: tuple[torch.Tensor, torch.Tensor],
        window_size: tuple[int, int],
        kv_cache=None,
    ) -> torch.Tensor:
        x = x + self.attention(norm(x), ve, cos_sin, window_size, kv_cache)
        x = x + self.ff(norm(x))
        return x


class Transformer(nn.Module):
    """The full model: embeddings, transformer blocks and the (untied) output head.

    __init__ only defines shapes: it is meant to run on the meta device (no data), and all the
    data is created in init_weights(). Build it like this:

        with torch.device("meta"):
            model = Transformer(config)
        model.to_empty(device=device)
        model.init_weights()
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        # Per-layer window sizes for the sliding window attention.
        # Each is a (left, right) tuple: (long_window, 0) for full context, (N, 0) for a sliding window.
        self.window_sizes = self._compute_window_sizes(config)

        # Per-layer learnable scalars (from nanochat).
        # resid_lambdas scales the residual stream before each layer (1.0 = neutral).
        # x0_lambdas blends the initial embedding back into each layer (0.0 = disabled).
        # All parameters are initialized in init_weights().
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layers))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layers))
        # Smear: mix the previous token's embedding into the current one
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        self.smear_gate = Linear(SMEAR_CHANNELS, 1, bias=False)
        # Backout: subtract the mid-layer residual before the final norm
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))

        # NOTE: vocab_size should be a multiple of 64 (tensor cores; the 8-GPU optimizer also needs
        # shape[0] divisible by the world size). The tokenizer already pads to 49,152.
        self.wte = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            [Block(config, layer_idx) for layer_idx in range(config.n_layers)]
        )
        self.lm_head = Linear(config.d_model, config.vocab_size, bias=False)

        # Value embeddings (from nanochat): one embedding table on alternating layers,
        # the last layer always included.
        head_dim = config.d_model // config.n_heads
        kv_dim = config.n_kv_heads * head_dim
        self.value_embeds = nn.ModuleDict(
            {
                str(i): nn.Embedding(config.vocab_size, kv_dim)
                for i in range(config.n_layers)
                if has_ve(i, config.n_layers)
            }
        )

        # Rotary embeddings are cheap in memory, so they are over-computed by 10x
        # and forward() asserts that the sequence never exceeds that length.
        # TODO: grow the cache dynamically
        self.rotary_seq_len = config.max_seq_len * 10
        cos, sin = self._precompute_rotary_embeddings(
            self.rotary_seq_len, head_dim, base=config.rope_theta
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        """Initialize the full model in one place (follows nanochat).

        wte (embedding):        normal, std=0.8
        lm_head:                normal, std=0.001
        for each block:
            attention.Wq/Wk/Wv: uniform, std=1/sqrt(d_model)
            attention.Wo:       zeros
            ff.c_fc:            uniform, std=0.4/sqrt(d_model)  (SwiGLU: w1 and w3)
            ff.c_proj:          zeros                           (SwiGLU: w2)
        """
        # Embedding and unembedding
        nn.init.normal_(self.wte.weight, mean=0.0, std=0.8)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)

        # Uniform with bound sqrt(3) * std has the same std as a normal (and avoids outliers)
        d_model = self.config.d_model
        s = 3**0.5 * d_model**-0.5
        for module in self.layers:
            block = cast(Block, module)
            nn.init.uniform_(block.attention.Wq.weight, -s, s)
            nn.init.uniform_(block.attention.Wk.weight, -s, s)
            nn.init.uniform_(block.attention.Wv.weight, -s, s)
            nn.init.zeros_(block.attention.Wo.weight)  # projections into the residual stream
            ff = block.ff
            if isinstance(ff, SwiGLUFeedForward):
                nn.init.uniform_(ff.w1.weight, -s * 0.4, s * 0.4)
                nn.init.uniform_(ff.w3.weight, -s * 0.4, s * 0.4)
                nn.init.zeros_(ff.w2.weight)
            else:
                nn.init.uniform_(ff.c_fc.weight, -s * 0.4, s * 0.4)  # 0.4x scale, as nanochat
                nn.init.zeros_(ff.c_proj.weight)

        # Per-layer scalars: stronger residual and more input embedding in early layers
        n_layers = self.config.n_layers
        for i in range(n_layers):
            self.resid_lambdas[i] = 1.15 - (0.10 * i / max(n_layers - 1, 1))
            self.x0_lambdas[i] = 0.20 - (0.15 * i / max(n_layers - 1, 1))

        # Smear and backout
        nn.init.zeros_(self.smear_lambda)
        nn.init.constant_(self.backout_lambda, 0.2)
        nn.init.uniform_(self.smear_gate.weight, 0.0, 0.02)

        # Value embeddings (like Wv) and their gates (small positive: slightly above neutral)
        for ve in self.value_embeds.values():
            nn.init.uniform_(cast(nn.Embedding, ve).weight, -s, s)
        for module in self.layers:
            block = cast(Block, module)
            if block.attention.ve_gate is not None:
                nn.init.uniform_(block.attention.ve_gate.weight, 0.0, 0.02)

        # Rotary embeddings: __init__ may have run on the meta device, so compute them for real here
        head_dim = d_model // self.config.n_heads
        cos, sin = self._precompute_rotary_embeddings(
            self.rotary_seq_len, head_dim, base=self.config.rope_theta
        )
        self.cos, self.sin = cos, sin

        # Cast the embeddings to COMPUTE_DTYPE: the optimizer tolerates reduced precision there
        # and it saves memory. fp16 is the exception: GradScaler cannot unscale fp16 gradients.
        if COMPUTE_DTYPE != torch.float16:
            self.wte.to(dtype=COMPUTE_DTYPE)
            for ve in self.value_embeds.values():
                ve.to(dtype=COMPUTE_DTYPE)

    def get_device(self) -> torch.device:
        return self.wte.weight.device

    def estimate_flops(self) -> int:
        """Estimated FLOPs per token for the model (forward + backward).

        Each matmul weight parameter contributes 2 FLOPs (multiply, accumulate) in forward and
        twice that in backward, so 2 + 4 = 6. On top of that, 12 * h * q * effective_seq_len
        accounts for the q @ k matmuls inside the attention, where h is the number of query
        heads and q the head dimension. With sliding windows, effective_seq_len varies per layer
        (capped by the window size).

        Ref: https://arxiv.org/abs/2204.02311 (PaLM). It is ~1% off the exact formulas of the
        Chinchilla paper, which also counts the embedding lookup and the softmax as FLOPs.
        """
        h = self.config.n_heads
        q = self.config.d_model // self.config.n_heads
        t = self.config.max_seq_len
        attn_flops = 0
        for window_size in self.window_sizes:
            window = window_size[0]  # (left, right) tuple, we use left
            effective_seq = t if window < 0 else min(window, t)
            attn_flops += 12 * h * q * effective_seq
        return 6 * self.num_matmul_params() + attn_flops

    def num_matmul_params(self) -> int:
        """Number of parameters that participate in matmuls with the token stream.

        Counted structurally: every matmul in this model goes through the Linear class, while
        the non-matmul parameters (embeddings = lookups, per-layer scalars) are nn.Embedding or
        raw Parameters.
        """
        return sum(m.weight.numel() for m in self.modules() if isinstance(m, Linear))

    def estimate_decode_flops(self, context_len: int) -> int:
        """Forward FLOPs to decode one token at a given context length.

        2 FLOPs per matmul parameter, plus the attention over min(context, window) per layer.
        """
        h = self.config.n_heads
        q = self.config.d_model // self.config.n_heads
        attn_flops = sum(4 * h * q * min(context_len, window) for window, _ in self.window_sizes)
        return 2 * self.num_matmul_params() + attn_flops

    def estimate_prefill_flops(self, num_tokens: int) -> int:
        """Forward FLOPs to prefill a prompt: causal, so token t attends to min(t, window)."""
        h = self.config.n_heads
        q = self.config.d_model // self.config.n_heads
        attn_flops = 0
        for window, _ in self.window_sizes:
            w = min(window, num_tokens)
            attended_tokens = w * (w + 1) // 2 + (num_tokens - w) * w  # ramp up to w, then flat
            attn_flops += 4 * h * q * attended_tokens
        return 2 * self.num_matmul_params() * num_tokens + attn_flops

    def kv_bytes_per_token(self) -> int:
        """Bytes to store one token of KV cache during inference, per row (all layers)."""
        head_dim = self.config.d_model // self.config.n_heads
        kv_dtype_bytes = COMPUTE_DTYPE.itemsize  # the KV cache is kept in the compute dtype
        return self.config.n_layers * 2 * self.config.n_kv_heads * head_dim * kv_dtype_bytes

    def kv_read_bytes(self, context_len: int) -> int:
        """Bytes of KV cache read by one decode step at a given context length, per row.

        Sliding window layers only attend to (and read) the last `window` tokens.
        """
        head_dim = self.config.d_model // self.config.n_heads
        kv_dtype_bytes = COMPUTE_DTYPE.itemsize
        total = 0
        for window, _ in self.window_sizes:
            total += (
                2 * self.config.n_kv_heads * head_dim * kv_dtype_bytes * min(context_len, window)
            )
        return total

    def num_scaling_params(self) -> dict[str, int]:
        """Parameter counts per group, for the scaling-law analysis.

        Kaplan et al. (https://arxiv.org/abs/2001.08361) excluded the embedding parameters and
        Chinchilla (https://arxiv.org/abs/2203.15556) included all of them, so each group is
        counted separately to allow trying the different conventions. The groups mirror the ones
        of setup_optimizer().
        """
        wte = sum(p.numel() for p in self.wte.parameters())
        value_embeds = sum(p.numel() for p in self.value_embeds.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        transformer_matrices = sum(p.numel() for p in self.layers.parameters())
        scalars = (
            self.resid_lambdas.numel()
            + self.x0_lambdas.numel()
            + self.smear_gate.weight.numel()
            + self.smear_lambda.numel()
            + self.backout_lambda.numel()
        )
        total = wte + value_embeds + lm_head + transformer_matrices + scalars
        assert total == sum(p.numel() for p in self.parameters()), "Parameter count mismatch"
        return {
            "wte": wte,
            "value_embeds": value_embeds,
            "lm_head": lm_head,
            "transformer_matrices": transformer_matrices,
            "scalars": scalars,
            "total": total,
        }

    def setup_optimizer(
        self,
        unembedding_lr=0.004,
        embedding_lr=0.2,
        matrix_lr=0.02,
        weight_decay=0.0,
        scalar_lr=0.5,
    ) -> MuonAdamW:
        """Muon for the 2D matrices of the blocks, AdamW for everything else (as nanochat)."""
        model_dim = self.config.d_model

        matrix_params = list(self.layers.parameters())
        value_embeds_params = list(self.value_embeds.parameters())
        embedding_params = list(self.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        smear_params = [self.smear_gate.weight, self.smear_lambda, self.backout_lambda]
        n_grouped = (
            len(matrix_params)
            + len(value_embeds_params)
            + len(embedding_params)
            + len(lm_head_params)
            + len(resid_params)
            + len(x0_params)
            + len(smear_params)
        )
        assert len(list(self.parameters())) == n_grouped, "Some parameters are not in any group."

        # Scale the LR of the AdamW parameters by 1/sqrt(d_model) (tuned for a 768 dim model)
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print(f"Scaling the AdamW LRs by 1/sqrt({model_dim}/768) = {dmodel_lr_scale:.6f}")

        param_groups = [
            {
                "kind": "adamw",
                "params": lm_head_params,
                "lr": unembedding_lr * dmodel_lr_scale,
                "betas": (0.8, 0.96),
                "eps": 1e-10,
                "weight_decay": 0.01,
            },
            {
                "kind": "adamw",
                "params": embedding_params,
                "lr": embedding_lr * dmodel_lr_scale,
                "betas": (0.8, 0.995),
                "eps": 1e-10,
                "weight_decay": 0.001,
            },
            {
                "kind": "adamw",
                "params": value_embeds_params,
                "lr": embedding_lr * dmodel_lr_scale * 0.5,
                "betas": (0.8, 0.995),
                "eps": 1e-10,
                "weight_decay": 0.01,
            },
            {
                "kind": "adamw",
                "params": resid_params,
                "lr": scalar_lr * 0.01,
                "betas": (0.8, 0.95),
                "eps": 1e-10,
                "weight_decay": 0.05,
            },
            {
                "kind": "adamw",
                "params": x0_params,
                "lr": scalar_lr,
                "betas": (0.96, 0.95),
                "eps": 1e-10,
                "weight_decay": 0.0,
            },  # higher beta1 for x0
            {
                "kind": "adamw",
                "params": smear_params,
                "lr": 0.2,
                "betas": (0.8, 0.95),
                "eps": 1e-10,
                "weight_decay": 0.0,
            },
        ]
        # Muon groups: all the params of a group must have the same shape (they are stacked)
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(
                {
                    "kind": "muon",
                    "params": group_params,
                    "lr": matrix_lr,
                    "momentum": 0.95,
                    "ns_steps": 5,
                    "beta2": 0.9,
                    "weight_decay": weight_decay,
                }
            )

        optimizer = MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def _compute_window_sizes(self, config: ModelConfig) -> list[tuple[int, int]]:
        """Per-layer (left, right) window sizes for the sliding window attention.

        - left: how many tokens before the current position to attend to
        - right: how many tokens after it (0 for causal)

        The pattern string is tiled across the layers and the final layer always gets L.
        """
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern), (
            f"Invalid window_pattern: {pattern}. Use only S and L."
        )
        long_window = config.max_seq_len
        short_window = -(-long_window // 4 // 128) * 128  # ceil to the FA3 tile size (2048 -> 512)
        char_to_window = {
            "L": (long_window, 0),
            "S": (short_window, 0),
        }
        window_sizes = []
        for layer_idx in range(config.n_layers):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        window_sizes[-1] = (long_window, 0)
        return window_sizes

    def _precompute_rotary_embeddings(
        self, seq_len: int, head_dim: int, base: float = 10000.0, device=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if device is None:
            device = self.wte.weight.device
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        # rotation frequencies at each (time, channel) pair
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.to(COMPUTE_DTYPE), sin.to(COMPUTE_DTYPE)
        # add batch and head dims for broadcasting: (1, T, 1, D/2)
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]
        return cos, sin

    def forward(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_cache=None,
        loss_reduction: str = "mean",
    ) -> torch.Tensor:
        _bsz, seq_len = tokens.shape
        assert seq_len <= self.cos.size(1), (
            f"Sequence length grew beyond the rotary embeddings cache: {seq_len} > {self.cos.size(1)}"
        )

        # With a KV cache, RoPE must be offset to the current position in the cache
        T0 = 0 if kv_cache is None else kv_cache.get_pos()
        cos_sin = self.cos[:, T0 : T0 + seq_len], self.sin[:, T0 : T0 + seq_len]

        x = self.wte(tokens)
        x = x.to(COMPUTE_DTYPE)
        x = norm(x)

        # Smear: mix the previous token's embedding into the current one
        if kv_cache is not None:
            # TODO: implement after the first training run
            raise NotImplementedError("KV cache is not implemented yet.")
        assert seq_len > 1, "Training needs seq_len > 1."
        gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(
            self.smear_gate(x[:, 1:, :SMEAR_CHANNELS])
        )
        x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)

        # Main trunk of the transformer
        x0 = x  # initial normalized embedding, blended back into every layer
        backout_layer = self.config.n_layers // 2
        x_backout = x
        for i, block in enumerate(self.layers):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = (
                self.value_embeds[str(i)](tokens).to(x.dtype)
                if str(i) in self.value_embeds
                else None
            )
            x = block(x, ve, cos_sin, self.window_sizes[i], kv_cache)
            if i == backout_layer:
                x_backout = x
        # Subtract the mid-layer residual to remove low-level features before the output head
        if x_backout is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_backout
        x = norm(x)
        softcap = 15  # smoothly cap the logits to the range [-softcap, softcap]
        logits = self.lm_head(x)
        logits = logits.float()  # fp32 for the loss
        logits = softcap * torch.tanh(logits / softcap)  # squash the logits

        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
                reduction=loss_reduction,
            )
            return loss
        return logits


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = ModelConfig(
        d_model=48,
        n_heads=6,
        n_kv_heads=3,
        n_layers=4,
        d_ff=128,
        vocab_size=50,
        max_seq_len=16,
    )
    with torch.device("meta"):
        model = Transformer(config)
    model.to_empty(device=device)
    model.init_weights()
    tokens = torch.randint(0, config.vocab_size, (2, 7), device=device)
    targets = torch.randint(0, config.vocab_size, (2, 7), device=device)

    logits = model(tokens)
    loss = model(tokens, targets)
    n = sum(p.numel() for p in model.parameters())
    print(f"device={device} compute_dtype={COMPUTE_DTYPE}")
    print(f"logits: {tuple(logits.shape)} loss: {loss.item():.3f} params: {n:,}")
