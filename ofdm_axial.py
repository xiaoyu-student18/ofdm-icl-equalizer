"""OFDM-Axial Transformer (OFDM-AT) for cell-free MIMO ICL equalization.

Architecture (per layer, pre-norm + residual):
    1. TimeAxisCausalAttn       — [B, N_sc, T_tok, D] → causal attn along T_tok
                                  (per-SC ICL learning; same role as flat-fading GPT-2)
    2. FreqAxisDepthwiseConv    — depthwise Conv1d(kernel=PRG) along N_sc; physically
                                  motivated by short delay spread → adjacent SC corr
    3. FreqAxisBidirAttn        — bidir attn along N_sc (long-range freq correlation)
    4. FFN                       — D → ratio*D → D

Task token (4 large-scale CSI vectors per UE) is injected via **FiLM**, not by
concatenation into the sequence dimension. Rationale: with N_sc=64 SCs and
T_tok=18, a flat sequence would push task tokens far from every data slot
(~1150 tokens away). FiLM modulates every (sc, t) embedding directly:

    embed = embed * (1 + gamma) + beta,   (gamma, beta) = MLP(task_tokens)

The last linear of the FiLM MLP is zero-initialized so γ=β=0 at training
start → identity behavior. M10 ablation = freeze γ=β=0 (no FiLM).

Token sequence per SC (T_tok=18 = 2·(T_p+1) for T_p=8, n_data=1):
    [y_p0, x_p0, y_p1, x_p1, ..., y_pT, x_pT, y_d, x_d]
Model predicts x AT y positions (matches original ICL convention, see
models.py::TransformerModel_LS._combine). Read out via pred[:, :, 0::2, :].

References:
    - Plan §D3 (smooth-kindling-shell.md)
    - Original ICL backbone: models.py::TransformerModel_LS
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Positional encodings
# ---------------------------------------------------------------------------

class TimePositionalEncoding(nn.Module):
    """Learned absolute embedding along the time/token axis (length T_tok)."""

    def __init__(self, t_tok: int, d: int):
        super().__init__()
        self.t_tok = t_tok
        self.embed = nn.Embedding(t_tok, d)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)

    def forward(self) -> torch.Tensor:
        idx = torch.arange(self.t_tok, device=self.embed.weight.device)
        return self.embed(idx)  # (T_tok, D)


class FrequencyPositionalEncoding(nn.Module):
    """Learned absolute embedding along the subcarrier axis (length N_sc)."""

    def __init__(self, n_sc: int, d: int):
        super().__init__()
        self.n_sc = n_sc
        self.embed = nn.Embedding(n_sc, d)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)

    def forward(self) -> torch.Tensor:
        idx = torch.arange(self.n_sc, device=self.embed.weight.device)
        return self.embed(idx)  # (N_sc, D)


# ---------------------------------------------------------------------------
# Axial attention block — generic (axis ∈ {time, freq}, causal toggle)
# ---------------------------------------------------------------------------

class AxialAttn(nn.Module):
    """Self-attention along one axis of a 4D [B, N_sc, T, D] tensor.

    axis='time'  → reshape to (B·N_sc, T, D), attend along T
    axis='freq'  → reshape to (B·T, N_sc, D), attend along N_sc

    causal=True  → upper-triangular mask (future tokens blocked)
    """

    def __init__(self, d: int, n_head: int, axis: str = "time", causal: bool = True,
                 dropout: float = 0.0):
        super().__init__()
        assert axis in ("time", "freq"), f"unknown axis {axis}"
        assert d % n_head == 0, f"d={d} must be divisible by n_head={n_head}"
        self.axis = axis
        self.causal = causal
        self.attn = nn.MultiheadAttention(d, n_head, dropout=dropout, batch_first=True)
        # We cache the mask by length to avoid rebuilding every forward.
        self._cached_mask: torch.Tensor | None = None
        self._cached_len: int = -1

    def _get_causal_mask(self, length: int, device: torch.device) -> torch.Tensor | None:
        if not self.causal:
            return None
        if self._cached_mask is None or self._cached_len != length \
                or self._cached_mask.device != device:
            mask = torch.triu(
                torch.ones(length, length, device=device, dtype=torch.bool),
                diagonal=1,
            )
            self._cached_mask = mask
            self._cached_len = length
        return self._cached_mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N_sc, T, D)
        B, S, T, D = x.shape
        if self.axis == "time":
            x_flat = x.reshape(B * S, T, D)
            length = T
        else:  # freq
            x_flat = x.permute(0, 2, 1, 3).reshape(B * T, S, D)
            length = S
        mask = self._get_causal_mask(length, x.device)
        out, _ = self.attn(x_flat, x_flat, x_flat, attn_mask=mask, need_weights=False)
        if self.axis == "time":
            return out.reshape(B, S, T, D)
        return out.reshape(B, T, S, D).permute(0, 2, 1, 3)


# ---------------------------------------------------------------------------
# Frequency-axis depthwise conv (PRG-aligned local smoothing)
# ---------------------------------------------------------------------------

class FreqAxisDepthwiseConv(nn.Module):
    """Depthwise Conv1d along N_sc with PRG-aligned kernel.

    Input/output: (B, N_sc, T, D). Conv1d operates per-(B·T) row, treating D as
    channels and N_sc as length, with `groups=D` (depthwise). A 1×1 pointwise
    linear follows for channel mixing.

    Even kernels (k=8) produce output length N_sc + 1 with padding=k//2; we
    crop the leading element to keep size.
    """

    def __init__(self, d: int, kernel_size: int = 8):
        super().__init__()
        assert kernel_size >= 1
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(d, d, kernel_size=kernel_size,
                              padding=kernel_size // 2, groups=d)
        self.pointwise = nn.Linear(d, d)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, T, D = x.shape
        # Reshape to (B·T, D, N_sc) so Conv1d treats D=channels, N_sc=length.
        x_perm = x.permute(0, 2, 3, 1).reshape(B * T, D, S)
        h = self.conv(x_perm)
        # Even kernel + padding=k//2 → output size N_sc + 1; crop the leading
        # element so output is exactly N_sc (keeps centred receptive field).
        if h.size(-1) != S:
            extra = h.size(-1) - S
            h = h[:, :, extra:]  # crop leading
        h = self.act(h)
        h = h.permute(0, 2, 1)               # (B·T, N_sc, D)
        h = self.pointwise(h)
        return h.reshape(B, T, S, D).permute(0, 2, 1, 3)  # back to (B, N_sc, T, D)


# ---------------------------------------------------------------------------
# Axial block: time-attn + freq-conv (optional) + freq-attn + FFN
# ---------------------------------------------------------------------------

class OFDMAxialBlock(nn.Module):
    """One OFDM-axial block (pre-norm + residual).

    mask_type:
        'block_causal' → time causal + freq bidir (default; matches plan D3)
        'causal'       → time causal + freq causal (M9a ablation)
        'bidir'        → time bidir  + freq bidir  (M9b ablation)
    """

    def __init__(self, d: int, n_head: int, mask_type: str = "block_causal",
                 conv_kernel: int = 8, ffn_ratio: int = 2, use_freq_conv: bool = True):
        super().__init__()
        assert mask_type in ("block_causal", "causal", "bidir"), f"bad mask_type {mask_type}"
        self.mask_type = mask_type
        self.use_freq_conv = use_freq_conv

        time_causal = mask_type in ("block_causal", "causal")
        freq_causal = mask_type == "causal"

        self.norm1 = nn.LayerNorm(d)
        self.time_attn = AxialAttn(d, n_head, axis="time", causal=time_causal)
        if use_freq_conv:
            self.norm2 = nn.LayerNorm(d)
            self.freq_conv = FreqAxisDepthwiseConv(d, kernel_size=conv_kernel)
        self.norm3 = nn.LayerNorm(d)
        self.freq_attn = AxialAttn(d, n_head, axis="freq", causal=freq_causal)
        self.norm4 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, ffn_ratio * d),
            nn.GELU(),
            nn.Linear(ffn_ratio * d, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.time_attn(self.norm1(x))
        if self.use_freq_conv:
            x = x + self.freq_conv(self.norm2(x))
        x = x + self.freq_attn(self.norm3(x))
        x = x + self.ffn(self.norm4(x))
        return x


# ---------------------------------------------------------------------------
# FiLM task-token projection (zero-init identity)
# ---------------------------------------------------------------------------

class FiLMTaskProj(nn.Module):
    """Project task tokens to (gamma, beta) for FiLM modulation.

    Input:  (B, n_task, d) — task tokens after read_in to model dim
    Output: gamma, beta — each (B, d). Modulation: x' = x*(1+gamma) + beta.

    The LAST linear is zero-initialized so γ=β=0 at start → identity. This
    matches the plan's "task_proj last layer zero-initialized" requirement and
    keeps training stable when the LS prior is uninformative.
    """

    def __init__(self, n_task: int, d_model: int):
        super().__init__()
        self.n_task = n_task
        self.d_model = d_model
        self.proj = nn.Sequential(
            nn.Linear(n_task * d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, 2 * d_model),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, task_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # task_tokens: (B, n_task, d)
        B = task_tokens.shape[0]
        flat = task_tokens.reshape(B, -1)
        gb = self.proj(flat)
        gamma, beta = gb.chunk(2, dim=-1)
        return gamma, beta


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class TransformerModel_OFDM_Axial(nn.Module):
    """OFDM-Axial Transformer (OFDM-AT) — main model for the ICCT paper.

    Forward signature mirrors TransformerModel_LS:
        forward(ys_batch, xs_batch) -> pred

    Inputs:
        ys_batch:  (B, n_task + N_sc · (T_p+1), D_y) — first n_task rows are
                   task tokens (LS-CSI per UE), padded to D_y; rest is the
                   per-SC y sequence (n_sc blocks of T_p+1 each, in row-major
                   order: [sc=0,t=0], [sc=0,t=1], ..., [sc=0,t=T_p],
                          [sc=1,t=0], ..., [sc=N_sc-1,t=T_p]).
        xs_batch:  (B, N_sc, T_p+1, 2) — real-imag of true x per SC per slot
                   (zeros at non-pilot SC pilot-phase slots; data at last slot).

    Output:
        pred:      (B, N_sc, T_p+1, 2) — predictions at y positions per SC.
                   The data slot is index -1 in the (T_p+1) axis.
    """

    def __init__(self, n_sc: int, t_p_plus_1: int, d: int, n_head: int,
                 n_layer: int, args, *, n_task: int = 4,
                 conv_kernel: int = 8, ffn_ratio: int = 2,
                 use_film: bool = True, use_freq_conv: bool = True,
                 mask_type: str = "block_causal"):
        super().__init__()
        self.n_sc = n_sc
        self.t_p_plus_1 = t_p_plus_1
        self.t_tok = 2 * t_p_plus_1
        self.d = d
        self.n_task = n_task
        self.use_film = use_film

        d_in = (args.numofAnt * args.numofAP * 2
                + int(args.modulationAware) + int(args.numberUEAware)
                + (4 if getattr(args, 'bit_aware', False) else 0))
        self.d_in = d_in

        self.read_in = nn.Linear(d_in, d)
        self.time_pe = TimePositionalEncoding(self.t_tok, d)
        self.freq_pe = FrequencyPositionalEncoding(n_sc, d)

        if use_film:
            self.task_proj = FiLMTaskProj(n_task=n_task, d_model=d)

        self.blocks = nn.ModuleList([
            OFDMAxialBlock(d, n_head, mask_type=mask_type,
                           conv_kernel=conv_kernel, ffn_ratio=ffn_ratio,
                           use_freq_conv=use_freq_conv)
            for _ in range(n_layer)
        ])
        self.read_out = nn.Linear(d, 2)
        self.name = (f"ofdm_axial_d{d}_l{n_layer}_h{n_head}"
                     f"_conv{conv_kernel if use_freq_conv else 0}"
                     f"_film{int(use_film)}_mask{mask_type}")

    @property
    def n_positions(self) -> int:
        # Tracked for ckpt-path compatibility with main.py; we use t_tok per SC.
        return self.t_tok

    def forward(self, ys_batch: torch.Tensor, xs_batch: torch.Tensor) -> torch.Tensor:
        B = ys_batch.shape[0]
        # Split task vs per-SC y.
        task_token = ys_batch[:, :self.n_task, :]                       # (B, n_task, D_y)
        y_seq = ys_batch[:, self.n_task:, :]                            # (B, n_sc·(T+1), D_y)
        D_y = y_seq.shape[-1]
        # Reshape per-SC y to grid.
        y_grid = y_seq.reshape(B, self.n_sc, self.t_p_plus_1, D_y)      # (B, N_sc, T+1, D_y)

        # Interleave y and x along token axis: (y_0, x_0, y_1, x_1, ..., y_T, x_T)
        # matches TransformerModel_LS._combine convention (y-first interleave).
        D_x = xs_batch.shape[-1]
        assert D_y >= D_x, (
            f"D_y={D_y} should be >= D_x={D_x} for zero-padding x to y's dim"
        )
        xs_padded = F.pad(xs_batch.to(ys_batch.dtype), (0, D_y - D_x))   # (B, N_sc, T+1, D_y)
        zs = torch.stack((y_grid, xs_padded), dim=3)                    # (B, N_sc, T+1, 2, D_y)
        zs = zs.reshape(B, self.n_sc, self.t_tok, D_y)                  # (B, N_sc, t_tok, D_y)

        # Read-in.
        embed = self.read_in(zs.to(torch.float32))                      # (B, N_sc, t_tok, d)

        # Positional encodings (additive, broadcast).
        embed = embed + self.time_pe().view(1, 1, self.t_tok, self.d)
        embed = embed + self.freq_pe().view(1, self.n_sc, 1, self.d)

        # FiLM injection.
        if self.use_film:
            task_d = self.read_in(task_token.to(torch.float32))         # (B, n_task, d)
            gamma, beta = self.task_proj(task_d)                        # each (B, d)
            embed = embed * (1.0 + gamma.view(B, 1, 1, self.d)) \
                          + beta.view(B, 1, 1, self.d)

        # Axial stack.
        for blk in self.blocks:
            embed = blk(embed)

        # Read out at y positions: 0, 2, ..., 2T (the t_tok//2 = T+1 y slots).
        out = self.read_out(embed)                                      # (B, N_sc, t_tok, 2)
        pred_at_y = out[:, :, 0::2, :]                                  # (B, N_sc, T+1, 2)
        return pred_at_y


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_ofdm_axial_model(args) -> TransformerModel_OFDM_Axial:
    """Build the OFDM-AT model from a parameters.py args namespace."""
    t_p_plus_1 = int(args.dimPilotMatrix) + int(args.numofDataSymbols)
    use_film = (str(getattr(args, "variant_name", "M7_axial")).upper()
                not in ("M10", "M10_NO_FILM"))
    use_freq_conv = (str(getattr(args, "variant_name", "M7_axial")).upper()
                     not in ("M8A", "M8A_NO_FREQ_CONV"))
    mask_type = str(getattr(args, "mask_type", "block_causal"))
    return TransformerModel_OFDM_Axial(
        n_sc=int(args.n_sc),
        t_p_plus_1=t_p_plus_1,
        d=int(getattr(args, "n_embd_axial", 96)),
        n_head=int(getattr(args, "axial_heads", 4)),
        n_layer=int(getattr(args, "axial_layers", 4)),
        args=args,
        n_task=int(args.numofUE_max),
        conv_kernel=int(getattr(args, "conv_kernel", args.prg_size)),
        ffn_ratio=int(getattr(args, "ffn_ratio", 2)),
        use_film=use_film,
        use_freq_conv=use_freq_conv,
        mask_type=mask_type,
    )
