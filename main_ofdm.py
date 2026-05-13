"""OFDM training entry point: dispatches between M7-axial and M7-base.

Usage examples:
  # Local smoke test on 4060 (small config, ~5 min).
  python main_ofdm.py --variant_name M7_axial --epochs 50 --batch_size 64 \
      --n_tasks 256 --val_data_size 64 --n_sc 16 --numofUE_max 2 \
      --bits 4 --seed 0 --model_directory ./ofdm_ckpt_smoke

  # Production training on A800 (matches plan §D3).
  python main_ofdm.py --variant_name M7_axial --epochs 30000 --batch_size 1024 \
      --n_tasks 8192 --val_data_size 1000 --n_sc 64 --numofUE_max 4 \
      --bits 4 --seed 0 --model_directory ./ofdm_ckpt_prod

  # M7-base (disentanglement baseline) — same prompt, GPT-2 + 2D mask backbone.
  python main_ofdm.py --variant_name M7_base --epochs 30000 ...

Variant dispatch:
  - variant_name starting with "M7_axial" or "M8" or "M9" or "M10" → OFDM-AT (ofdm_axial.py)
    - M8a / M8b : axial with use_freq_conv=False or kernel sweep (set via args)
    - M9a / M9b : axial with mask_type='causal' / 'bidir' (set via args)
    - M10       : axial with use_film=False (handled inside build_ofdm_axial_model)
  - variant_name starting with "M7_base"   → GPT-2 + block-causal mask (models.py)
"""

import os
import sys
import argparse

import numpy as np
import torch

# NOTE: production batch_size MUST be ≤ 256 for OFDM-AT on A800.
# Why: AxialAttn reshapes [B, N_sc=64, T=18, D] → [B*N_sc, T, D] for time attn and
# [B, N_sc, T, D] → [B*T, N_sc, D] for freq attn.
#   batch=1024 + flash backend → B*N_sc = 65536 > CUDA grid_y limit 65535 → crash
#   batch=1024 + math  backend → materializes (B*T, H, N_sc, N_sc) = 1.13 GB per proc → 4-way OOM
#   batch=256  + flash backend → B*N_sc = 16384 (OK), B*T = 4608 (OK) → flash works
# Leave all SDPA backends enabled; torch picks flash automatically at batch=256.

from parameters import parameter_reading
from train import trainNetworkOFDM
from ofdm_axial import build_ofdm_axial_model
from models import build_ls_ofdm_model


def _set_seed(s: int):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _build_model(args):
    """Dispatch to the right model factory based on args.variant_name."""
    vn = str(args.variant_name).upper()
    if vn.startswith("M7_BASE"):
        print(f"[main_ofdm] building M7-base (GPT-2 + 2D block-causal mask)")
        return build_ls_ofdm_model(args)
    # Default: all M7-axial variants (M7_AXIAL, M8a/b, M9a/b, M10, ...)
    print(f"[main_ofdm] building OFDM-AT (variant_name={args.variant_name})")
    return build_ofdm_axial_model(args)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[main_ofdm] device = {device}")
    if torch.cuda.is_available():
        print(f"[main_ofdm] GPU = {torch.cuda.get_device_name(0)}, "
              f"mem free/total = "
              f"{torch.cuda.mem_get_info()[0] / 1e9:.1f}/"
              f"{torch.cuda.mem_get_info()[1] / 1e9:.1f} GB")

    args = parameter_reading()

    # Enforce OFDM mode regardless of CLI (the entry script's purpose).
    args.use_ofdm = True
    # Force LS-ICL on (we always use task tokens in OFDM mode).
    args.large_scale_ICL = True
    # Default ckpt directory if user didn't specify a custom one.
    if not hasattr(args, "model_directory") or not args.model_directory:
        args.model_directory = f"./OFDM_ICL_{args.variant_name}_n_layers_{args.axial_layers}"

    # Load Lloyd codebook(s).
    # Bit-aware universal model: load all 8 codebooks so the data generator can
    # pick a per-task codebook from args.bit_train_list. Single-bit specialized
    # path stays unchanged (one codebook for args.bits).
    all_codebooks = np.load("lloyd_codebooks.npz", allow_pickle=True)["arr_0"]
    args.quantization_levels = all_codebooks[int(args.bits) - 1]
    if getattr(args, "bit_aware", False):
        args.quantization_levels_all = tuple(all_codebooks[i] for i in range(8))
        args.bit_train_list = [int(x) for x in str(args.bit_train_set).split(',') if x.strip()]
        args.bit_eval_list = [int(x) for x in str(args.bit_eval_set).split(',') if x.strip()]
        print(f"[main_ofdm] bit_aware ON: bit_train_list={args.bit_train_list}, "
              f"bit_eval_list={args.bit_eval_list}")
        if getattr(args, "suppress_bit_token", False):
            print(f"[main_ofdm] suppress_bit_token ON: bit feature will be ZEROED "
                  f"in token processor (T1 noPrompt control)")

    _set_seed(int(args.seed))

    print(f"[main_ofdm] args summary:")
    for k in ("variant_name", "bits", "seed", "n_sc", "comb_spacing", "prg_size",
             "delay_spread_min_ns", "delay_spread_max_ns", "epochs", "batch_size",
             "n_tasks", "val_data_size", "learning_rate", "model_directory"):
        print(f"  {k:24s} = {getattr(args, k, '<missing>')}")

    model = _build_model(args).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[main_ofdm] model = {model.name}  ({n_params:,} params)")

    best_val = trainNetworkOFDM(model, args)
    print(f"[main_ofdm] FINISHED. best val MSE = {best_val:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
