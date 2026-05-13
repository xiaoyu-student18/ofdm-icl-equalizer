"""E2: Inference time + ckpt storage bench (PLAN_v3 §3.1 evaluation matrix).

Generates Tab.1 cost-comparison data:
  - 1 universal FM (T0, d=128 l=6) vs 8 specialized models at two sizes
    (same-size d=128 l=6 → Version A; Zecchin-size d=64 l=4 → Version B)
  - For each ckpt: GPU forward latency (timed via torch.cuda.Event) and
    ckpt file size (os.path.getsize)

Run from repo root:
    python bench_inference.py
"""

import argparse
import os
import time
import numpy as np
import torch

from data_gen import generate_covariance_matrices
from ofdm_data_gen import batch_data_gen_quantized_ofdm
from train import OFDM_axial_token_processing
from scipy.linalg import block_diag


CKPT_DIR = "ofdm_ckpt/final"
CKPTS = [
    ("T0 (universal FM, d=128 l=6, 1.7M)", f"{CKPT_DIR}/M7_axial_FM_bits4_seed0_dsMin30_dsMax300_comb2_nsc64.pth", True),
    ("T2 (size-matched specialized@b=4, d=128 l=6, 1.7M)", f"{CKPT_DIR}/M7_axial_spec_d128l6_bits4_seed0_dsMin30_dsMax300_comb2_nsc64.pth", False),
    ("T_pre (Zecchin-size specialized@b=4, d=64 l=4, 720K)", f"{CKPT_DIR}/M7_axial_bits4_seed0_dsMin30_dsMax300_comb2_nsc64.pth", False),
]

N_WARMUP = 20
N_TRIALS = 100
BATCH_SETUPS = 50   # tasks per forward (similar to typical eval batch)


def _build_args(bit_aware=True):
    ns = argparse.Namespace()
    ns.numofAP = 4
    ns.numofAnt = 2
    ns.numofUE_min = 4
    ns.numofUE_max = 4
    ns.numofUE = 4
    ns.dimPilotMatrix = 8
    ns.numofDataSymbols = 1
    ns.modulationDiversity = True
    ns.modulationScheme = '64QAM'
    ns.modulationAware = True
    ns.numberUEAware = False
    ns.large_scale_ICL = True
    ns.pilot_contamination = True
    ns.n_reuse = 0
    ns.noise_power_dB = -50
    ns.bits = 4
    qz_all = np.load('lloyd_codebooks.npz', allow_pickle=True)['arr_0']
    ns.quantization_levels = qz_all[3]
    ns.quantization_levels_all = tuple(qz_all[i] for i in range(8))
    ns.use_ofdm = True
    ns.n_sc = 64
    ns.comb_spacing = 2
    ns.bandwidth_hz = 1e7
    ns.delay_spread_ns = 100.0
    ns.delay_spread_min_ns = 100.0
    ns.delay_spread_max_ns = 100.0
    ns.prg_size = 8
    ns.n_taps_max = 32
    ns.bit_aware = bit_aware
    ns.suppress_bit_token = False
    ns.bit_encoding = 'sinusoidal'
    ns.bit_train_list = [1, 2, 4, 6, 8]
    return ns


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Bench: {N_WARMUP} warmup + {N_TRIALS} trials, batch={BATCH_SETUPS} setups (K=4 → {BATCH_SETUPS * 4} tasks)")

    # ---- Generate one batch of test data shared across all ckpts ----
    args = _build_args()
    Rs = generate_covariance_matrices(
        args.numofAP, args.numofUE_min, args.numofUE_max,
        args.numofAnt, BATCH_SETUPS, 2026
    )
    R_flat = [
        np.stack([block_diag(*[r[:, :, k, i] for k in range(r.shape[2])])
                  for i in range(r.shape[3])], axis=-1)
        for r in Rs
    ]
    ls_coeff = [np.stack([np.diag(r[:, :, i]) for i in range(r.shape[2])], axis=-1) for r in R_flat]
    L_flat = [
        np.stack([np.linalg.cholesky(r[:, :, i].astype(np.complex128) + 1e-12 * np.eye(r.shape[0]))
                  for i in range(r.shape[2])], axis=-1)
        for r in R_flat
    ]

    results = []
    for name, path, bit_aware in CKPTS:
        print("\n" + "=" * 70)
        print(name)
        print(f"  path: {path}")
        ckpt_size_bytes = os.path.getsize(path)
        ckpt_size_mb = ckpt_size_bytes / (1024 ** 2)
        print(f"  ckpt size: {ckpt_size_mb:.2f} MB ({ckpt_size_bytes:,} bytes)")

        model = torch.load(path, map_location=device, weights_only=False)
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        d_in = model.read_in.in_features
        print(f"  params: {n_params:,}, d_in: {d_in}")

        args = _build_args(bit_aware=bit_aware)
        X, Y, M, R, meta = batch_data_gen_quantized_ofdm(
            BATCH_SETUPS, args=args, seed_example=2 ** 32 - 1,
            cov_mats=Rs, L_mats=L_flat, ls_coeffs=ls_coeff,
            TESTING=True, SCALING=True, train_ds_random=False,
        )
        xs, ys = OFDM_axial_token_processing(X, Y, M, R, args, meta=meta)
        xs_t = torch.Tensor(xs).to(device)
        ys_t = torch.Tensor(ys).to(device)

        # Warmup (let cuDNN benchmark + cache kernel selection)
        with torch.no_grad():
            for _ in range(N_WARMUP):
                _ = model(ys_t, xs_t)
            torch.cuda.synchronize()

        # Timed trials
        times_ms = []
        with torch.no_grad():
            for _ in range(N_TRIALS):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                _ = model(ys_t, xs_t)
                end.record()
                torch.cuda.synchronize()
                times_ms.append(start.elapsed_time(end))
        times_ms = np.array(times_ms)
        mean_ms = float(times_ms.mean())
        std_ms = float(times_ms.std())
        median_ms = float(np.median(times_ms))
        per_task_us = mean_ms * 1000 / (BATCH_SETUPS * args.numofUE)
        print(f"  forward time (batch={BATCH_SETUPS} setups, K={args.numofUE} tasks each):")
        print(f"    mean: {mean_ms:.3f} ms  std: {std_ms:.3f} ms  median: {median_ms:.3f} ms")
        print(f"    per-task: ~{per_task_us:.1f} us")

        results.append({
            'name': name,
            'path': path,
            'n_params': n_params,
            'ckpt_mb': ckpt_size_mb,
            'mean_ms': mean_ms,
            'std_ms': std_ms,
            'median_ms': median_ms,
            'per_task_us': per_task_us,
        })

    # ---- Cost comparison table (Tab.1) ----
    print("\n" + "=" * 90)
    print("Tab.1 — Cost comparison (paper §4.3)")
    print("=" * 90)
    print(f"{'Method':<55}{'Params':<12}{'Ckpt MB':<10}{'Latency ms':<14}")
    print("-" * 90)

    t0 = results[0]
    t2 = results[1] if len(results) > 1 else None
    t_pre = results[2] if len(results) > 2 else None

    print(f"{t0['name']:<55}{t0['n_params']:<12,}{t0['ckpt_mb']:<10.2f}{t0['mean_ms']:<14.3f}")
    if t2:
        # Version A: 8 same-size specialized
        print("-" * 90)
        print("Version A — 8 specialized models, **same size** as FM (d=128 l=6):")
        print(f"  8 ckpts × ({t2['name'].split(',')[0]}):")
        print(f"    Total ckpts:    8")
        print(f"    Total storage:  {8 * t2['ckpt_mb']:.2f} MB ({t2['ckpt_mb']:.2f} × 8)")
        print(f"    Total training: ~96h GPU·h (8 × 12h, est. from T0 wall time)")
        print(f"    Latency:        same {t2['mean_ms']:.3f} ms per call (same architecture)")
        print()
        print(f"  FM advantage: 8× ckpts, 8× storage, 8× training cost reduction")
        print(f"                same latency (only 1 model needed at inference)")

    if t_pre:
        print("-" * 90)
        print("Version B — 8 specialized models, **Zecchin'24 size** (d=64 l=4):")
        print(f"  8 ckpts × ({t_pre['name'].split(',')[0]}):")
        print(f"    Total ckpts:    8")
        print(f"    Total storage:  {8 * t_pre['ckpt_mb']:.2f} MB ({t_pre['ckpt_mb']:.2f} × 8)")
        print(f"    Total training: ~40h GPU·h (8 × 5h, est. from T_pre wall time)")
        print(f"    Latency:        {t_pre['mean_ms']:.3f} ms per call (per smaller model)")
        # FM is larger so latency comparison is fair only with note
        latency_ratio = t0['mean_ms'] / t_pre['mean_ms']
        storage_ratio = (8 * t_pre['ckpt_mb']) / t0['ckpt_mb']
        print()
        print(f"  FM advantage: 8× ckpts, ~{storage_ratio:.1f}× storage, ~3× training cost reduction")
        print(f"  FM cost: {latency_ratio:.2f}× higher latency per call (FM is 2.4× larger)")
        print(f"  Net: still strongly favorable for deployment + OOD bit generalization")

    print("=" * 90)


if __name__ == "__main__":
    main()
