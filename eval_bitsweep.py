"""Bit-sweep evaluation for the trained bit-aware FM model (论文 Fig.3 主图数据源).

Loads a trained M7_axial_FM checkpoint and evaluates it on 8 bits (1..8) over
a held-out test set, plus runs LMMSE baselines on the same data for comparison.

What this produces (论文用):
- For each bit b in {1..8}:
    * ICL MSE on quantized data at bit b
    * LMMSE per-PRG (strong baseline) MSE on the same data
    * Genie MMSE (oracle lower bound) MSE on unquantized data
- Pickled results to `results_bitsweep.pkl` for plotting Fig.3

The OOD bits (3, 5, 7) are not in the training set {1,2,4,6,8} so they test
sinusoidal interpolation. Healthy result = monotone MSE decrease with bit.

Run from repo root:
    python eval_bitsweep.py
"""

import argparse
import pickle
import time
import numpy as np
import torch
from scipy.linalg import block_diag

from train import OFDM_axial_token_processing
from ofdm_data_gen import batch_data_gen_quantized_ofdm
from data_gen import generate_covariance_matrices
from testing import bit_sweep_eval
from ofdm_baselines import (
    centralized_LMMSE_per_prg,
    genie_MMSE_ofdm,
)


CKPT_PATH = "ofdm_ckpt/final/M7_axial_FM_bits4_seed0_dsMin30_dsMax300_comb2_nsc64.pth"
# Small n_te to fit on 4060 8GB. Increase to 1000 on A800 for paper-quality numbers.
N_TE_SETUPS = 200
SEED_TEST = 2026
BITS = [1, 2, 3, 4, 5, 6, 7, 8]
DS_NS = 100.0
# LMMSE baseline can only handle a fixed K (it does np.stack across tasks). For the
# main comparison we pin K=4 (hardest scenario, most pilot contamination, conservative).
K_FIXED = 4


def _build_args(bits=4):
    ns = argparse.Namespace()
    ns.numofAP = 4
    ns.numofAnt = 2
    ns.numofUE_min = 1
    ns.numofUE_max = 4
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
    ns.bits = bits
    qz_all = np.load('lloyd_codebooks.npz', allow_pickle=True)['arr_0']
    ns.quantization_levels = qz_all[bits - 1]
    ns.quantization_levels_all = tuple(qz_all[i] for i in range(8))
    ns.use_ofdm = True
    ns.n_sc = 64
    ns.comb_spacing = 2
    ns.bandwidth_hz = 1e7
    ns.delay_spread_ns = DS_NS
    ns.delay_spread_min_ns = DS_NS
    ns.delay_spread_max_ns = DS_NS
    ns.prg_size = 8
    ns.n_taps_max = 32
    ns.pe_type = 'learned'
    ns.mask_type = 'block_causal'
    ns.variant_name = 'M7_axial_FM'
    ns.bit_aware = True
    ns.bit_encoding = 'sinusoidal'
    ns.bit_train_list = [1, 2, 4, 6, 8]
    ns.bit_train_set = '1,2,4,6,8'
    ns.bit_eval_set = '1,2,3,4,5,6,7,8'
    ns.bit_eval_list = BITS
    ns.n_embd_axial = 128
    ns.axial_layers = 6
    ns.axial_heads = 4
    ns.conv_kernel = 8
    ns.ffn_ratio = 2
    return ns


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Loading ckpt: {CKPT_PATH}")
    model = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} params, read_in.in_features={model.read_in.in_features}")
    print(f"Test: {N_TE_SETUPS} setups, DS={DS_NS}ns, bits={BITS}, seed={SEED_TEST}")
    print()

    args = _build_args(bits=4)
    # Pin K=K_FIXED for both ICL and LMMSE comparison (LMMSE needs fixed K to np.stack).
    args.numofUE_min = K_FIXED
    args.numofUE_max = K_FIXED
    args.numofUE = K_FIXED

    # ---- Generate test covariance set ----
    Rs_te = generate_covariance_matrices(
        args.numofAP, args.numofUE_min, args.numofUE_max,
        args.numofAnt, N_TE_SETUPS, SEED_TEST
    )
    print(f"Generated {len(Rs_te)} test cov matrices, K={K_FIXED} fixed for ICL/LMMSE comparability")

    # ---- ICL bit sweep ----
    print("\n=== ICL bit_sweep_eval ===")
    t0 = time.time()
    icl_results = bit_sweep_eval(model, args, Rs_te, BITS)
    print(f"  done in {time.time() - t0:.1f}s")

    # ---- LMMSE per-PRG baseline (论文主对手) ----
    # Use per-task array + median to be robust to ill-conditioned matrix inversion
    # outliers (a handful of pathological cov realizations would otherwise blow up
    # the mean at high-bit / low-distortion regimes).
    print("\n=== LMMSE per-PRG baseline (robust = median over tasks) ===")
    lmmse_results = {}
    for b in BITS:
        args.bits = b
        args.quantization_levels = args.quantization_levels_all[b - 1]
        t0 = time.time()
        per_task = centralized_LMMSE_per_prg(
            args, Rs_te, UNQUANTIZED=False, seed=2**32 - 1, return_per_task=True
        )
        median = float(np.median(per_task))
        mean = float(per_task.mean())
        # 95th percentile for sense of outlier severity
        p95 = float(np.percentile(per_task, 95))
        lmmse_results[b] = (median, mean, p95)
        print(f"  b={b}: median={median:.4f}  mean={mean:.4f}  p95={p95:.4f}  ({time.time() - t0:.1f}s)")

    # ---- Genie MMSE (oracle lower bound) ----
    print("\n=== Genie MMSE (oracle, median over tasks) ===")
    genie_results = {}
    for b in BITS:
        args.bits = b
        args.quantization_levels = args.quantization_levels_all[b - 1]
        t0 = time.time()
        per_task = genie_MMSE_ofdm(
            args, Rs_te, UNQUANTIZED=False, seed=2**32 - 1, return_per_task=True
        )
        median = float(np.median(per_task))
        mean = float(per_task.mean())
        p95 = float(np.percentile(per_task, 95))
        genie_results[b] = (median, mean, p95)
        print(f"  b={b}: median={median:.4f}  mean={mean:.4f}  p95={p95:.4f}  ({time.time() - t0:.1f}s)")

    # ---- Combined report (median for baselines = paper number) ----
    print("\n" + "=" * 65)
    print(f"{'bit':<5}{'ICL':<12}{'LMMSE med':<12}{'Genie med':<12}{'ICL/LMMSE':<12}")
    print("=" * 65)
    for b in BITS:
        icl_mse = icl_results[b][0]
        lmmse_med = lmmse_results[b][0]
        genie_med = genie_results[b][0]
        speedup = lmmse_med / icl_mse if icl_mse > 0 else float('inf')
        ood = " (OOD)" if b in (3, 5, 7) else ""
        print(f"{b}{ood:<5}{icl_mse:<12.4f}{lmmse_med:<12.4f}{genie_med:<12.4f}{speedup:<12.1f}")
    print("=" * 65)

    # ---- Save for plotting ----
    output = {
        'bits': BITS,
        'icl': icl_results,
        'lmmse_per_prg': lmmse_results,
        'genie': genie_results,
        'ckpt_path': CKPT_PATH,
        'n_te_setups': N_TE_SETUPS,
        'ds_ns': DS_NS,
        'seed_test': SEED_TEST,
    }
    out_path = "results_bitsweep.pkl"
    with open(out_path, 'wb') as f:
        pickle.dump(output, f)
    print(f"\nSaved: {out_path}")

    # ---- Sanity check verdict ----
    print("\n=== Verdict ===")
    icl_curve = [icl_results[b][0] for b in BITS]
    monotone_icl = all(icl_curve[i] >= icl_curve[i + 1] for i in range(len(icl_curve) - 1))
    print(f"  ICL monotone (b=1 -> b=8 decreasing): {'YES' if monotone_icl else 'NO'}")

    lmmse_curve = [lmmse_results[b][0] for b in BITS]  # median
    monotone_lmmse = all(lmmse_curve[i] >= lmmse_curve[i + 1] for i in range(len(lmmse_curve) - 1))
    print(f"  LMMSE (median) monotone: {'YES' if monotone_lmmse else 'NO'}")

    n_wins = sum(1 for b in BITS if icl_results[b][0] < lmmse_results[b][0])
    print(f"  ICL beats LMMSE (median): {n_wins}/{len(BITS)} bits")

    all_above_genie = all(icl_results[b][0] >= genie_results[b][0] * 0.95 for b in BITS)
    print(f"  ICL >= Genie (physical lower bound): {'YES' if all_above_genie else 'NO (suspicious!)'}")


if __name__ == "__main__":
    main()
