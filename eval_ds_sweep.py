"""Fig.4 DS robustness sweep.

For each delay spread DS ∈ {30, 100, 300, 500} ns:
  - 30 ns: in-distribution (training range was 30..300)
  - 100 ns: same as Fig.3 anchor
  - 300 ns: upper edge of training range
  - 500 ns: OOD (1.67× outside training max)

Run bit_sweep_eval on universal FM at each DS, plus LMMSE per-PRG baseline.
Output: per-(DS, bit) MSE for both ICL and LMMSE → Fig.4 multi-curve plot.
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
from ofdm_baselines import centralized_LMMSE_per_prg

FM_CKPT = "ofdm_ckpt/final/M7_axial_FM_bits4_seed0_dsMin30_dsMax300_comb2_nsc64.pth"
N_TE = 200
SEED = 2026
K_FIXED = 4
# Dense DS sweep for Fig.5 (PLAN_v3 §3.1 E4): 7 points including OOD low (10ns) and OOD high (500ns)
DS_LIST = [10.0, 30.0, 50.0, 100.0, 200.0, 300.0, 500.0]
BITS = [1, 2, 3, 4, 5, 6, 7, 8]


def build_args(bits=4, ds_ns=100.0):
    ns = argparse.Namespace()
    ns.numofAP = 4
    ns.numofAnt = 2
    ns.numofUE_min = K_FIXED
    ns.numofUE_max = K_FIXED
    ns.numofUE = K_FIXED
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
    ns.delay_spread_ns = ds_ns
    ns.delay_spread_min_ns = ds_ns
    ns.delay_spread_max_ns = ds_ns
    ns.prg_size = 8
    ns.n_taps_max = 32
    ns.pe_type = 'learned'
    ns.mask_type = 'block_causal'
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
    model = torch.load(FM_CKPT, map_location=device, weights_only=False)
    model.eval()
    print(f"Loaded universal FM: {sum(p.numel() for p in model.parameters()):,} params")

    # Same test cov set across all DS values
    Rs = generate_covariance_matrices(4, K_FIXED, K_FIXED, 2, N_TE, SEED)
    print(f"Generated {N_TE} test covariance setups, K={K_FIXED}")

    all_results = {}
    for ds_ns in DS_LIST:
        ood_tag = "(OOD)" if ds_ns > 300 else "(in-dist)" if ds_ns >= 30 else "(below)"
        print(f"\n{'=' * 70}\nDS = {ds_ns} ns  {ood_tag}\n{'=' * 70}")
        args = build_args(bits=4, ds_ns=ds_ns)

        # --- ICL bit sweep ---
        t0 = time.time()
        icl_results = bit_sweep_eval(model, args, Rs, BITS)
        print(f"  ICL bit-sweep: {time.time() - t0:.1f}s")

        # --- LMMSE per-PRG baseline (median over tasks for robustness) ---
        lmmse_results = {}
        t0 = time.time()
        for b in BITS:
            args.bits = b
            args.quantization_levels = args.quantization_levels_all[b - 1]
            per_task = centralized_LMMSE_per_prg(
                args, Rs, UNQUANTIZED=False, seed=2**32 - 1, return_per_task=True
            )
            lmmse_results[b] = {
                'median': float(np.median(per_task)),
                'mean': float(per_task.mean()),
                'p95': float(np.percentile(per_task, 95)),
            }
        print(f"  LMMSE per-PRG: {time.time() - t0:.1f}s")

        # --- Report this DS ---
        print(f"\n  {'bit':<5}{'ICL':<12}{'LMMSE med':<12}{'ratio':<10}")
        for b in BITS:
            icl = icl_results[b][0]
            lm = lmmse_results[b]['median']
            print(f"  {b:<5}{icl:<12.4f}{lm:<12.4f}{lm/icl:<10.2f}")

        all_results[ds_ns] = {'icl': icl_results, 'lmmse': lmmse_results}

    # --- Save ---
    out = {
        'ds_list': DS_LIST,
        'bits': BITS,
        'results': all_results,
        'ckpt': FM_CKPT,
        'n_te': N_TE,
        'seed': SEED,
        'k': K_FIXED,
    }
    with open('results_ds_sweep.pkl', 'wb') as f:
        pickle.dump(out, f)
    print(f"\nSaved: results_ds_sweep.pkl")

    # --- Summary across DS ---
    print("\n" + "=" * 80)
    print("Summary: ICL MSE across DS (rows=DS, cols=bits)")
    print("=" * 80)
    hdr = "DS\\bit  " + "  ".join(f"{b:>7}" for b in BITS)
    print(hdr)
    for ds in DS_LIST:
        row = f"{ds:>6.0f}ns " + "  ".join(
            f"{all_results[ds]['icl'][b][0]:>7.4f}" for b in BITS
        )
        print(row)

    print("\nSummary: LMMSE per-PRG median MSE across DS")
    print(hdr)
    for ds in DS_LIST:
        row = f"{ds:>6.0f}ns " + "  ".join(
            f"{all_results[ds]['lmmse'][b]['median']:>7.4f}" for b in BITS
        )
        print(row)


if __name__ == "__main__":
    main()
