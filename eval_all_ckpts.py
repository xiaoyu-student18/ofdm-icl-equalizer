"""Multi-ckpt bit-sweep evaluation for ICCT 2026 paper Fig.3 + Tab.2 (PLAN_v3 §3.1 E1).

Loads all 5 trained ckpts (T0/T1/T2/T3/T_pre per PLAN_v3 §3.1) and runs bit_sweep_eval
on each against the same test data + LMMSE per-PRG and Genie MMSE baselines.

CKPT roles (PLAN_v3 §1.1 论证树):
  T0     : M7_axial_FM (axial, bit_aware ON, seed=0)        — main FM, Fig.3 line 1
  T3     : M7_axial_FM seed=1 (axial, bit_aware ON)         — Fig.3 ±1σ band with T0
  T1     : M7_axial_FM noPrompt (axial, bit token zeroed)   — Fig.3 line 2, SC-2 anchor
  T2     : size-matched specialized@b=4 (axial, d=128 l=6)  — Tab.2 row 4, SC-1 公平
  T_pre  : Zecchin-size specialized@b=4 (axial, d=64 l=4)   — Tab.2 row 3, SC-1 secondary

Output:
  - results_all_ckpts.pkl : full dict {ckpt_name: {b: (mean, std, ser_mean, ser_std)}}
                            + 'lmmse_per_prg', 'genie', metadata
  - Terminal summary table for sanity check

Run from repo root:
    python eval_all_ckpts.py
"""

import argparse
import pickle
import time
import numpy as np
import torch

from data_gen import generate_covariance_matrices
from testing import bit_sweep_eval
from ofdm_baselines import centralized_LMMSE_per_prg, genie_MMSE_ofdm


def chunked_bit_sweep_eval(model, args, Rs_te, bits, chunk_size):
    """Run bit_sweep_eval in chunks of size `chunk_size` to avoid CUDA grid_y
    overflow (T-005). Aggregates mean and std across chunks using pooled
    statistics:
      pooled_mean = (sum_i n_i · mean_i) / N
      pooled_var  = (sum_i n_i · var_i) / N
                  + (sum_i n_i · (mean_i - pooled_mean)^2) / N
    Assumes equal n_i across chunks (which holds when N_TE_SETUPS divides cleanly
    or up to a small remainder chunk).
    """
    n_total = len(Rs_te)
    chunks = [Rs_te[i:i + chunk_size] for i in range(0, n_total, chunk_size)]
    chunk_results = []
    for ci, chunk in enumerate(chunks):
        print(f"    chunk {ci + 1}/{len(chunks)} ({len(chunk)} setups) ...", end="", flush=True)
        t_ch = time.time()
        chunk_res = bit_sweep_eval(model, args, chunk, bits)
        print(f" done in {time.time() - t_ch:.1f}s")
        chunk_results.append((len(chunk), chunk_res))

    agg = {}
    for b in bits:
        ns = np.array([n for n, _ in chunk_results], dtype=np.float64)
        ms = np.array([res[b][0] for _, res in chunk_results])
        vs = np.array([res[b][1] ** 2 for _, res in chunk_results])
        N = ns.sum()
        pooled_mean = float((ns * ms).sum() / N)
        between_var = ((ns * (ms - pooled_mean) ** 2).sum() / N)
        within_var = (ns * vs).sum() / N
        pooled_std = float(np.sqrt(within_var + between_var))
        agg[b] = (pooled_mean, pooled_std, float('nan'), float('nan'))
    return agg


CKPT_DIR = "ofdm_ckpt/final"
CKPTS = [
    {
        "id": "T0",
        "name": "M7_axial_FM (seed=0, main)",
        "path": f"{CKPT_DIR}/M7_axial_FM_bits4_seed0_dsMin30_dsMax300_comb2_nsc64.pth",
        "bit_aware": True,
        "suppress_bit_token": False,
        "expected_d_in": 21,
    },
    {
        "id": "T3",
        "name": "M7_axial_FM (seed=1, for ±1σ band)",
        "path": f"{CKPT_DIR}/M7_axial_FM_bits4_seed1_dsMin30_dsMax300_comb2_nsc64.pth",
        "bit_aware": True,
        "suppress_bit_token": False,
        "expected_d_in": 21,
    },
    {
        "id": "T1",
        "name": "M7_axial_FM_noPrompt (suppress bit token)",
        "path": f"{CKPT_DIR}/M7_axial_FM_noPrompt_bits4_seed0_dsMin30_dsMax300_comb2_nsc64.pth",
        "bit_aware": True,
        "suppress_bit_token": True,
        "expected_d_in": 21,  # d_in still has 4 bit dims, just zeroed at runtime
    },
    {
        "id": "T2",
        "name": "size-matched specialized@b=4 (d=128 l=6)",
        "path": f"{CKPT_DIR}/M7_axial_spec_d128l6_bits4_seed0_dsMin30_dsMax300_comb2_nsc64.pth",
        "bit_aware": False,
        "suppress_bit_token": False,
        "expected_d_in": 17,
    },
    {
        "id": "T_pre",
        "name": "Zecchin-size specialized@b=4 (d=64 l=4)",
        "path": f"{CKPT_DIR}/M7_axial_bits4_seed0_dsMin30_dsMax300_comb2_nsc64.pth",
        "bit_aware": False,
        "suppress_bit_token": False,
        "expected_d_in": 17,
    },
]

N_TE_SETUPS = 1000      # paper Fig.3 final numbers (was 200 for sanity)
CHUNK_SIZE = 200        # split into 5×200 chunks to dodge CUDA grid_y 65535 limit
                        # (K_total · N_sc = chunk_size · K · N_sc = 200·4·64 = 51200 < 65535)
                        # see UPGRADE.md T-005/T-006
SEED_TEST = 2026
BITS = [1, 2, 3, 4, 5, 6, 7, 8]
DS_NS = 100.0
K_FIXED = 4


def _build_args(bit_aware=True, suppress_bit_token=False):
    """Build common eval args. bit_aware/suppress flags vary per ckpt."""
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
    ns.bits = 4
    qz_all = np.load('lloyd_codebooks.npz', allow_pickle=True)['arr_0']
    ns.quantization_levels = qz_all[3]  # b=4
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
    ns.variant_name = 'eval'
    ns.bit_aware = bit_aware
    ns.suppress_bit_token = suppress_bit_token
    ns.bit_encoding = 'sinusoidal'
    ns.bit_train_list = [1, 2, 4, 6, 8]
    ns.bit_train_set = '1,2,4,6,8'
    ns.bit_eval_set = '1,2,3,4,5,6,7,8'
    ns.bit_eval_list = BITS
    # Model dims are determined by ckpt itself; these are placeholders.
    ns.n_embd_axial = 128
    ns.axial_layers = 6
    ns.axial_heads = 4
    ns.conv_kernel = 8
    ns.ffn_ratio = 2
    return ns


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Test config: {N_TE_SETUPS} setups, K={K_FIXED} fixed, DS={DS_NS}ns, bits={BITS}, seed={SEED_TEST}")
    print()

    # ---- Generate test covariance set ONCE (shared across all ckpts + baselines) ----
    print("Generating shared test cov matrices ...")
    tmp_args = _build_args()
    Rs_te = generate_covariance_matrices(
        tmp_args.numofAP, tmp_args.numofUE_min, tmp_args.numofUE_max,
        tmp_args.numofAnt, N_TE_SETUPS, SEED_TEST
    )
    print(f"  {len(Rs_te)} test cov matrices, K={K_FIXED}")
    print()

    # ---- ICL bit_sweep_eval per ckpt ----
    all_icl_results = {}
    for ckpt in CKPTS:
        print("=" * 70)
        print(f"[{ckpt['id']}] {ckpt['name']}")
        print(f"  path: {ckpt['path']}")
        print(f"  bit_aware={ckpt['bit_aware']}, suppress_bit_token={ckpt['suppress_bit_token']}")
        try:
            model = torch.load(ckpt['path'], map_location=device, weights_only=False)
        except FileNotFoundError as e:
            print(f"  !! MISSING: {e}. Skipping.")
            continue
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        d_in = model.read_in.in_features
        print(f"  params: {n_params:,}  d_in: {d_in} (expected {ckpt['expected_d_in']})")
        if d_in != ckpt['expected_d_in']:
            print(f"  !! d_in mismatch! Expected {ckpt['expected_d_in']}, got {d_in}. Skipping.")
            continue

        args = _build_args(
            bit_aware=ckpt['bit_aware'],
            suppress_bit_token=ckpt['suppress_bit_token'],
        )
        t0 = time.time()
        icl_results = chunked_bit_sweep_eval(model, args, Rs_te, BITS, CHUNK_SIZE)
        elapsed = time.time() - t0
        all_icl_results[ckpt['id']] = {
            'name': ckpt['name'],
            'path': ckpt['path'],
            'bit_aware': ckpt['bit_aware'],
            'suppress_bit_token': ckpt['suppress_bit_token'],
            'n_params': n_params,
            'd_in': d_in,
            'results': icl_results,
        }
        print(f"  bit_sweep_eval done in {elapsed:.1f}s")
        for b in BITS:
            ood = " (OOD)" if b in (3, 5, 7) else ""
            print(f"    b={b}{ood}: MSE={icl_results[b][0]:.4f}  std={icl_results[b][1]:.4f}")
        print()

    # ---- LMMSE per-PRG baseline (一次, 跟 ckpt 无关) ----
    print("=" * 70)
    print("[Baseline] LMMSE per-PRG (median over tasks for outlier robustness)")
    lmmse_results = {}
    args = _build_args()
    for b in BITS:
        args.bits = b
        args.quantization_levels = args.quantization_levels_all[b - 1]
        t0 = time.time()
        per_task = centralized_LMMSE_per_prg(
            args, Rs_te, UNQUANTIZED=False, seed=2**32 - 1, return_per_task=True
        )
        median = float(np.median(per_task))
        mean = float(per_task.mean())
        p95 = float(np.percentile(per_task, 95))
        lmmse_results[b] = (median, mean, p95)
        print(f"  b={b}: median={median:.4f}  mean={mean:.4f}  p95={p95:.4f}  ({time.time() - t0:.1f}s)")
    print()

    # ---- Genie MMSE (oracle, 一次) ----
    print("=" * 70)
    print("[Baseline] Genie MMSE (oracle lower bound, median over tasks)")
    genie_results = {}
    args = _build_args()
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
    print()

    # ---- Combined summary table (paper-ready) ----
    print("=" * 100)
    header_ckpts = [c['id'] for c in CKPTS if c['id'] in all_icl_results]
    cols = ['bit', 'Genie', 'LMMSE'] + header_ckpts
    col_w = 11
    print("".join(f"{c:<{col_w}}" for c in cols))
    print("-" * (col_w * len(cols)))
    for b in BITS:
        row = [f"{b}{'*' if b in (3,5,7) else ''}"]
        row.append(f"{genie_results[b][0]:.4f}")
        row.append(f"{lmmse_results[b][0]:.4f}")
        for cid in header_ckpts:
            mse = all_icl_results[cid]['results'][b][0]
            row.append(f"{mse:.4f}")
        print("".join(f"{c:<{col_w}}" for c in row))
    print("=" * 100)
    print("  * = OOD bit (not in FM training set)")
    print()

    # ---- Sanity verdict ----
    print("=== Sanity verdict ===")
    for cid in header_ckpts:
        icl_curve = [all_icl_results[cid]['results'][b][0] for b in BITS]
        monotone = all(icl_curve[i] >= icl_curve[i + 1] for i in range(len(icl_curve) - 1))
        n_wins = sum(1 for b in BITS if all_icl_results[cid]['results'][b][0] < lmmse_results[b][0])
        all_above_genie = all(all_icl_results[cid]['results'][b][0] >= genie_results[b][0] * 0.5 for b in BITS)
        print(f"  [{cid}] monotone: {'YES' if monotone else 'NO'}  "
              f"| beats LMMSE: {n_wins}/{len(BITS)} bits  "
              f"| above ~Genie: {'YES' if all_above_genie else 'NO'}")
    print()

    # ---- Save for plotting ----
    output = {
        'ckpts': all_icl_results,
        'lmmse_per_prg': lmmse_results,
        'genie': genie_results,
        'bits': BITS,
        'n_te_setups': N_TE_SETUPS,
        'ds_ns': DS_NS,
        'seed_test': SEED_TEST,
        'k_fixed': K_FIXED,
    }
    out_path = "results_all_ckpts.pkl"
    with open(out_path, 'wb') as f:
        pickle.dump(output, f)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
