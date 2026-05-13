"""Prompt sensitivity diagnostic for the bit-aware FM model (M7_axial_FM).

Question we are answering: did the trained model actually learn to condition on
the 4-d sinusoidal bit prompt, or did it silently learn to ignore the prompt
and produce "average bit" behavior (which would make val=b=4 look great but
b=1 / b=8 fail at deployment)?

Method:
  1. Generate a fixed batch quantized at b=4 (the val configuration).
  2. Token-process to get the (xs, ys) inputs the model expects.
  3. Forward THREE times through the same model with the same data, but the
     last 4 dims of ys (the bit prompt) overwritten to be sinusoidal_bit_embed(1),
     sinusoidal_bit_embed(4), and sinusoidal_bit_embed(8) respectively.
  4. Compare the three outputs.

Interpretation:
  - If ||out_b1 - out_b8|| / ||out_b4|| > 5%, the model is genuinely using
    the bit prompt to switch internal behaviour (good).
  - If the ratio is < 1%, the model is ignoring the prompt (catastrophic for
    Fig. 3 main claim; need to retrain with stronger prompt conditioning).
  - As a sanity, the *data* was quantized at b=4, so MSE with the b=4 prompt
    should be lower than MSE with b=1 or b=8 prompts (model "trusts" matching
    bit info).

Run from repo root:
    python test_prompt_sensitivity.py
"""

import argparse
import numpy as np
import torch
from scipy.linalg import block_diag

from train import OFDM_axial_token_processing, sinusoidal_bit_embed
from ofdm_data_gen import batch_data_gen_quantized_ofdm
from data_gen import generate_covariance_matrices


CKPT_PATH = "ofdm_ckpt/final/M7_axial_FM_bits4_seed0_dsMin30_dsMax300_comb2_nsc64.pth"


def _build_args(test_bits=4):
    """Reconstruct the args namespace that matches production training of
    `M7_axial_FM` so the model gets compatible inputs."""
    ns = argparse.Namespace()
    # System (matches run_parallel_a800.sh production)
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
    ns.bits = test_bits
    qz_all = np.load('lloyd_codebooks.npz', allow_pickle=True)['arr_0']
    ns.quantization_levels = qz_all[test_bits - 1]
    ns.quantization_levels_all = tuple(qz_all[i] for i in range(8))
    # OFDM (matches production)
    ns.use_ofdm = True
    ns.n_sc = 64
    ns.comb_spacing = 2
    ns.bandwidth_hz = 1e7
    ns.delay_spread_ns = 100.0
    ns.delay_spread_min_ns = 30.0
    ns.delay_spread_max_ns = 300.0
    ns.prg_size = 8
    ns.n_taps_max = 32
    ns.pe_type = 'learned'
    ns.mask_type = 'block_causal'
    ns.variant_name = 'M7_axial_FM'
    # Bit-aware
    ns.bit_aware = True
    ns.bit_encoding = 'sinusoidal'
    ns.bit_train_list = [1, 2, 4, 6, 8]
    ns.bit_train_set = '1,2,4,6,8'
    # Axial backbone (matches production, doesn't matter for load but required)
    ns.n_embd_axial = 128
    ns.axial_layers = 6
    ns.axial_heads = 4
    ns.conv_kernel = 8
    ns.ffn_ratio = 2
    return ns


def _build_cov(args, n_setups=16, seed=2025):
    R_APs = generate_covariance_matrices(
        args.numofAP, args.numofUE_min, args.numofUE_max,
        args.numofAnt, n_setups, seed
    )
    R_flat = [
        np.stack(
            [block_diag(*[r[:, :, k, i] for k in range(0, r.shape[2])])
             for i in range(0, r.shape[3])],
            axis=-1
        )
        for r in R_APs
    ]
    ls_coeffs = [
        np.stack([np.diag(r[:, :, i]) for i in range(0, r.shape[2])], axis=-1)
        for r in R_flat
    ]
    L_mats = [
        np.stack(
            [np.linalg.cholesky(r[:, :, i].astype(np.complex128)
                                + 1e-12 * np.eye(r.shape[0]))
             for i in range(0, r.shape[2])],
            axis=-1
        )
        for r in R_flat
    ]
    return R_APs, L_mats, ls_coeffs


def _forward(model, ys, xs):
    model.eval()
    with torch.no_grad():
        return model(ys, xs)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Loading ckpt: {CKPT_PATH}")
    model = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} params, read_in.in_features = {model.read_in.in_features}")
    assert model.read_in.in_features == 21, \
        f"Expected bit-aware d_in=21, got {model.read_in.in_features}. " \
        f"This ckpt was NOT trained with --bit_aware."

    args = _build_args(test_bits=4)
    cov, L_mats, ls = _build_cov(args, n_setups=16, seed=2025)
    args.numofUE = cov[0].shape[-1]
    print(f"Test cov: {len(cov)} setups, K range {min(c.shape[-1] for c in cov)}-{max(c.shape[-1] for c in cov)}")

    # ---- Generate one batch quantized at b=4 (val configuration) ----
    Xs, Ys, Ms, Rs, meta = batch_data_gen_quantized_ofdm(
        batch_size=16, args=args, seed_example=42,
        cov_mats=cov, L_mats=L_mats, ls_coeffs=ls,
        TESTING=True, SCALING=True, train_ds_random=False,
    )
    print(f"Data: {len(Xs)} tasks, all quantized at b={args.bits}")
    print(f"meta['bits_per_task']: {meta['bits_per_task']}")

    xs_np, ys_np = OFDM_axial_token_processing(Xs, Ys, Ms, Rs, args, meta=meta)
    print(f"xs shape: {xs_np.shape}, ys shape: {ys_np.shape}")
    K_total = xs_np.shape[0]

    xs = torch.from_numpy(xs_np).float().to(device)
    ys_orig = torch.from_numpy(ys_np).float().to(device)

    # Sanity: ys[..., -4:] should currently be sinusoidal_bit_embed(4) broadcast
    expected_b4 = sinusoidal_bit_embed(np.full(K_total, 4))
    actual_b4 = ys_orig[:, 0, -4:].cpu().numpy()
    diff = float(np.max(np.abs(actual_b4 - expected_b4)))
    assert diff < 1e-5, f"Last 4 dims of ys don't match sinusoidal_bit_embed(4); diff={diff}"
    print(f"OK: ys[..., -4:] matches sinusoidal_bit_embed(b=4) (max diff {diff:.2e})")

    # ---- Forward 3x with different bit prompts on the SAME ys+xs ----
    emb_b1 = torch.from_numpy(sinusoidal_bit_embed(np.full(K_total, 1))).float().to(device)
    emb_b4 = torch.from_numpy(sinusoidal_bit_embed(np.full(K_total, 4))).float().to(device)
    emb_b8 = torch.from_numpy(sinusoidal_bit_embed(np.full(K_total, 8))).float().to(device)

    def _swap_bit(ys_tensor, emb):
        out = ys_tensor.clone()
        out[:, :, -4:] = emb[:, None, :]
        return out

    out_b1 = _forward(model, _swap_bit(ys_orig, emb_b1), xs)
    out_b4 = _forward(model, _swap_bit(ys_orig, emb_b4), xs)
    out_b8 = _forward(model, _swap_bit(ys_orig, emb_b8), xs)

    # ---- Diff stats ----
    out_mag = out_b4.abs().mean().item()
    diff_14 = (out_b1 - out_b4).abs().mean().item()
    diff_48 = (out_b4 - out_b8).abs().mean().item()
    diff_18 = (out_b1 - out_b8).abs().mean().item()

    print()
    print("====== Bit prompt sensitivity ======")
    print(f"Output magnitude (baseline at b=4 prompt): {out_mag:.4f}")
    print(f"|out_b1 - out_b4|.mean() = {diff_14:.5f}  ({100 * diff_14 / out_mag:.2f}% of out magnitude)")
    print(f"|out_b4 - out_b8|.mean() = {diff_48:.5f}  ({100 * diff_48 / out_mag:.2f}% of out magnitude)")
    print(f"|out_b1 - out_b8|.mean() = {diff_18:.5f}  ({100 * diff_18 / out_mag:.2f}% of out magnitude)")

    # ---- MSE on data slot vs truth: matching prompt should win ----
    target = xs[:, :, -1, :]
    mse_b1 = ((out_b1[:, :, -1, :] - target) ** 2).sum(-1).mean().item()
    mse_b4 = ((out_b4[:, :, -1, :] - target) ** 2).sum(-1).mean().item()
    mse_b8 = ((out_b8[:, :, -1, :] - target) ** 2).sum(-1).mean().item()

    print()
    print("====== MSE on data slot (data quantized at b=4) ======")
    print(f"  prompt=b=1: {mse_b1:.4f}   (model thinks bit is lower than actual)")
    print(f"  prompt=b=4: {mse_b4:.4f}   (prompt MATCHES actual quantization)")
    print(f"  prompt=b=8: {mse_b8:.4f}   (model thinks bit is higher than actual)")

    # ---- Verdict ----
    print()
    print("====== Verdict ======")
    rel = diff_18 / out_mag
    if rel > 0.05:
        print(f"  PASS: model strongly uses bit prompt (b=1 vs b=8 output differ by {100 * rel:.2f}%)")
    elif rel > 0.01:
        print(f"  WEAK: model marginally uses bit prompt ({100 * rel:.2f}%); training may need more epochs")
    else:
        print(f"  FAIL: model effectively IGNORES bit prompt ({100 * rel:.2f}%); retrain needed")

    if mse_b4 <= min(mse_b1, mse_b8) * 1.02:
        print(f"  PASS: b=4 prompt gives lowest MSE on b=4-quantized data (model handles prompt correctly)")
    elif mse_b4 <= min(mse_b1, mse_b8) * 1.10:
        print(f"  OK:   b=4 prompt MSE close to optimal but not strictly lowest")
    else:
        print(f"  WARN: matching-bit prompt is NOT the lowest MSE; counter to expectation")


if __name__ == "__main__":
    main()
