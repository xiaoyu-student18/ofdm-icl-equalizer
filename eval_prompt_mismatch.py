"""E3: Prompt-mismatch 8×8 matrix (PLAN_v3 §3.1 + §4.3 finding support).

Extends test_prompt_sensitivity.py to full 8×8 (true_b, prompt_b) grid:
for each (true_b, prompt_b), generate data quantized at true_b, swap the
bit-prompt feature to sinusoidal(prompt_b), forward and compute MSE.

If the explicit prompt actually drove inference, the diagonal (prompt_b ==
true_b) should be the lowest in each row. If the prompt is redundant (C3
finding), the row should be approximately flat — i.e. the model ignores the
swap and infers b from the quantized signal regardless.

Output:
  - prompt_mismatch_8x8.png : heatmap of MSE matrix
  - prompt_mismatch.txt     : numerical matrix + summary stats for Tab.2 row 5
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from train import sinusoidal_bit_embed, OFDM_axial_token_processing
from ofdm_data_gen import batch_data_gen_quantized_ofdm
from data_gen import generate_covariance_matrices
from scipy.linalg import block_diag


CKPT_PATH = "ofdm_ckpt/final/M7_axial_FM_bits4_seed0_dsMin30_dsMax300_comb2_nsc64.pth"
N_SETUPS = 200
SEED = 2026
BITS = list(range(1, 9))
DS_NS = 100.0


def _build_args(true_b=4):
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
    ns.bits = true_b
    qz_all = np.load('lloyd_codebooks.npz', allow_pickle=True)['arr_0']
    ns.quantization_levels = qz_all[true_b - 1]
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
    ns.bit_aware = True
    ns.suppress_bit_token = False
    ns.bit_encoding = 'sinusoidal'
    ns.bit_train_list = [true_b]
    return ns


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Loading T0 ckpt: {CKPT_PATH}")
    model = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.eval()
    assert model.read_in.in_features == 21, "expected bit-aware ckpt (d_in=21)"

    # Generate cov + L + ls once
    args = _build_args(true_b=4)
    Rs = generate_covariance_matrices(
        args.numofAP, args.numofUE_min, args.numofUE_max,
        args.numofAnt, N_SETUPS, SEED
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

    # 8×8 MSE matrix, chunked to 100 setups (CUDA grid_y)
    CHUNK_SIZE = 100
    n_chunks = (N_SETUPS + CHUNK_SIZE - 1) // CHUNK_SIZE
    mse_matrix = np.zeros((len(BITS), len(BITS)))

    for ti, true_b in enumerate(BITS):
        args = _build_args(true_b=true_b)
        # Generate quantized data once per true_b
        all_chunks_mse = {pb: [] for pb in BITS}
        for ci in range(n_chunks):
            chunk_slice = slice(ci * CHUNK_SIZE, (ci + 1) * CHUNK_SIZE)
            chunk_Rs = Rs[chunk_slice]
            chunk_L = L_flat[chunk_slice]
            chunk_ls = ls_coeff[chunk_slice]

            X, Y, M, R, meta = batch_data_gen_quantized_ofdm(
                len(chunk_Rs), args=args, seed_example=2 ** 32 - 1,
                cov_mats=chunk_Rs, L_mats=chunk_L, ls_coeffs=chunk_ls,
                TESTING=True, SCALING=True, train_ds_random=False,
            )
            xs_np, ys_np = OFDM_axial_token_processing(X, Y, M, R, args, meta=meta)
            K_total = xs_np.shape[0]
            xs = torch.from_numpy(xs_np).float().to(device)
            ys_orig = torch.from_numpy(ys_np).float().to(device)

            # For each prompt_b in {1..8}, swap last 4 dims and forward
            for prompt_b in BITS:
                emb = torch.from_numpy(
                    sinusoidal_bit_embed(np.full(K_total, prompt_b))
                ).float().to(device)
                ys_swap = ys_orig.clone()
                ys_swap[:, :, -4:] = emb[:, None, :]
                with torch.no_grad():
                    out = model(ys_swap, xs)
                err = out[:, :, -1, :] - xs[:, :, -1, :]
                sq = (err ** 2).sum(dim=-1)  # (K_total, n_sc)
                all_chunks_mse[prompt_b].append(sq.cpu().numpy())

        for pi, prompt_b in enumerate(BITS):
            arr = np.concatenate([a.ravel() for a in all_chunks_mse[prompt_b]])
            mse_matrix[ti, pi] = float(arr.mean())

        diag_mse = mse_matrix[ti, ti]
        row_min = mse_matrix[ti].min()
        row_max = mse_matrix[ti].max()
        print(f"true_b={true_b}: diag MSE={diag_mse:.4f}, row min={row_min:.4f}, "
              f"row max={row_max:.4f}, max/diag ratio={row_max / diag_mse:.3f}")

    # ---- Plot heatmap ----
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(mse_matrix, cmap='viridis', aspect='auto')
    ax.set_xticks(range(len(BITS)))
    ax.set_yticks(range(len(BITS)))
    ax.set_xticklabels(BITS)
    ax.set_yticklabels(BITS)
    ax.set_xlabel('Prompt bit (fed to model)', fontsize=12)
    ax.set_ylabel('True bit (actual quantization)', fontsize=12)
    ax.set_title('Prompt-mismatch MSE matrix (T0 axial FM)\nIf prompt mattered, diagonal should be lowest per row', fontsize=11)
    # Annotate cells
    for i in range(len(BITS)):
        for j in range(len(BITS)):
            ax.text(j, i, f"{mse_matrix[i, j]:.3f}", ha='center', va='center',
                    color='white' if mse_matrix[i, j] < mse_matrix.max() / 2 else 'black',
                    fontsize=8)
    fig.colorbar(im, ax=ax, label='MSE')
    plt.tight_layout()
    plt.savefig('prompt_mismatch_8x8.png', dpi=150)
    print("\nSaved: prompt_mismatch_8x8.png")

    # ---- Numerical summary ----
    diag = np.diag(mse_matrix)
    row_max = mse_matrix.max(axis=1)
    row_max_over_diag = row_max / np.maximum(diag, 1e-10)
    overall_max_ratio = row_max_over_diag.max()
    max_mse_overall = mse_matrix.max()

    with open('prompt_mismatch.txt', 'w') as f:
        f.write("§4.3 finding evidence #3: prompt-mismatch 8×8 MSE matrix\n")
        f.write("=" * 70 + "\n\n")
        f.write("Rows = true_b (data quantization), Cols = prompt_b (fed to model)\n\n")
        header = "true_b\\prompt " + " ".join(f"b={b:<7}" for b in BITS) + "  diag    max/diag\n"
        f.write(header)
        f.write("-" * 70 + "\n")
        for i, tb in enumerate(BITS):
            row_str = f"b={tb:<3}        "
            for j in range(len(BITS)):
                row_str += f"{mse_matrix[i, j]:.4f}  "
            row_str += f"  {diag[i]:.4f}  {row_max_over_diag[i]:.3f}\n"
            f.write(row_str)
        f.write("\n")
        f.write(f"Worst row max/diag ratio: {overall_max_ratio:.3f}\n")
        f.write(f"Overall max MSE: {max_mse_overall:.4f}\n\n")
        f.write("Interpretation:\n")
        f.write("- If prompt mattered, diagonal (matching b) should be strictly lowest per row.\n")
        f.write(f"- Worst-case row max/diag = {overall_max_ratio:.3f}× — value near 1.0 means\n")
        f.write("  prompt mismatch has minimal effect; model ignores the swap and infers b\n")
        f.write("  from the quantized signal alone.\n")
        f.write("- This complements the T1 ≈ T0 finding: both suppressing the prompt (T1) and\n")
        f.write("  feeding wrong prompt (this experiment) leave performance unchanged.\n\n")
        f.write(f"Tab.2 row 5 'worst prompt-mismatch':\n")
        f.write(f"  max MSE: {max_mse_overall:.4f}, max/diag: {overall_max_ratio:.3f}×\n")

    print(f"Saved: prompt_mismatch.txt")
    print(f"\nSummary: worst row max/diag = {overall_max_ratio:.3f}× (value near 1.0 → prompt redundant)")


if __name__ == "__main__":
    main()
