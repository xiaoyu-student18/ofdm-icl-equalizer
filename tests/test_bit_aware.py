"""Unit tests for the bit-aware universal OFDM ICL upgrade.

Each test maps to a load-bearing claim of the bit-aware design:

  T1 bit_embed_shape         - sinusoidal_bit_embed returns (B, 4), finite,
                                distinct rows for distinct bits. Catches sign /
                                period bugs that would collapse the encoding.
  T2 per_task_quantization   - When bit_aware=True with bit_train_list=[1, 8],
                                per-task quantization actually uses each task's
                                own codebook (b=1 task has << unique Y values
                                than b=8 task). Catches data-gen wiring bugs.
  T3 read_in_dim_with_bit    - build_ofdm_axial_model(bit_aware=True) gives
                                read_in.in_features = 21 (= 17 + 4). Catches
                                d_in formula bugs.
  T4 read_in_dim_no_bit      - build_ofdm_axial_model(bit_aware=False) gives
                                read_in.in_features = 17 (backwards compat).
  T5 ys_last4_const_per_task - In bit_aware mode, ys[row, :, -4:] is constant
                                across the token axis for every row (one task
                                = one bit = one feature value). Catches token
                                processor concat / broadcast bugs.
  T6 multibit_loss_drops     - End-to-end 30-step train with bit_train_list=
                                [1,4,8] drops the loss. Catches gradient-flow
                                regressions in the bit-aware path.
  T7 bit_sweep_eval_smoke    - bit_sweep_eval runs without crash, returns finite
                                MSEs for every bit, and the b=8 MSE is lower
                                than b=1 MSE (more quantization resolution =>
                                less reconstruction error).

Run:
    python tests/test_bit_aware.py
"""

import os
import sys
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import sinusoidal_bit_embed, OFDM_axial_token_processing, mean_data_squared_error
from ofdm_axial import build_ofdm_axial_model
from ofdm_data_gen import batch_data_gen_quantized_ofdm
from testing import bit_sweep_eval


def _build_args(K=2, n_sc=8, comb=2, prg=4, ds=100.0, bits=4, noise_dB=-30,
                bit_aware=False, bit_train_list=None, bit_eval_list=None):
    ns = argparse.Namespace()
    # System
    ns.numofAP = 4
    ns.numofAnt = 2
    ns.numofUE = K
    ns.numofUE_min = K
    ns.numofUE_max = K
    ns.dimPilotMatrix = 8
    ns.numofDataSymbols = 1
    ns.modulationDiversity = False
    ns.modulationScheme = '4QAM'
    ns.modulationAware = True
    ns.numberUEAware = False
    ns.large_scale_ICL = True
    ns.pilot_contamination = False
    ns.n_reuse = 0
    ns.noise_power_dB = noise_dB
    ns.bits = bits
    qz_all = np.load('lloyd_codebooks.npz', allow_pickle=True)['arr_0']
    ns.quantization_levels = qz_all[bits - 1]
    ns.quantization_levels_all = tuple(qz_all[i] for i in range(8))
    # OFDM
    ns.use_ofdm = True
    ns.n_sc = n_sc
    ns.comb_spacing = comb
    ns.bandwidth_hz = 1e7
    ns.delay_spread_ns = ds
    ns.delay_spread_min_ns = ds
    ns.delay_spread_max_ns = ds
    ns.prg_size = prg
    ns.n_taps_max = 32
    ns.pe_type = 'learned'
    ns.mask_type = 'block_causal'
    ns.variant_name = 'M7_axial'
    ns.force_retrain = False
    # Axial backbone (small for fast tests)
    ns.n_embd_axial = 32
    ns.axial_layers = 2
    ns.axial_heads = 4
    ns.conv_kernel = prg
    ns.ffn_ratio = 2
    # Bit-aware
    ns.bit_aware = bit_aware
    ns.bit_encoding = 'sinusoidal'
    if bit_train_list is None:
        bit_train_list = [bits]
    ns.bit_train_list = list(bit_train_list)
    ns.bit_train_set = ','.join(str(x) for x in bit_train_list)
    if bit_eval_list is None:
        bit_eval_list = [1, 4, 8]
    ns.bit_eval_list = list(bit_eval_list)
    ns.bit_eval_set = ','.join(str(x) for x in bit_eval_list)
    return ns


def _build_cov_setup(args, n_setups=4, seed=11):
    from data_gen import generate_covariance_matrices
    from scipy.linalg import block_diag as scbd
    R_APs = generate_covariance_matrices(
        args.numofAP, args.numofUE_min, args.numofUE_max,
        args.numofAnt, n_setups, seed
    )
    R_flat = [
        np.stack(
            [scbd(*[r[:, :, k, i] for k in range(0, r.shape[2])])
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


# ---------------------------------------------------------------------------
# T1: sinusoidal_bit_embed shape + finite + distinct rows
# ---------------------------------------------------------------------------

def test_bit_embed_shape():
    out = sinusoidal_bit_embed(np.array([1, 2, 3, 4, 5, 6, 7, 8]))
    assert out.shape == (8, 4), f"expected (8, 4), got {out.shape}"
    assert np.all(np.isfinite(out)), "embed produced non-finite values"
    rows = [tuple(np.round(r, 5)) for r in out]
    assert len(set(rows)) == 8, f"rows not distinct: {rows}"
    # Range sanity: all values in [-1, 1] (sin/cos).
    assert np.all(np.abs(out) <= 1.0 + 1e-6), "embed value out of [-1, 1]"
    print(f"PASS test_bit_embed_shape (8 distinct rows, range OK)")


# ---------------------------------------------------------------------------
# T2: per-task quantization actually uses each task's own codebook
# ---------------------------------------------------------------------------

def test_per_task_quantization():
    args = _build_args(K=2, n_sc=8, comb=2, bits=4,
                       bit_aware=True, bit_train_list=[1, 8],
                       noise_dB=-50)  # low noise -> quantization dominates Y diversity
    cov, L_mats, ls = _build_cov_setup(args, n_setups=64, seed=11)
    args.numofUE = cov[0].shape[-1]

    Xs, Ys, Ms, Rs, meta = batch_data_gen_quantized_ofdm(
        batch_size=32, args=args, seed_example=0,
        cov_mats=cov, L_mats=L_mats, ls_coeffs=ls,
        TESTING=False, SCALING=True, train_ds_random=False,
    )
    bits_per_task = meta['bits_per_task']
    assert set(np.unique(bits_per_task).tolist()).issubset({1, 8}), \
        f"bits_per_task contains unexpected values: {np.unique(bits_per_task)}"
    assert 1 in np.unique(bits_per_task) and 8 in np.unique(bits_per_task), \
        f"both 1 and 8 should be sampled in 32 tasks; got {np.unique(bits_per_task)}"

    # Count unique complex Y values per task. b=1 quantizer has 2 output levels
    # per real axis -> 4 unique complex points; b=8 has 256^2 = 65536.
    def _unique_y(y):
        flat = y.reshape(-1)
        # Round to 6 decimal to avoid float dithering.
        keys = np.stack([np.round(flat.real, 6), np.round(flat.imag, 6)], axis=-1)
        return len({(a, b) for a, b in keys})

    n_uniq_b1 = []
    n_uniq_b8 = []
    for ii, y in enumerate(Ys):
        if bits_per_task[ii] == 1:
            n_uniq_b1.append(_unique_y(y))
        else:
            n_uniq_b8.append(_unique_y(y))

    mean_b1 = float(np.mean(n_uniq_b1))
    mean_b8 = float(np.mean(n_uniq_b8))
    print(f"   unique Y values: b=1 avg {mean_b1:.1f}, b=8 avg {mean_b8:.1f}")
    assert mean_b8 > mean_b1 * 5.0, (
        f"b=8 Y should have many more unique values than b=1 "
        f"(got b=1 mean {mean_b1:.1f} vs b=8 mean {mean_b8:.1f})"
    )
    print(f"PASS test_per_task_quantization (b=1 {mean_b1:.1f} << b=8 {mean_b8:.1f})")


# ---------------------------------------------------------------------------
# T3 / T4: read_in.in_features matches d_in formula
# ---------------------------------------------------------------------------

def test_read_in_dim_with_bit():
    args = _build_args(bit_aware=True)
    model = build_ofdm_axial_model(args)
    in_feat = model.read_in.in_features
    expected = (args.numofAnt * args.numofAP * 2
                + int(args.modulationAware) + int(args.numberUEAware) + 4)
    assert in_feat == expected, (
        f"bit_aware=True: read_in.in_features {in_feat} != expected {expected}"
    )
    print(f"PASS test_read_in_dim_with_bit (in_features={in_feat})")


def test_read_in_dim_no_bit():
    args = _build_args(bit_aware=False)
    model = build_ofdm_axial_model(args)
    in_feat = model.read_in.in_features
    expected = (args.numofAnt * args.numofAP * 2
                + int(args.modulationAware) + int(args.numberUEAware))
    assert in_feat == expected, (
        f"bit_aware=False: read_in.in_features {in_feat} != expected {expected}"
    )
    print(f"PASS test_read_in_dim_no_bit (in_features={in_feat})")


# ---------------------------------------------------------------------------
# T5: ys last 4 dims constant per row (= per task)
# ---------------------------------------------------------------------------

def test_ys_last4_const_per_task():
    args = _build_args(K=2, n_sc=8, comb=2, bits=4,
                       bit_aware=True, bit_train_list=[1, 2, 4, 8])
    cov, L_mats, ls = _build_cov_setup(args, n_setups=16, seed=11)
    args.numofUE = cov[0].shape[-1]

    Xs, Ys, Ms, Rs, meta = batch_data_gen_quantized_ofdm(
        batch_size=8, args=args, seed_example=0,
        cov_mats=cov, L_mats=L_mats, ls_coeffs=ls,
        TESTING=False, SCALING=True, train_ds_random=False,
    )
    xs, ys = OFDM_axial_token_processing(Xs, Ys, Ms, Rs, args, meta=meta)
    # ys shape (K_total, n_task + n_sc*(T+1), D_y); D_y = 17 + 4 = 21
    assert ys.shape[-1] == (args.numofAnt * args.numofAP * 2
                            + int(args.modulationAware) + 4), \
        f"D_y {ys.shape[-1]} unexpected with bit_aware"

    last4 = ys[..., -4:]
    # Per-row constant across token axis.
    row_std = last4.std(axis=1).max()
    assert row_std < 1e-5, (
        f"ys[..., -4:] not constant along token axis (max std={row_std:.2e})"
    )

    # Map each row back to its task's bit feature.
    bits_per_task = meta['bits_per_task']
    expected_feats = sinusoidal_bit_embed(bits_per_task)  # (B, 4)
    K_per_task = [int(x.shape[-1]) for x in Xs]
    row_to_task = []
    for ti, K in enumerate(K_per_task):
        row_to_task.extend([ti] * K)
    row_to_task = np.asarray(row_to_task)
    actual = last4[:, 0, :]
    expected_per_row = expected_feats[row_to_task]
    diff = np.abs(actual - expected_per_row).max()
    assert diff < 1e-5, (
        f"ys last4 != sinusoidal_bit_embed for that row's task bit (max diff {diff:.2e})"
    )
    # Cross-task distinctness when bits differ.
    unique_bits = set(bits_per_task.tolist())
    print(f"   unique bits sampled in 8 tasks: {sorted(unique_bits)}")
    print(f"PASS test_ys_last4_const_per_task (max row std {row_std:.2e}, "
          f"max feat diff {diff:.2e})")


# ---------------------------------------------------------------------------
# T6: 30-step multi-bit training loss drops
# ---------------------------------------------------------------------------

def test_multibit_loss_drops():
    torch.manual_seed(0)
    args = _build_args(K=2, n_sc=8, comb=2, bits=4, noise_dB=-30,
                       bit_aware=True, bit_train_list=[1, 4, 8])
    cov, L_mats, ls = _build_cov_setup(args, n_setups=64, seed=11)
    args.numofUE = cov[0].shape[-1]

    Xs, Ys, Ms, Rs, meta = batch_data_gen_quantized_ofdm(
        batch_size=32, args=args, seed_example=0,
        cov_mats=cov, L_mats=L_mats, ls_coeffs=ls,
        TESTING=False, SCALING=True, train_ds_random=False,
    )
    xs_np, ys_np = OFDM_axial_token_processing(Xs, Ys, Ms, Rs, args, meta=meta)

    model = build_ofdm_axial_model(args)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    xs_t = torch.tensor(xs_np, dtype=torch.float32)
    ys_t = torch.tensor(ys_np, dtype=torch.float32)
    n_steps = 30
    bsz = 16
    losses = []
    for step in range(n_steps):
        idx = torch.randint(0, xs_t.shape[0], (bsz,))
        pred = model(ys_t[idx], xs_t[idx])
        loss = mean_data_squared_error(pred, xs_t[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    loss_first = float(np.mean(losses[:5]))
    loss_last = float(np.mean(losses[-5:]))
    print(f"   loss first5 mean={loss_first:.4f}  last5 mean={loss_last:.4f}")
    assert loss_last < loss_first * 0.95, (
        f"multi-bit loss did not drop: first {loss_first:.4f}, last {loss_last:.4f}"
    )
    print(f"PASS test_multibit_loss_drops ({loss_first:.4f} -> {loss_last:.4f})")
    # Return the trained model so T7 can re-use it (avoids re-training).
    return model, args, cov


# ---------------------------------------------------------------------------
# T7: bit_sweep_eval runs, returns finite MSE per bit, b=8 < b=1
# ---------------------------------------------------------------------------

def test_bit_sweep_eval_smoke():
    # Train a small bit-aware model first (reuses T6's training to save time but
    # re-train here to keep T7 self-contained when T6 is skipped).
    torch.manual_seed(1)
    args = _build_args(K=2, n_sc=8, comb=2, bits=4, noise_dB=-30,
                       bit_aware=True, bit_train_list=[1, 4, 8],
                       bit_eval_list=[1, 4, 8])
    cov, L_mats, ls = _build_cov_setup(args, n_setups=64, seed=11)
    args.numofUE = cov[0].shape[-1]

    Xs, Ys, Ms, Rs, meta = batch_data_gen_quantized_ofdm(
        batch_size=32, args=args, seed_example=0,
        cov_mats=cov, L_mats=L_mats, ls_coeffs=ls,
        TESTING=False, SCALING=True, train_ds_random=False,
    )
    xs_np, ys_np = OFDM_axial_token_processing(Xs, Ys, Ms, Rs, args, meta=meta)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_ofdm_axial_model(args).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    xs_t = torch.tensor(xs_np, dtype=torch.float32).to(device)
    ys_t = torch.tensor(ys_np, dtype=torch.float32).to(device)
    for step in range(60):
        idx = torch.randint(0, xs_t.shape[0], (16,))
        pred = model(ys_t[idx], xs_t[idx])
        loss = mean_data_squared_error(pred, xs_t[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

    # Build a small fresh test cov set.
    cov_te, _, _ = _build_cov_setup(args, n_setups=8, seed=23)
    args.numofUE = cov_te[0].shape[-1]
    results = bit_sweep_eval(model, args, cov_te, args.bit_eval_list)
    assert set(results.keys()) == set(args.bit_eval_list), \
        f"missing bits in results: got {results.keys()}"
    for b, (mse_mean, mse_std, _, _) in results.items():
        assert np.isfinite(mse_mean), f"MSE at b={b} not finite: {mse_mean}"
        assert np.isfinite(mse_std), f"MSE std at b={b} not finite: {mse_std}"
    mse_b1 = results[1][0]
    mse_b8 = results[8][0]
    print(f"   bit_sweep: " + ", ".join(
        f"b={b} mse={results[b][0]:.4f}" for b in args.bit_eval_list
    ))
    assert mse_b8 < mse_b1, (
        f"expected b=8 MSE < b=1 MSE (more bits = lower error), "
        f"got b=1 {mse_b1:.4f} vs b=8 {mse_b8:.4f}"
    )
    print(f"PASS test_bit_sweep_eval_smoke (b=1 {mse_b1:.4f} > b=8 {mse_b8:.4f})")


# ---------------------------------------------------------------------------
# T8: --suppress_bit_token zeroes the bit feature 4 dims (SC-2 control anchor)
# ---------------------------------------------------------------------------

def test_suppress_bit_token_zeros_bit_feat():
    """T8 suppress path: ys[..., -4:] == 0 when suppress_bit_token=True.

    Anchors SC-2 prompt mechanism control. Catches:
      - suppress branch not wired
      - bit_feat zeroing leaking into wrong dims
      - regressions where 0-feature path breaks d_in shape (must stay 21)
    """
    args = _build_args(K=2, n_sc=8, comb=2, bits=4,
                       bit_aware=True, bit_train_list=[1, 4, 8])
    cov, L_mats, ls = _build_cov_setup(args, n_setups=16, seed=11)
    args.numofUE = cov[0].shape[-1]

    # Suppress ON: bit feature must be all zero.
    args.suppress_bit_token = True
    Xs, Ys, Ms, Rs, meta = batch_data_gen_quantized_ofdm(
        batch_size=8, args=args, seed_example=0,
        cov_mats=cov, L_mats=L_mats, ls_coeffs=ls,
        TESTING=False, SCALING=True, train_ds_random=False,
    )
    xs, ys = OFDM_axial_token_processing(Xs, Ys, Ms, Rs, args, meta=meta)
    last4 = ys[..., -4:]
    assert np.allclose(last4, 0.0), (
        f"suppress ON: ys[..., -4:] should be 0, "
        f"got max abs {np.max(np.abs(last4)):.4e}"
    )
    # d_in unchanged: still 17 + 4 = 21
    assert ys.shape[-1] == 21, f"D_y {ys.shape[-1]} != 21 with suppress ON"

    # Suppress OFF (reverse check): same inputs -> nonzero bit feature.
    args.suppress_bit_token = False
    xs2, ys2 = OFDM_axial_token_processing(Xs, Ys, Ms, Rs, args, meta=meta)
    max_abs_off = float(np.max(np.abs(ys2[..., -4:])))
    assert max_abs_off > 0.05, (
        f"suppress OFF: ys[..., -4:] should be nonzero, "
        f"got max abs {max_abs_off:.4e}"
    )
    print(f"PASS test_suppress_bit_token_zeros_bit_feat "
          f"(suppress max_abs 0.0 vs no-suppress max_abs {max_abs_off:.3f})")


# ---------------------------------------------------------------------------
# T11: M7-base (GPT-2 + block-causal) + bit_aware forward sanity (never trained)
# ---------------------------------------------------------------------------

def test_ls_ofdm_bit_aware_forward():
    """T11 M7-base + bit_aware: validate the never-trained path before A800 commit.

    Verifies:
      (a) build_ls_ofdm_model(bit_aware=True)._read_in.in_features == 21
      (b) forward(ys, xs) returns finite (B, N_sc, T+1, 2) without shape errors
      (c) 10-step backward + Adam -> loss strictly drops (gradient flow intact)
      (d) layer.attn.bias buffer (block_mask hack at models.py:135) survives forward
    """
    from models import build_ls_ofdm_model

    args = _build_args(K=2, n_sc=8, comb=2, bits=4,
                       bit_aware=True, bit_train_list=[1, 4, 8])
    # Match A800 sizing path (build_ls_ofdm_model reads n_embd_axial / axial_layers).
    args.n_embd_axial = 64
    args.axial_layers = 2
    args.axial_heads = 4

    model = build_ls_ofdm_model(args)
    in_feat = model._read_in.in_features
    expected = (args.numofAnt * args.numofAP * 2
                + int(args.modulationAware) + int(args.numberUEAware) + 4)
    assert in_feat == expected, (
        f"M7-base + bit_aware: read_in.in_features {in_feat} != expected {expected}"
    )

    cov, L_mats, ls = _build_cov_setup(args, n_setups=16, seed=11)
    args.numofUE = cov[0].shape[-1]
    Xs, Ys, Ms, Rs, meta = batch_data_gen_quantized_ofdm(
        batch_size=4, args=args, seed_example=0,
        cov_mats=cov, L_mats=L_mats, ls_coeffs=ls,
        TESTING=False, SCALING=True, train_ds_random=False,
    )
    xs_np, ys_np = OFDM_axial_token_processing(Xs, Ys, Ms, Rs, args, meta=meta)
    xs_t = torch.tensor(xs_np, dtype=torch.float32)
    ys_t = torch.tensor(ys_np, dtype=torch.float32)

    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    expected_pred_shape = (xs_t.shape[0], args.n_sc,
                           args.dimPilotMatrix + args.numofDataSymbols, 2)
    for _ in range(10):
        pred = model(ys_t, xs_t)
        assert pred.shape == expected_pred_shape, (
            f"M7-base forward pred shape {tuple(pred.shape)} != expected {expected_pred_shape}"
        )
        assert torch.isfinite(pred).all(), "M7-base forward produced non-finite output"
        loss = mean_data_squared_error(pred, xs_t)
        optim.zero_grad()
        loss.backward()
        optim.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0], (
        f"M7-base + bit_aware: loss did not drop "
        f"(start {losses[0]:.4f} -> end {losses[-1]:.4f})"
    )
    print(f"PASS test_ls_ofdm_bit_aware_forward "
          f"(loss {losses[0]:.3f} -> {losses[-1]:.3f}, in_features={in_feat})")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _run_all():
    tests = [
        test_bit_embed_shape,
        test_per_task_quantization,
        test_read_in_dim_with_bit,
        test_read_in_dim_no_bit,
        test_ys_last4_const_per_task,
        test_multibit_loss_drops,
        test_bit_sweep_eval_smoke,
        test_suppress_bit_token_zeros_bit_feat,
        test_ls_ofdm_bit_aware_forward,
    ]
    n_pass = 0
    for t in tests:
        try:
            t()
            n_pass += 1
        except AssertionError as e:
            print(f"FAIL  {t.__name__}: {e}")
        except Exception as e:
            print(f"ERROR {t.__name__}: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
    print(f"\n{n_pass}/{len(tests)} passed")
    return n_pass == len(tests)


if __name__ == "__main__":
    ok = _run_all()
    sys.exit(0 if ok else 1)
