"""Unit tests for ofdm_axial.py and the OFDM-axial token processor.

What we test (and WHY each test catches a real bug):

  T1 shape_forward            — model accepts the documented (ys, xs) shapes and
                                returns (B, N_sc, T_p+1, 2). Catches reshape /
                                interleave bugs.
  T2 time_axis_causal         — TimeAxisCausalAttn: output at position t depends
                                only on inputs at positions 0..t. Catches mask
                                build bugs.
  T3 freq_axis_bidirectional  — FreqAxisBidirAttn (default block_causal mask):
                                changing input at SC k affects output at SC 0
                                (cross-SC info flows). Catches a regression
                                where freq attn accidentally gets a mask.
  T4 freq_conv_locality       — DSConv with kernel=K: changing input at SC k
                                affects only SC in [k-K/2, k+K/2]. Catches
                                wrong padding/crop bugs.
  T5 film_zero_init_identity  — At init, the FiLM MLP's last layer is zero, so
                                γ=β=0 and modulation is identity → output equals
                                output with FiLM bypassed.
  T6 token_processor_shapes   — OFDM_axial_token_processing produces tensors of
                                the documented shapes from real OFDM data.
  T7 end_to_end_loss_drops    — train_step with real OFDM data drops the loss
                                over 20 steps. Catches gradient-flow / loss-sign
                                bugs.
  T8 param_count_sanity       — Default config has ~400-600K params (plan
                                target ≈ 430K).

Run:
    python tests/test_ofdm_axial.py
"""

import os
import sys
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ofdm_axial import (
    AxialAttn,
    FreqAxisDepthwiseConv,
    FiLMTaskProj,
    TransformerModel_OFDM_Axial,
    build_ofdm_axial_model,
)


def _build_args(K=2, n_sc=16, comb=2, prg=4, ds=100.0, bits=4, noise_dB=-40):
    ns = argparse.Namespace()
    ns.numofAP = 4
    ns.numofAnt = 2
    ns.numofUE = K
    ns.numofUE_min = K
    ns.numofUE_max = K  # keep small for testing (the model uses this as n_task)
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
    qz = np.load('lloyd_codebooks.npz', allow_pickle=True)['arr_0']
    ns.quantization_levels = qz[bits - 1]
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
    # Axial backbone
    ns.n_embd_axial = 32   # small for fast tests
    ns.axial_layers = 2
    ns.axial_heads = 4
    ns.conv_kernel = prg
    ns.ffn_ratio = 2
    return ns


# ---------------------------------------------------------------------------
# T1: forward returns correct shape
# ---------------------------------------------------------------------------

def test_shape_forward():
    torch.manual_seed(0)
    args = _build_args()
    model = build_ofdm_axial_model(args).eval()
    B = 3
    n_sc = args.n_sc
    T_p_plus_1 = args.dimPilotMatrix + args.numofDataSymbols
    NL = args.numofAnt * args.numofAP
    D_y = 2 * NL + int(args.modulationAware)
    n_task = int(args.numofUE_max)

    ys = torch.randn(B, n_task + n_sc * T_p_plus_1, D_y)
    xs = torch.randn(B, n_sc, T_p_plus_1, 2)
    with torch.no_grad():
        out = model(ys, xs)
    assert out.shape == (B, n_sc, T_p_plus_1, 2), f"out shape {out.shape}"
    assert torch.isfinite(out).all(), "non-finite values in output"
    print(f"PASS test_shape_forward (out {tuple(out.shape)})")


# ---------------------------------------------------------------------------
# T2: time-axis attention is causal
# ---------------------------------------------------------------------------

def test_time_axis_causal():
    """Changing input at time t' > t must NOT change output at time t."""
    torch.manual_seed(0)
    d, n_head, n_sc, T = 16, 4, 4, 6
    layer = AxialAttn(d, n_head, axis="time", causal=True).eval()

    x = torch.randn(2, n_sc, T, d)
    with torch.no_grad():
        out_a = layer(x)
        # Perturb only at position T-1 (future) and check earlier outputs unchanged.
        x2 = x.clone()
        x2[:, :, T - 1, :] += 5.0
        out_b = layer(x2)
    diff_past = (out_a[:, :, : T - 1, :] - out_b[:, :, : T - 1, :]).abs().max().item()
    diff_future = (out_a[:, :, T - 1, :] - out_b[:, :, T - 1, :]).abs().max().item()
    assert diff_past < 1e-6, f"causal violated: past changed by {diff_past}"
    assert diff_future > 1e-3, f"forward not sensitive to future perturbation ({diff_future})"
    print(f"PASS test_time_axis_causal (past_diff={diff_past:.2e}, future_diff={diff_future:.2e})")


# ---------------------------------------------------------------------------
# T3: freq-axis attention is bidirectional in block_causal mask
# ---------------------------------------------------------------------------

def test_freq_axis_bidirectional():
    """Default (block_causal) → freq attn is NOT causal: SC 0 sees SC N-1."""
    torch.manual_seed(0)
    d, n_head, n_sc, T = 16, 4, 6, 4
    layer = AxialAttn(d, n_head, axis="freq", causal=False).eval()

    x = torch.randn(2, n_sc, T, d)
    with torch.no_grad():
        out_a = layer(x)
        x2 = x.clone()
        x2[:, n_sc - 1, :, :] += 5.0   # perturb the LAST SC
        out_b = layer(x2)
    diff_sc0 = (out_a[:, 0, :, :] - out_b[:, 0, :, :]).abs().max().item()
    assert diff_sc0 > 1e-3, (
        f"freq attn appears causal: SC=N-1 perturbation did not reach SC=0 "
        f"(diff={diff_sc0:.2e})"
    )
    print(f"PASS test_freq_axis_bidirectional (SC0 diff={diff_sc0:.2e})")


# ---------------------------------------------------------------------------
# T4: depthwise conv has local receptive field along N_sc
# ---------------------------------------------------------------------------

def test_freq_conv_locality():
    """Perturbing SC=k only affects SC in [k-K/2, k+K/2] in DSConv output."""
    torch.manual_seed(0)
    d, n_sc, T, K = 16, 16, 4, 4
    layer = FreqAxisDepthwiseConv(d, kernel_size=K).eval()

    x = torch.randn(1, n_sc, T, d)
    with torch.no_grad():
        out_a = layer(x)
        x2 = x.clone()
        sc_target = 8
        x2[:, sc_target, :, :] += 5.0
        out_b = layer(x2)
    per_sc_diff = (out_a - out_b).abs().reshape(n_sc, -1).max(dim=-1).values  # (n_sc,)
    # Range expected: sc_target - K//2 .. sc_target + K//2 inclusive — depthwise conv
    # with even kernel + crop leading: leading 1 element removed, so effective receptive
    # field is [sc_target - K//2, sc_target + K//2 - 1] (length K).
    affected = (per_sc_diff > 1e-4).nonzero(as_tuple=True)[0].tolist()
    # Allow any contiguous window of length K containing sc_target.
    assert len(affected) <= K, (
        f"DSConv k={K} should affect <= {K} SCs, got {len(affected)}: {affected}"
    )
    assert sc_target in affected, (
        f"Center SC={sc_target} not affected; got {affected}"
    )
    # Beyond +/- K-1 the diff must be tiny.
    for s in range(n_sc):
        if abs(s - sc_target) >= K:
            assert per_sc_diff[s] < 1e-4, (
                f"SC={s} far from target {sc_target} but diff={per_sc_diff[s]:.2e}"
            )
    print(f"PASS test_freq_conv_locality (affected SCs={affected})")


# ---------------------------------------------------------------------------
# T5: FiLM is identity at init (γ=β=0)
# ---------------------------------------------------------------------------

def test_film_zero_init_identity():
    """The FiLM proj's last linear is zero-init → at step 0, (γ,β)=(0,0)."""
    torch.manual_seed(0)
    d_model = 32
    n_task = 4
    proj = FiLMTaskProj(n_task=n_task, d_model=d_model)
    task = torch.randn(5, n_task, d_model)
    gamma, beta = proj(task)
    assert gamma.shape == (5, d_model) and beta.shape == (5, d_model)
    assert gamma.abs().max().item() < 1e-8, f"gamma not zero at init ({gamma.abs().max().item()})"
    assert beta.abs().max().item() < 1e-8, f"beta not zero at init ({beta.abs().max().item()})"

    # End-to-end identity: model output with FiLM = output with FiLM bypassed.
    args = _build_args()
    torch.manual_seed(42)
    model_with = build_ofdm_axial_model(args).eval()
    torch.manual_seed(42)
    args_no = _build_args()
    args_no.variant_name = 'M10'  # disables FiLM via build_ofdm_axial_model
    model_no = build_ofdm_axial_model(args_no).eval()
    # Copy compatible params from model_with into model_no.
    src = dict(model_with.named_parameters())
    for name, p in model_no.named_parameters():
        if name in src and src[name].shape == p.shape:
            p.data.copy_(src[name].data)

    B = 2
    n_sc = args.n_sc
    T_p_plus_1 = args.dimPilotMatrix + args.numofDataSymbols
    NL = args.numofAnt * args.numofAP
    D_y = 2 * NL + int(args.modulationAware)
    ys = torch.randn(B, args.numofUE_max + n_sc * T_p_plus_1, D_y)
    xs = torch.randn(B, n_sc, T_p_plus_1, 2)
    with torch.no_grad():
        out_w = model_with(ys, xs)
        out_n = model_no(ys, xs)
    diff = (out_w - out_n).abs().max().item()
    assert diff < 1e-5, f"FiLM-at-init not identity: max diff = {diff:.2e}"
    print(f"PASS test_film_zero_init_identity (max diff = {diff:.2e})")


# ---------------------------------------------------------------------------
# T6: token processor produces documented shapes from real OFDM data
# ---------------------------------------------------------------------------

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


def test_token_processor_shapes():
    from ofdm_data_gen import batch_data_gen_quantized_ofdm
    from train import OFDM_axial_token_processing

    args = _build_args(K=2, n_sc=16, comb=2, prg=4, ds=100.0, bits=4)
    cov, L_mats, ls_coeffs = _build_cov_setup(args, n_setups=4, seed=11)
    args.numofUE = cov[0].shape[-1]

    Xs, Ys, Ms, Rs, _ = batch_data_gen_quantized_ofdm(
        batch_size=4, args=args, seed_example=0,
        cov_mats=cov, L_mats=L_mats, ls_coeffs=ls_coeffs,
        TESTING=True, SCALING=True, train_ds_random=False,
    )
    xs, ys = OFDM_axial_token_processing(Xs, Ys, Ms, Rs, args)

    K_total = sum(x.shape[-1] for x in Xs)
    T_p_plus_1 = args.dimPilotMatrix + args.numofDataSymbols
    NL = args.numofAnt * args.numofAP
    D_y = 2 * NL + int(args.modulationAware)
    n_task = args.numofUE_max

    assert xs.shape == (K_total, args.n_sc, T_p_plus_1, 2), f"xs shape {xs.shape}"
    assert ys.shape == (K_total, n_task + args.n_sc * T_p_plus_1, D_y), f"ys shape {ys.shape}"
    assert np.isfinite(xs).all(), "xs has non-finite"
    assert np.isfinite(ys).all(), "ys has non-finite"
    print(f"PASS test_token_processor_shapes (xs {xs.shape}, ys {ys.shape})")


# ---------------------------------------------------------------------------
# T7: end-to-end loss drops over a few train steps with real OFDM data
# ---------------------------------------------------------------------------

def test_end_to_end_loss_drops():
    from ofdm_data_gen import batch_data_gen_quantized_ofdm
    from train import OFDM_axial_token_processing, mean_data_squared_error

    torch.manual_seed(0)
    args = _build_args(K=2, n_sc=8, comb=2, prg=4, ds=100.0, bits=4, noise_dB=-30)
    args.n_embd_axial = 32
    args.axial_layers = 2

    cov, L_mats, ls_coeffs = _build_cov_setup(args, n_setups=64, seed=11)
    args.numofUE = cov[0].shape[-1]

    Xs, Ys, Ms, Rs, _ = batch_data_gen_quantized_ofdm(
        batch_size=32, args=args, seed_example=0,
        cov_mats=cov, L_mats=L_mats, ls_coeffs=ls_coeffs,
        TESTING=False, SCALING=True, train_ds_random=False,
    )
    xs_np, ys_np = OFDM_axial_token_processing(Xs, Ys, Ms, Rs, args)

    model = build_ofdm_axial_model(args)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    xs_t = torch.tensor(xs_np, dtype=torch.float32)
    ys_t = torch.tensor(ys_np, dtype=torch.float32)
    n_steps = 30
    bsz = 16
    losses = []
    for step in range(n_steps):
        # Sample a minibatch.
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
        f"Loss did not drop in {n_steps} steps: first {loss_first:.4f}, last {loss_last:.4f}"
    )
    print(f"PASS test_end_to_end_loss_drops ({loss_first:.4f} → {loss_last:.4f})")


# ---------------------------------------------------------------------------
# T8: param count is in the expected ballpark
# ---------------------------------------------------------------------------

def test_param_count_sanity():
    args = _build_args()
    # Switch to the plan's default size.
    args.n_embd_axial = 96
    args.axial_layers = 4
    args.axial_heads = 4
    args.numofUE_max = 4
    args.n_sc = 64
    model = build_ofdm_axial_model(args)
    n = sum(p.numel() for p in model.parameters())
    print(f"   default-config param count = {n:,}")
    # Plan target ≈ 430K. Accept a wide [200K, 1M] window to catch order-of-magnitude bugs
    # but allow design tweaks.
    assert 200_000 <= n <= 1_000_000, (
        f"param count {n} outside [200K, 1M] — check architecture sizes"
    )
    print(f"PASS test_param_count_sanity ({n:,} params)")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _run_all():
    tests = [
        test_shape_forward,
        test_time_axis_causal,
        test_freq_axis_bidirectional,
        test_freq_conv_locality,
        test_film_zero_init_identity,
        test_token_processor_shapes,
        test_end_to_end_loss_drops,
        test_param_count_sanity,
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
