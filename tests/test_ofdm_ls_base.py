"""Unit tests for TransformerModel_LS_OFDM (M7-base).

Disentanglement baseline for M7-axial: same prompt (via OFDM_axial_token_processing),
HF GPT-2 backbone + custom 2D block-causal mask injected via per-layer bias buffer.

Test coverage (each catches a real bug class):

  T1 mask_block_causal_structure   — programmatic check of build_block_causal_mask:
                                     task↔all bidir, within-SC causal, cross-SC bidir.
                                     Catches mask construction bugs.
  T2 shape_forward                 — forward returns (B, N_sc, T+1, 2). Catches
                                     reshape/interleave bugs in M7-base.
  T3 bias_buffer_actually_overridden — after construction, every layer's attn.bias
                                       equals our block mask (not the default tril).
                                       Catches "HF reset our buffer" bugs.
  T4 within_sc_causality           — perturbing future token in SC s leaves past
                                     token predictions of SAME SC unchanged.
                                     Catches mask leaks (within-SC future visible).
  T5 cross_sc_bidirectional        — perturbing SC k leaves predictions at SC 0
                                     CHANGED (cross-SC info flows). Catches mask
                                     over-restriction (incorrectly causal across SCs).
  T6 task_token_visibility         — perturbing a task token changes data-slot
                                     predictions for all SCs (task is global context).
  T7 smoke_loss_drops              — train_step on real OFDM data: loss drops over
                                     30 steps. Catches gradient-flow / Bias-vs-attn
                                     interaction bugs.
  T8 param_count_sanity            — default-config param count is in a plausible
                                     range (catch architecture sizing typos).

Run: python tests/test_ofdm_ls_base.py
"""

import os
import sys
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import TransformerModel_LS_OFDM, build_ls_ofdm_model


def _build_args(K=2, n_sc=8, comb=2, prg=4, ds=100.0, bits=4, noise_dB=-30):
    ns = argparse.Namespace()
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
    qz = np.load('lloyd_codebooks.npz', allow_pickle=True)['arr_0']
    ns.quantization_levels = qz[bits - 1]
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
    ns.variant_name = 'M7_base'
    ns.force_retrain = False
    ns.n_embd_axial = 32   # small for fast tests
    ns.axial_layers = 2
    ns.axial_heads = 4
    return ns


# ---------------------------------------------------------------------------
# T1: mask structure is correct (programmatic check on the helper)
# ---------------------------------------------------------------------------

def test_mask_block_causal_structure():
    """Build a small mask and verify each region (task ↔ all bidir, SC causal,
    cross-SC bidir)."""
    args = _build_args(n_sc=4)
    args.dimPilotMatrix = 3          # → t_p_plus_1 = 4, t_tok = 8
    args.numofDataSymbols = 1
    m = TransformerModel_LS_OFDM(
        n_sc=4, t_p_plus_1=4, n_embd=8, n_layer=1, n_head=1, args=args, n_task=2
    )
    mask = m._build_block_causal_mask()[0, 0]   # (L, L)  L = 2 + 4·8 = 34
    L = mask.shape[0]
    assert L == 2 + 4 * 8, f"unexpected L_total {L}"
    # Task rows / cols are all-True (allowed) — task ↔ all.
    assert mask[:2, :].all(), "task rows must allow all"
    assert mask[:, :2].all(), "task cols must allow all"
    # Within SC s: tokens at positions [start, end). Upper-tri (future) is blocked.
    for s in range(4):
        start = 2 + s * 8
        end = start + 8
        sub = mask[start:end, start:end]
        # Lower-tri including diag: True (allowed)
        for i in range(8):
            for j in range(8):
                if j <= i:
                    assert sub[i, j], f"SC {s} lower-tri ({i},{j}) blocked"
                else:
                    assert not sub[i, j], f"SC {s} upper-tri ({i},{j}) NOT blocked"
    # Cross-SC blocks are all True (bidir).
    for s1 in range(4):
        for s2 in range(4):
            if s1 == s2:
                continue
            r1, c1 = 2 + s1 * 8, 2 + s2 * 8
            sub = mask[r1:r1 + 8, c1:c1 + 8]
            assert sub.all(), f"cross-SC ({s1},{s2}) has blocked entries"
    print(f"PASS test_mask_block_causal_structure (L={L}, "
          f"task<->all=T, within-SC=tril, cross-SC=full)")


# ---------------------------------------------------------------------------
# T2: forward returns correct shape
# ---------------------------------------------------------------------------

def test_shape_forward():
    torch.manual_seed(0)
    args = _build_args()
    model = build_ls_ofdm_model(args).eval()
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
# T3: bias buffer actually overridden
# ---------------------------------------------------------------------------

def test_bias_buffer_actually_overridden():
    """After construction, every layer's attn.bias must equal our block-causal mask,
    not the HF default lower-triangular causal mask."""
    args = _build_args()
    model = build_ls_ofdm_model(args)
    expected = model._build_block_causal_mask()  # (1,1,L,L)
    for i, layer in enumerate(model._backbone.h):
        actual = layer.attn.bias
        assert actual.shape == expected.shape, (
            f"layer {i}: bias shape {actual.shape} != {expected.shape}"
        )
        assert torch.equal(actual, expected), (
            f"layer {i}: bias != our block-causal mask"
        )
    print(f"PASS test_bias_buffer_actually_overridden ({len(model._backbone.h)} layers)")


# ---------------------------------------------------------------------------
# T4: within-SC causality — past unaffected by future perturbation
# ---------------------------------------------------------------------------

def test_within_sc_causality():
    """Perturb ys at position (sc, t=last) within SC s; predictions at earlier
    y-positions of the SAME SC must remain identical."""
    torch.manual_seed(0)
    args = _build_args(n_sc=4)
    model = build_ls_ofdm_model(args).eval()
    B = 2
    n_sc = args.n_sc
    T_p_plus_1 = args.dimPilotMatrix + args.numofDataSymbols  # 9
    NL = args.numofAnt * args.numofAP
    D_y = 2 * NL + int(args.modulationAware)
    n_task = int(args.numofUE_max)

    ys_a = torch.randn(B, n_task + n_sc * T_p_plus_1, D_y)
    xs = torch.randn(B, n_sc, T_p_plus_1, 2)
    with torch.no_grad():
        out_a = model(ys_a, xs)
        # Perturb only the last y position of SC=2 (i.e., index n_task + 2*(T+1) + (T+1-1) = n_task + 2*(T+1) + T)
        ys_b = ys_a.clone()
        target_sc = 2
        # y_seq starts at n_task; SC s spans rows [n_task + s*(T+1), n_task + (s+1)*(T+1))
        last_y_row = n_task + target_sc * T_p_plus_1 + (T_p_plus_1 - 1)
        ys_b[:, last_y_row, :] += 10.0
        out_b = model(ys_b, xs)
    # Output at SC=target_sc, all y positions EXCEPT the last must be unchanged
    # (within-SC causality: past doesn't see future).
    past_diff = (out_a[:, target_sc, :-1, :] - out_b[:, target_sc, :-1, :]).abs().max().item()
    last_diff = (out_a[:, target_sc, -1, :] - out_b[:, target_sc, -1, :]).abs().max().item()
    assert past_diff < 1e-5, (
        f"within-SC causality violated: past changed by {past_diff:.2e}"
    )
    assert last_diff > 1e-3, (
        f"forward not sensitive to within-SC perturbation ({last_diff:.2e})"
    )
    print(f"PASS test_within_sc_causality "
          f"(past_diff={past_diff:.2e}, last_diff={last_diff:.2e})")


# ---------------------------------------------------------------------------
# T5: cross-SC bidirectional — SC 0 affected by SC k≠0 perturbation
# ---------------------------------------------------------------------------

def _measure_blocked_noise_floor(model, B, n_sc, T_p_plus_1, n_task, D_y):
    """Reference noise floor: perturb a future-within-SC token, measure how much
    a past-within-SC prediction changes (it should be 0 modulo float rounding).
    This is the SNR baseline for the bidir tests below."""
    torch.manual_seed(7)
    ys_a = torch.randn(B, n_task + n_sc * T_p_plus_1, D_y)
    xs = torch.randn(B, n_sc, T_p_plus_1, 2)
    with torch.no_grad():
        out_a = model(ys_a, xs)
        ys_b = ys_a.clone()
        # Perturb the LAST y-row of SC=0; measure diff at first y-row of SC=0 (past).
        last_row = n_task + 0 * T_p_plus_1 + (T_p_plus_1 - 1)
        ys_b[:, last_row, :] += 10.0
        out_b = model(ys_b, xs)
    return (out_a[:, 0, 0, :] - out_b[:, 0, 0, :]).abs().max().item()


def test_cross_sc_bidirectional():
    """Perturb ys at SC=k; predictions at SC=0 must change SIGNIFICANTLY more
    than the within-SC blocked noise floor (cross-SC bidir flow).

    Threshold logic: bidir flow at random init is weak (~1/sequence_length
    uniform mixing × layer count), so absolute diff is small. We require
    SNR = cross_diff / blocked_diff > 10, where blocked_diff is the float
    rounding from a known-blocked path (within-SC future → past)."""
    torch.manual_seed(0)
    args = _build_args(n_sc=4)
    model = build_ls_ofdm_model(args).eval()
    B = 2
    n_sc = args.n_sc
    T_p_plus_1 = args.dimPilotMatrix + args.numofDataSymbols
    NL = args.numofAnt * args.numofAP
    D_y = 2 * NL + int(args.modulationAware)
    n_task = int(args.numofUE_max)

    noise_floor = _measure_blocked_noise_floor(model, B, n_sc, T_p_plus_1, n_task, D_y)

    ys_a = torch.randn(B, n_task + n_sc * T_p_plus_1, D_y)
    xs = torch.randn(B, n_sc, T_p_plus_1, 2)
    with torch.no_grad():
        out_a = model(ys_a, xs)
        ys_b = ys_a.clone()
        target_sc = n_sc - 1                   # perturb the LAST SC
        first_y_row = n_task + target_sc * T_p_plus_1
        ys_b[:, first_y_row, :] += 10.0
        out_b = model(ys_b, xs)
    sc0_diff = (out_a[:, 0, :, :] - out_b[:, 0, :, :]).abs().max().item()
    snr = sc0_diff / max(noise_floor, 1e-12)
    assert snr > 10.0, (
        f"cross-SC bidir SNR too low: cross_diff={sc0_diff:.2e}, "
        f"noise_floor={noise_floor:.2e}, snr={snr:.1f} (need > 10)"
    )
    print(f"PASS test_cross_sc_bidirectional "
          f"(cross_diff={sc0_diff:.2e}, noise_floor={noise_floor:.2e}, SNR={snr:.1f}x)")


# ---------------------------------------------------------------------------
# T6: task tokens visible globally
# ---------------------------------------------------------------------------

def test_task_token_visibility():
    """Perturbing a task token must change data-slot predictions at ALL SCs by
    significantly more than the blocked-flow noise floor."""
    torch.manual_seed(0)
    args = _build_args(n_sc=4)
    model = build_ls_ofdm_model(args).eval()
    B = 2
    n_sc = args.n_sc
    T_p_plus_1 = args.dimPilotMatrix + args.numofDataSymbols
    NL = args.numofAnt * args.numofAP
    D_y = 2 * NL + int(args.modulationAware)
    n_task = int(args.numofUE_max)

    noise_floor = _measure_blocked_noise_floor(model, B, n_sc, T_p_plus_1, n_task, D_y)

    ys_a = torch.randn(B, n_task + n_sc * T_p_plus_1, D_y)
    xs = torch.randn(B, n_sc, T_p_plus_1, 2)
    perturb = 100.0
    with torch.no_grad():
        out_a = model(ys_a, xs)
        ys_b = ys_a.clone()
        # Perturb ALL task tokens with a large magnitude. At random init the bidir
        # task→data flow is nearly uniform attention (~1/L per source), so single-
        # token perturb at magnitude 10 yields SNR ~5; with 4 task tokens × 100 we
        # comfortably clear SNR ≥ 10. Threshold-of-shame at SNR=3 (would be ≈1 if
        # task tokens were entirely cut off, catching mask-construction regression).
        ys_b[:, :n_task, :] += perturb
        out_b = model(ys_b, xs)
    per_sc_data_diff = (out_a[:, :, -1, :] - out_b[:, :, -1, :]).abs().reshape(B, n_sc, -1).max(dim=-1).values
    min_diff = per_sc_data_diff.min().item()
    snr = min_diff / max(noise_floor, 1e-12)
    assert snr > 3.0, (
        f"task token visibility SNR too low: min_diff={min_diff:.2e}, "
        f"noise_floor={noise_floor:.2e}, snr={snr:.1f} (need > 3; if ≈1, "
        f"task tokens may be masked off from data — check _build_block_causal_mask)"
    )
    print(f"PASS test_task_token_visibility "
          f"(min_diff={min_diff:.2e}, noise_floor={noise_floor:.2e}, SNR={snr:.1f}x)")


# ---------------------------------------------------------------------------
# T7: end-to-end loss drops with real OFDM data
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
             for i in range(0, r.shape[3])], axis=-1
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
             for i in range(0, r.shape[2])], axis=-1
        )
        for r in R_flat
    ]
    return R_APs, L_mats, ls_coeffs


def test_smoke_loss_drops():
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

    model = build_ls_ofdm_model(args)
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
        f"Loss did not drop: first {loss_first:.4f}, last {loss_last:.4f}"
    )
    print(f"PASS test_smoke_loss_drops ({loss_first:.4f} → {loss_last:.4f})")


# ---------------------------------------------------------------------------
# T8: param count sanity
# ---------------------------------------------------------------------------

def test_param_count_sanity():
    args = _build_args()
    # Plan-target config: d=96, 4 layers, 4 heads, N_sc=64
    args.n_embd_axial = 96
    args.axial_layers = 4
    args.axial_heads = 4
    args.numofUE_max = 4
    args.n_sc = 64
    model = build_ls_ofdm_model(args)
    n = sum(p.numel() for p in model.parameters())
    print(f"   default-config param count = {n:,}")
    # GPT-2 4-layer d=96 with vocab_size=2 (inputs_embeds path so WTE unused):
    #   - WTE      : 2 × 96 = 192          (shrunken from default 50257×96)
    #   - WPE      : 1156 × 96 ≈ 111K      (positional embedding)
    #   - 4 layers : ~37K each (MHA Q/K/V/O + FFN + LN) ≈ 450K-500K
    #   - read_in  : 17 × 96 ≈ 1.6K
    #   - read_out : 96 × 2 = 194
    # Total ≈ 650K. Allow [300K, 1M] to catch sizing typos and remind us if WTE
    # gets accidentally re-enlarged (would jump to 5M+).
    assert 300_000 <= n <= 1_000_000, (
        f"param count {n} outside [300K, 1M] — investigate architecture sizing "
        f"(WTE may not have shrunken; check vocab_size in GPT2Config)"
    )
    print(f"PASS test_param_count_sanity ({n:,} params)")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _run_all():
    tests = [
        test_mask_block_causal_structure,
        test_shape_forward,
        test_bias_buffer_actually_overridden,
        test_within_sc_causality,
        test_cross_sc_bidirectional,
        test_task_token_visibility,
        test_smoke_loss_drops,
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
