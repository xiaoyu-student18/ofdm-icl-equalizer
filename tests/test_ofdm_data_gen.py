"""End-to-end smoke test for ofdm_data_gen.py.

Builds a minimal real covariance setup via data_gen.generate_covariance_matrices,
runs batch_data_gen_quantized_ofdm, and asserts shape/sparsity/power invariants.

Run from the repo root:
    python tests/test_ofdm_data_gen.py
"""

import os
import sys
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_gen import generate_covariance_matrices
from scipy.linalg import block_diag

from ofdm_data_gen import batch_data_gen_quantized_ofdm


def _build_args():
    """Hand-build an args namespace covering everything the OFDM data gen reads."""
    ns = argparse.Namespace()
    # Communication system
    ns.numofAP = 4
    ns.numofAnt = 2
    ns.numofUE = 2
    ns.numofUE_min = 1
    ns.numofUE_max = 2
    ns.dimPilotMatrix = 8
    ns.numofDataSymbols = 1
    ns.modulationDiversity = True
    ns.modulationScheme = '64QAM'
    ns.modulationAware = True
    ns.numberUEAware = False
    ns.large_scale_ICL = True
    ns.pilot_contamination = False
    ns.n_reuse = 0
    ns.noise_power_dB = -50
    ns.bits = 4
    # Quantization codebook (Lloyd-Max), shape depends on bits.
    qz = np.load('lloyd_codebooks.npz', allow_pickle=True)['arr_0']
    ns.quantization_levels = qz[ns.bits - 1]
    # OFDM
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
    ns.variant_name = 'M7_axial'
    ns.force_retrain = False
    return ns


def _build_cov_setup(args, n_setups=4, seed=7):
    R_APs = generate_covariance_matrices(args.numofAP, args.numofUE_min, args.numofUE_max,
                                         args.numofAnt, n_setups, seed)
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
            [np.linalg.cholesky(r[:, :, i].astype(np.complex128) + 1e-12 * np.eye(r.shape[0]))
             for i in range(0, r.shape[2])],
            axis=-1
        )
        for r in R_flat
    ]
    return R_APs, L_mats, ls_coeffs


def test_smoke_shapes_and_pilot_sparsity():
    args = _build_args()
    cov_mats, L_mats, ls_coeffs = _build_cov_setup(args, n_setups=4, seed=11)
    args.numofUE = cov_mats[0].shape[-1]  # K may vary across setups; pick first

    Xs, Ys, Ms, Rs, meta = batch_data_gen_quantized_ofdm(
        batch_size=4, args=args, seed_example=0,
        cov_mats=cov_mats, L_mats=L_mats, ls_coeffs=ls_coeffs,
        TESTING=True, SCALING=True, train_ds_random=False,
    )
    NL = args.numofAnt * args.numofAP
    n_slots = args.dimPilotMatrix + args.numofDataSymbols

    # Shapes
    for X, Y, M, R in zip(Xs, Ys, Ms, Rs):
        K = X.shape[-1]
        assert X.shape == (args.n_sc, n_slots, K), f"X shape {X.shape}"
        assert Y.shape == (args.n_sc, n_slots, NL), f"Y shape {Y.shape}"
        assert M.shape == (n_slots, 1)
        # Sparse-comb invariant: data SCs are silent during pilot phase (slots 0..T_p-1).
        non_pilot_sc = np.setdiff1d(np.arange(args.n_sc), meta['pilot_sc_idx'])
        if len(non_pilot_sc) > 0:
            silent = X[non_pilot_sc, : args.dimPilotMatrix, :]
            assert np.all(silent == 0), "Data SCs must be silent during pilot phase"
        # Pilot SCs MUST be non-zero during pilot phase.
        active = X[meta['pilot_sc_idx'], : args.dimPilotMatrix, :]
        assert np.any(active != 0), "Pilot SCs must carry pilots during pilot phase"
        # All SCs carry data at slot T_p.
        data_phase = X[:, args.dimPilotMatrix:, :]
        assert np.all(np.abs(data_phase) > 0), "All SCs must transmit at data phase"
    print("PASS test_smoke_shapes_and_pilot_sparsity")


def test_pilot_sc_count_matches_comb():
    args = _build_args()
    cov_mats, L_mats, ls_coeffs = _build_cov_setup(args, n_setups=2, seed=13)
    for df in (1, 2, 4, 8):
        args.comb_spacing = df
        _, _, _, _, meta = batch_data_gen_quantized_ofdm(
            batch_size=2, args=args, seed_example=0,
            cov_mats=cov_mats, L_mats=L_mats, ls_coeffs=ls_coeffs,
            TESTING=True, SCALING=True, train_ds_random=False,
        )
        expected = int(np.ceil(args.n_sc / df))
        assert meta['n_pilot_sc'] == expected, (
            f"comb={df}: got n_pilot_sc={meta['n_pilot_sc']}, expected {expected}"
        )
    print("PASS test_pilot_sc_count_matches_comb")


def test_ds_distribution_in_train_mode():
    """When TESTING=False and train_ds_random=True, DS varies across tasks."""
    args = _build_args()
    cov_mats, L_mats, ls_coeffs = _build_cov_setup(args, n_setups=16, seed=17)
    _, _, _, _, meta = batch_data_gen_quantized_ofdm(
        batch_size=8, args=args, seed_example=42,
        cov_mats=cov_mats, L_mats=L_mats, ls_coeffs=ls_coeffs,
        TESTING=False, SCALING=True, train_ds_random=True,
    )
    ds = meta['ds_ns_per_task']
    assert ds.min() >= args.delay_spread_min_ns
    assert ds.max() <= args.delay_spread_max_ns
    # With B=8 we should see at least some variation.
    assert ds.std() > 0.0, "DS should vary across tasks at train time"
    print(f"PASS test_ds_distribution_in_train_mode (range: {ds.min():.1f}-{ds.max():.1f} ns)")


def test_received_power_grows_with_pilot_active():
    """Average |Y|² on pilot SCs at pilot slots is much larger than at silent (data) SCs
    during the pilot phase. (data SCs have only thermal noise during pilot phase.)"""
    args = _build_args()
    args.noise_power_dB = -60  # quiet, so signal/noise gap is obvious
    args.bits = 8
    qz = np.load('lloyd_codebooks.npz', allow_pickle=True)['arr_0']
    args.quantization_levels = qz[args.bits - 1]
    cov_mats, L_mats, ls_coeffs = _build_cov_setup(args, n_setups=4, seed=19)
    Xs, Ys, _, _, meta = batch_data_gen_quantized_ofdm(
        batch_size=4, args=args, seed_example=0,
        cov_mats=cov_mats, L_mats=L_mats, ls_coeffs=ls_coeffs,
        TESTING=True, SCALING=True, train_ds_random=False,
    )
    pilot_sc = meta['pilot_sc_idx']
    non_pilot_sc = np.setdiff1d(np.arange(args.n_sc), pilot_sc)
    # Aggregate over batch.
    Y_all = np.stack(Ys, axis=0)  # (B, n_sc, n_slots, NL)
    pwr_pilot_sc_pilot_phase = np.mean(np.abs(Y_all[:, pilot_sc, : args.dimPilotMatrix, :]) ** 2)
    pwr_data_sc_pilot_phase = np.mean(np.abs(Y_all[:, non_pilot_sc, : args.dimPilotMatrix, :]) ** 2)
    assert pwr_pilot_sc_pilot_phase > 5 * pwr_data_sc_pilot_phase, (
        f"Pilot SC pilot-phase power {pwr_pilot_sc_pilot_phase:.4e} should dominate "
        f"data SC pilot-phase power {pwr_data_sc_pilot_phase:.4e}"
    )
    print("PASS test_received_power_grows_with_pilot_active "
          f"(pilot_sc={pwr_pilot_sc_pilot_phase:.3e}, data_sc={pwr_data_sc_pilot_phase:.3e})")


def test_batched_data_byte_equivalent():
    """Per-SC data-symbol batching is byte-identical to the legacy per-SC loop.

    The optimization in batch_data_gen_quantized_ofdm replaces
        for sc in range(1, n_sc):
            d, _ = get_data_symbol(args, numofUE=K)  # one randint per call
    with
        syms = np.random.randint(0, M, (n_sc - 1, K, n_data))
        x = _batched_data_symbols(syms, m_id)
    Both consume the same integers from numpy.random's mt19937 stream (because
    randint fills shape arrays in C-order). The constellation mapping in
    _batched_data_symbols mirrors data_gen.get_data_symbol element-wise, so the
    resulting complex symbols are array_equal.
    """
    from data_gen import get_data_symbol
    from ofdm_data_gen import _M_BY_MOD_ID, _batched_data_symbols

    K = 3
    n_data = 1
    n_sc = 32
    mod_scheme_to_id = {
        '4QAM': 0./4., '16QAM': 1./4., '64QAM': 2./4., '2PSK': 3./4., '8PSK': 4./4.,
    }

    for mod_scheme in ['4QAM', '16QAM', '64QAM', '2PSK', '8PSK']:
        m_id = mod_scheme_to_id[mod_scheme]
        for seed in [0, 1, 42]:
            args = argparse.Namespace()
            args.modulationDiversity = False
            args.modulationScheme = mod_scheme
            args.numofDataSymbols = n_data

            # Legacy: n_sc-1 sequential get_data_symbol calls.
            np.random.seed(seed)
            X_legacy = np.zeros((n_sc - 1, n_data, K), dtype=np.complex128)
            for sc in range(n_sc - 1):
                d, _ = get_data_symbol(args, numofUE=K)
                X_legacy[sc] = d.T

            # Batched: one randint + element-wise constellation map.
            np.random.seed(seed)
            M = _M_BY_MOD_ID[m_id]
            syms = np.random.randint(0, M, (n_sc - 1, K, n_data))
            x_new = _batched_data_symbols(syms, m_id)
            X_new = np.transpose(x_new, (0, 2, 1))

            assert X_legacy.shape == X_new.shape, (
                f"{mod_scheme} seed={seed}: shape {X_legacy.shape} != {X_new.shape}"
            )
            assert np.array_equal(X_legacy, X_new), (
                f"{mod_scheme} seed={seed}: not byte-identical; "
                f"max abs diff = {np.max(np.abs(X_legacy - X_new))}"
            )
    print("PASS test_batched_data_byte_equivalent (5 mods x 3 seeds)")


def _run_all():
    tests = [
        test_smoke_shapes_and_pilot_sparsity,
        test_pilot_sc_count_matches_comb,
        test_ds_distribution_in_train_mode,
        test_received_power_grows_with_pilot_active,
        test_batched_data_byte_equivalent,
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
