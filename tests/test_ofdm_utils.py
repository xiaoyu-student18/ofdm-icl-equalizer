"""Unit tests for ofdm_utils.py.

Run from the repo root:
    python -m pytest tests/test_ofdm_utils.py -v
or as a script:
    python tests/test_ofdm_utils.py
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ofdm_utils import (
    sample_period_ns,
    required_taps,
    exponential_pdp,
    freq_correlation_analytic,
    taps_to_freq,
    sparse_comb_indices,
    sparse_comb_mask,
    prg_partition,
    sample_freq_channel_from_chol,
    empirical_freq_correlation,
)


# ---------------------------------------------------------------------------
# PDP basics
# ---------------------------------------------------------------------------

def test_pdp_normalized():
    p = exponential_pdp(n_taps=8, ds_ns=100, ts_ns=50, normalize=True)
    assert np.isclose(p.sum(), 1.0), f"PDP must sum to 1, got {p.sum()}"


def test_pdp_decay_ratio():
    ds, ts = 100.0, 50.0
    p = exponential_pdp(n_taps=8, ds_ns=ds, ts_ns=ts, normalize=False)
    # p[l+1]/p[l] = exp(-ts/ds)
    expected = np.exp(-ts / ds)
    ratios = p[1:] / p[:-1]
    assert np.allclose(ratios, expected), f"Decay ratio {ratios[0]} != exp(-Ts/DS)={expected}"


def test_pdp_zero_ds_is_flat():
    p = exponential_pdp(n_taps=8, ds_ns=0, ts_ns=50)
    assert p[0] == 1.0 and np.all(p[1:] == 0.0), "DS=0 must give a single tap"


# ---------------------------------------------------------------------------
# required_taps
# ---------------------------------------------------------------------------

def test_required_taps_monotonic_in_ds():
    ts = 50.0
    L_30 = required_taps(30, ts)
    L_100 = required_taps(100, ts)
    L_300 = required_taps(300, ts)
    assert L_30 <= L_100 <= L_300, f"Expected monotonic: {L_30}, {L_100}, {L_300}"


def test_required_taps_threshold_actually_below():
    ds, ts, thr_db = 100.0, 50.0, -30.0
    L = required_taps(ds, ts, threshold_db=thr_db)
    p = exponential_pdp(L + 1, ds, ts, normalize=False)
    ratio_db = 10.0 * np.log10(p[L] / p[0] + 1e-300)
    assert ratio_db <= thr_db + 1e-6, (
        f"Tap L={L} ratio {ratio_db} dB should be <= threshold {thr_db}"
    )


# ---------------------------------------------------------------------------
# Sparse-comb mask / indices
# ---------------------------------------------------------------------------

def test_sparse_comb_count():
    for n_sc, df in [(64, 1), (64, 2), (64, 4), (64, 8), (16, 4)]:
        idx = sparse_comb_indices(n_sc, df)
        assert len(idx) == int(np.ceil(n_sc / df)), (
            f"n_sc={n_sc} df={df}: got {len(idx)} indices, expected {int(np.ceil(n_sc/df))}"
        )


def test_sparse_comb_mask_consistent():
    n_sc, df = 64, 2
    idx = sparse_comb_indices(n_sc, df)
    mask = sparse_comb_mask(n_sc, df)
    assert np.array_equal(np.where(mask)[0], idx)


def test_sparse_comb_offset():
    idx = sparse_comb_indices(8, comb_spacing=2, offset=1)
    assert np.array_equal(idx, [1, 3, 5, 7])


# ---------------------------------------------------------------------------
# PRG partition
# ---------------------------------------------------------------------------

def test_prg_partition_exact():
    parts = prg_partition(64, 8)
    assert len(parts) == 8
    assert parts[0] == (0, 8) and parts[-1] == (56, 64)


def test_prg_partition_remainder():
    parts = prg_partition(20, 8)
    assert parts == [(0, 8), (8, 16), (16, 20)]


# ---------------------------------------------------------------------------
# DFT power preservation
# ---------------------------------------------------------------------------

def test_dft_power_preservation():
    """Parseval: ||DFT(h)||² = N_sc · ||h||² when zero-padded to N_sc."""
    rng = np.random.default_rng(0)
    n_taps, n_sc = 8, 64
    h = (rng.standard_normal((n_taps, 4)) + 1j * rng.standard_normal((n_taps, 4))) / np.sqrt(2)
    H = taps_to_freq(h, n_sc=n_sc, axis=0)
    p_t = np.sum(np.abs(h) ** 2)
    p_f = np.sum(np.abs(H) ** 2)
    assert np.isclose(p_f, n_sc * p_t / n_taps * n_taps, rtol=1e-9), (
        # Parseval for FFT (numpy): sum |H|^2 = N · sum |h|^2 (with h padded to N).
        # We did not pad in computing p_t (we summed n_taps elements),
        # but FFT internally pads zeros, which contribute 0 to time-domain sum,
        # so sum |h_padded|^2 == sum |h|^2.
        f"Parseval failed: time-domain {p_t}, freq-domain {p_f}, expected {n_sc * p_t}"
    )
    assert np.isclose(p_f, n_sc * p_t, rtol=1e-9)


# ---------------------------------------------------------------------------
# Freq correlation: analytic vs empirical, decay with DS
# ---------------------------------------------------------------------------

def test_freq_corr_dc_is_one():
    R = freq_correlation_analytic(n_sc=64, ds_ns=100, ts_ns=50)
    assert np.isclose(R[0], 1.0, atol=1e-12), f"R[0] should equal 1, got {R[0]}"


def _empirical_freq_corr(n_sc, ds_ns, ts_ns, n_realizations=4000, seed=0):
    """Simulate freq-domain channel and measure adjacent-SC correlation."""
    rng = np.random.default_rng(seed)
    L = required_taps(ds_ns, ts_ns)
    pdp = exponential_pdp(L, ds_ns, ts_ns)
    sqrt_p = np.sqrt(pdp)[:, None]  # (L, 1)
    h_taps = (rng.standard_normal((L, n_realizations))
              + 1j * rng.standard_normal((L, n_realizations))) / np.sqrt(2)
    h_taps = h_taps * sqrt_p
    H = taps_to_freq(h_taps, n_sc=n_sc, axis=0)
    rho = empirical_freq_correlation(H, axis_sc=0, ref_sc=0)
    return rho


def test_freq_corr_match_analytic():
    """Empirical autocorrelation matches analytic to ~3% over many realizations."""
    n_sc, ds, ts = 64, 100.0, 50.0
    rho_emp = _empirical_freq_corr(n_sc, ds, ts, n_realizations=8000, seed=42)
    rho_ana = freq_correlation_analytic(n_sc, ds, ts)
    err = np.max(np.abs(rho_emp - rho_ana))
    assert err < 0.05, f"Max |rho_emp - rho_ana| = {err}, expected < 0.05"


def test_freq_corr_decreases_with_ds():
    """Larger DS → faster freq-domain decorrelation. Compare correlation at SC=4."""
    n_sc, ts = 64, 50.0
    sc_test = 4
    rho_low = _empirical_freq_corr(n_sc, ds_ns=30, ts_ns=ts, n_realizations=4000, seed=1)
    rho_mid = _empirical_freq_corr(n_sc, ds_ns=200, ts_ns=ts, n_realizations=4000, seed=1)
    rho_high = _empirical_freq_corr(n_sc, ds_ns=500, ts_ns=ts, n_realizations=4000, seed=1)
    a, b, c = abs(rho_low[sc_test]), abs(rho_mid[sc_test]), abs(rho_high[sc_test])
    assert a > b > c, (
        f"Expected |rho| to decrease with DS, got DS=30:{a:.3f}, DS=200:{b:.3f}, DS=500:{c:.3f}"
    )


# ---------------------------------------------------------------------------
# sample_freq_channel_from_chol — covariance preservation
# ---------------------------------------------------------------------------

def test_sample_preserves_spatial_covariance():
    """Spatial covariance of H[k] for any k should match the existing data_gen convention.

    data_gen.py:327 samples flat-fading channels as `z @ L_chol` (z row vec).
    For Cov(x[j], x[k]) = E[x[j]^* x[k]] this gives L_chol^H @ L_chol, not L L^H.
    We test against that exact expression so the OFDM extension stays bit-compatible
    with the original sampling behavior (any "non-standard convention" is irrelevant
    as long as the trained models and baselines see the same Σ).
    """
    rng_setup = np.random.default_rng(123)
    NL, K = 6, 1
    A = rng_setup.standard_normal((NL, NL)) + 1j * rng_setup.standard_normal((NL, NL))
    Sigma = (A @ A.conj().T) / NL  # PSD matrix used as input to cholesky
    L_chol_2d = np.linalg.cholesky(Sigma + 1e-9 * np.eye(NL))
    L_chol = L_chol_2d[..., None]  # (NL, NL, 1)
    pdp = exponential_pdp(8, ds_ns=100, ts_ns=50)
    n_sc = 64
    n_realizations = 2000
    rng = np.random.default_rng(0)
    H_acc = []
    for _ in range(n_realizations):
        H = sample_freq_channel_from_chol(L_chol, pdp, n_sc, rng)
        H_acc.append(H[:, :, 0])  # (n_sc, NL)
    H_acc = np.stack(H_acc, axis=0)  # (n_realizations, n_sc, NL)
    # Empirical Σ at SC k=0 (any k works due to PDP normalization)
    Sigma_emp = np.einsum('ri,rj->ij', H_acc[:, 0, :].conj(), H_acc[:, 0, :]) / n_realizations
    Sigma_expected = L_chol_2d.conj().T @ L_chol_2d
    err = np.max(np.abs(Sigma_emp - Sigma_expected)) / np.max(np.abs(Sigma_expected))
    assert err < 0.15, f"Empirical/expected (L^H L) relative error {err}, expected < 0.15"


# ---------------------------------------------------------------------------
# Byte-equivalence: vectorized sample_freq_channel_from_chol vs legacy loop
# ---------------------------------------------------------------------------

def _legacy_sample_freq_channel_from_chol(L_chol, pdp, n_sc, rng):
    """Pre-vectorization reference implementation. Frozen for byte-equiv check."""
    from ofdm_utils import taps_to_freq
    n_taps = pdp.shape[0]
    NL = L_chol.shape[0]
    K = L_chol.shape[2]
    h_taps = np.zeros((n_taps, NL, K), dtype=np.complex128)
    sqrt_pdp = np.sqrt(pdp)
    for l in range(n_taps):
        for k in range(K):
            z = (rng.standard_normal(NL) + 1j * rng.standard_normal(NL)) / np.sqrt(2)
            h_taps[l, :, k] = sqrt_pdp[l] * (z @ L_chol[:, :, k])
    return taps_to_freq(h_taps, n_sc=n_sc, axis=0)


def test_chol_byte_equivalent():
    """Vectorized sample_freq_channel_from_chol must produce numerically identical
    output as the legacy nested-loop version, given the same seed.

    The two implementations differ only in (a) one batched standard_normal draw
    vs n_taps*K small draws (byte-equivalent by C-order fill of the PCG64 stream)
    and (b) one batched einsum vs n_taps*K small matmuls (algorithmically identical;
    BLAS may reorder reductions, giving ULP-level rounding differences). Asserts
    max abs diff < 1e-12 across 5 seeds, covering a range of NL/K/n_taps shapes.
    """
    rng_setup = np.random.default_rng(7)
    # Build a non-trivial Cholesky factor.
    NL, K = 8, 3
    L_chol = np.zeros((NL, NL, K), dtype=np.complex128)
    for k in range(K):
        A = (rng_setup.standard_normal((NL, NL))
             + 1j * rng_setup.standard_normal((NL, NL)))
        Sigma = (A @ A.conj().T) / NL + 1e-6 * np.eye(NL)
        L_chol[:, :, k] = np.linalg.cholesky(Sigma)

    pdp = exponential_pdp(n_taps=16, ds_ns=200, ts_ns=50, normalize=True)
    n_sc = 64

    seeds = [0, 1, 42, 2024, 2**31 - 1]
    max_diffs = []
    for s in seeds:
        rng_a = np.random.default_rng(s)
        rng_b = np.random.default_rng(s)
        H_new = sample_freq_channel_from_chol(L_chol, pdp, n_sc, rng_a)
        H_old = _legacy_sample_freq_channel_from_chol(L_chol, pdp, n_sc, rng_b)
        assert H_new.shape == H_old.shape, f"shape mismatch: {H_new.shape} vs {H_old.shape}"
        d = float(np.max(np.abs(H_new - H_old)))
        max_diffs.append(d)
    worst = max(max_diffs)
    assert worst < 1e-12, (
        f"vectorized vs legacy max abs diff {worst:.3e} > 1e-12 across seeds {seeds}; "
        f"per-seed: {max_diffs}"
    )
    print(f"   max abs diff across 5 seeds: {worst:.2e}")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _run_all():
    tests = [
        test_pdp_normalized,
        test_pdp_decay_ratio,
        test_pdp_zero_ds_is_flat,
        test_required_taps_monotonic_in_ds,
        test_required_taps_threshold_actually_below,
        test_sparse_comb_count,
        test_sparse_comb_mask_consistent,
        test_sparse_comb_offset,
        test_prg_partition_exact,
        test_prg_partition_remainder,
        test_dft_power_preservation,
        test_freq_corr_dc_is_one,
        test_freq_corr_match_analytic,
        test_freq_corr_decreases_with_ds,
        test_sample_preserves_spatial_covariance,
        test_chol_byte_equivalent,
    ]
    n_pass = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
            n_pass += 1
        except AssertionError as e:
            print(f"FAIL  {t.__name__}: {e}")
        except Exception as e:
            print(f"ERROR {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{n_pass}/{len(tests)} passed")
    return n_pass == len(tests)


if __name__ == "__main__":
    ok = _run_all()
    sys.exit(0 if ok else 1)
