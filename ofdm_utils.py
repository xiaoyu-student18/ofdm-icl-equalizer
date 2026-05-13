"""OFDM utilities for the cell-free ICL extension.

Building blocks for the frequency-selective extension of the original flat-fading
ICL equalizer (arXiv:2404.05538). This module is intentionally self-contained:
no dependencies on data_gen.py / models.py / train.py — only numpy.

Channel model:
    h(t) = sum_{l=0}^{L-1} h_l · delta(t - l·T_s)
    H[k] = DFT_l { h_l } at frequency bin k (k = 0..N_sc-1)

Tap powers follow exponential PDP:
    p_l ∝ exp(-l · T_s / DS)   for l = 0..L-1
    sum_l p_l = 1               (normalized)

Tap channels h_l ~ CN(0, p_l · Σ_spatial) where Σ_spatial is the existing
flat-fading spatial covariance (cell-free + local-scattering, untouched).

Sparse-comb pilots: only every Δf-th subcarrier carries pilots. Data SCs are
implicitly interpolated by the freq-aware ICL model.
"""

import numpy as np


def sample_period_ns(bandwidth_hz):
    """Time-domain sample period T_s = 1/BW, in nanoseconds."""
    return 1e9 / float(bandwidth_hz)


def required_taps(ds_ns, ts_ns, threshold_db=-30.0, n_taps_cap=64):
    """Number of PDP taps needed so that p_L / p_0 ≤ 10^(threshold_db/10).

    For exponential PDP p_l ∝ exp(-l·T_s/DS), the ratio p_L / p_0 = exp(-L·T_s/DS).
    Solving exp(-L·T_s/DS) = 10^(thr_db/10) gives L = -DS·ln(10^(thr/10))/T_s.
    """
    if ds_ns <= 0 or ts_ns <= 0:
        return 1
    ratio = 10.0 ** (threshold_db / 10.0)
    L = int(np.ceil(-ds_ns * np.log(ratio) / ts_ns))
    return max(1, min(L, n_taps_cap))


def exponential_pdp(n_taps, ds_ns, ts_ns, normalize=True):
    """Exponential power delay profile.

    Args:
        n_taps: number of taps L
        ds_ns: RMS delay spread in nanoseconds
        ts_ns: time-domain sample period in nanoseconds
        normalize: if True, sum_l p_l = 1
    Returns:
        p: ndarray of shape (n_taps,) — tap power profile
    """
    n_taps = int(n_taps)
    if n_taps < 1:
        raise ValueError("n_taps must be >= 1")
    if ds_ns <= 0:
        # Degenerate: flat fading. Single tap.
        p = np.zeros(n_taps)
        p[0] = 1.0
        return p
    l = np.arange(n_taps, dtype=np.float64)
    p = np.exp(-l * ts_ns / ds_ns)
    if normalize:
        p = p / p.sum()
    return p


def freq_correlation_analytic(n_sc, ds_ns, ts_ns, n_taps=None):
    """Analytic frequency-domain autocorrelation of the channel across subcarriers.

    With normalized exponential PDP p_l, the per-element autocorrelation is
        R_freq[Δk] = sum_l p_l · exp(-j·2π·Δk·l / N_sc)
    This is the DFT of the (zero-padded) PDP. R_freq[0] = 1.

    Args:
        n_sc: number of subcarriers (DFT size)
        ds_ns, ts_ns: PDP parameters
        n_taps: if None, auto-derived from DS (≥ -30 dB threshold)
    Returns:
        R_freq: complex ndarray of shape (n_sc,)
    """
    if n_taps is None:
        n_taps = required_taps(ds_ns, ts_ns)
    n_taps = min(n_taps, n_sc)
    p = exponential_pdp(n_taps, ds_ns, ts_ns, normalize=True)
    p_padded = np.zeros(n_sc, dtype=np.float64)
    p_padded[:n_taps] = p
    return np.fft.fft(p_padded)


def taps_to_freq(h_taps, n_sc, axis=0):
    """DFT a tap-domain channel along the tap axis to produce the freq-domain channel.

    Args:
        h_taps: ndarray, with the tap dimension on `axis`. Length along axis is n_taps.
        n_sc: DFT size (must be ≥ n_taps; zero-padded if larger)
        axis: tap axis (default 0)
    Returns:
        H_freq: complex ndarray with same shape except axis is now of length n_sc
    """
    return np.fft.fft(h_taps, n=n_sc, axis=axis)


def sparse_comb_indices(n_sc, comb_spacing, offset=0):
    """Subcarrier indices that carry pilots in a sparse-comb pattern.

    Args:
        n_sc: total subcarriers
        comb_spacing: Δf (1 = all SCs are pilots)
        offset: starting index (0..comb_spacing-1)
    Returns:
        ndarray of int indices, in increasing order
    """
    if comb_spacing < 1:
        raise ValueError("comb_spacing must be >= 1")
    if not (0 <= offset < comb_spacing):
        raise ValueError("offset must be in [0, comb_spacing)")
    return np.arange(offset, n_sc, comb_spacing, dtype=np.int64)


def sparse_comb_mask(n_sc, comb_spacing, offset=0):
    """Boolean mask of length n_sc, True at pilot SC indices."""
    mask = np.zeros(n_sc, dtype=bool)
    mask[sparse_comb_indices(n_sc, comb_spacing, offset)] = True
    return mask


def prg_partition(n_sc, prg_size):
    """Partition n_sc subcarriers into PRGs of size prg_size.

    Returns:
        list of (start, end) pairs (end exclusive). The last PRG may be shorter
        if n_sc is not a multiple of prg_size.
    """
    if prg_size < 1:
        raise ValueError("prg_size must be >= 1")
    bounds = []
    for s in range(0, n_sc, prg_size):
        bounds.append((s, min(s + prg_size, n_sc)))
    return bounds


def sample_freq_channel_from_chol(L_chol, pdp, n_sc, rng):
    """Sample one OFDM-channel realization for a single task.

    Given a Cholesky factor of the spatial covariance Σ (shape (NL, NL, K)
    matching data_gen's per-task L_flat), this draws N_taps i.i.d. flat-fading
    realizations from CN(0, Σ), scales tap l by sqrt(p_l), and DFTs to freq.

    Args:
        L_chol: complex ndarray of shape (NL, NL, K) — per-UE Cholesky (block-diag)
        pdp: real ndarray of shape (n_taps,), sum_l p_l = 1
        n_sc: subcarriers (DFT size)
        rng: numpy Generator
    Returns:
        H_freq: complex ndarray of shape (n_sc, NL, K)

    Vectorized: one batched standard_normal draw + one einsum replaces the old
    n_taps * K Python loop. Byte-equivalent on the RNG side: the legacy loop drew
    NL real + NL imag per (l, k) in outer-l-inner-k order, which is exactly the
    C-order fill of a (n_taps, K, 2, NL) array (numpy.random fills shape arrays
    in C-order from the same byte stream). The downstream matmul may differ by
    BLAS rounding (~1e-15 ULP) but algorithmically identical.
    """
    n_taps = pdp.shape[0]
    NL = L_chol.shape[0]
    K = L_chol.shape[2]
    # Draw NL real + NL imag for each (l, k), C-order: (l, k, real/imag, NL).
    # This matches the legacy nested-loop draw order bit-for-bit.
    z_raw = rng.standard_normal((n_taps, K, 2, NL))
    z = (z_raw[:, :, 0, :] + 1j * z_raw[:, :, 1, :]) / np.sqrt(2)  # (n_taps, K, NL)
    # h_taps[l, m, k] = sqrt_pdp[l] * sum_n z[l, k, n] * L_chol[n, m, k]
    h = np.einsum('lkn,nmk->lmk', z, L_chol)                       # (n_taps, NL, K)
    h_taps = np.sqrt(pdp).reshape(n_taps, 1, 1) * h
    return taps_to_freq(h_taps, n_sc=n_sc, axis=0)


def empirical_freq_correlation(H_freq, axis_sc=0, ref_sc=0):
    """Empirical normalized autocorrelation across subcarriers.

    For batched samples H_freq with shape (..., n_sc, ...), computes
        rho[k] = E[H[ref] · H[k]^*] / sqrt( E[|H[ref]|^2] · E[|H[k]|^2] )
    averaging over all non-SC axes.

    Args:
        H_freq: complex ndarray
        axis_sc: which axis is the SC axis
        ref_sc: reference SC index
    Returns:
        rho: complex ndarray of shape (n_sc,)
    """
    H = np.moveaxis(H_freq, axis_sc, 0)  # (n_sc, ...)
    n_sc = H.shape[0]
    H_flat = H.reshape(n_sc, -1)  # (n_sc, M)
    ref = H_flat[ref_sc:ref_sc + 1, :]  # (1, M)
    num = np.mean(ref.conj() * H_flat, axis=1)  # (n_sc,)
    p_ref = np.mean(np.abs(ref) ** 2)
    p_k = np.mean(np.abs(H_flat) ** 2, axis=1)
    return num / np.sqrt(p_ref * p_k + 1e-30)
