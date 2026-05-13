"""OFDM-extended data generation for the cell-free ICL equalizer.

Sits parallel to the original `data_gen.py`: re-uses the spatial covariance
machinery (`generate_covariance_matrices`, Cholesky factorisation, large-scale
coefficients) but replaces the flat-fading per-task channel realization with a
frequency-selective OFDM channel.

Channel layout per task (one realization):
    H_freq[n_sc, NL, K] = DFT_l { sqrt(p_l) · h_l[NL, K] }
where h_l ~ CN(0, Σ) is sampled with the same `z @ L_chol` convention as
`data_gen.generate_channel_realizations` (so the OFDM extension is bit-compatible
with the existing flat-fading sampler when n_taps=1).

Frame layout (per task, per SC):
    Slots t = 0..T_p - 1 : pilot phase (Walsh-Hadamard pilots on pilot SCs only;
                            data SCs are silent during pilot phase)
    Slot  t = T_p        : data phase (all SCs carry one data symbol per UE)
    => total slots per SC = T_p + 1, matching `args.dimPilotMatrix + 1`.

Sparse-comb pilots: only every `args.comb_spacing`-th SC is a pilot SC, so the
freq-aware ICL model has to do implicit interpolation across SCs to estimate
the channel at data SCs.
"""

import numpy as np

from data_gen import (
    walsh_hadamard_matrix,
    get_data_symbol,
    non_uniform_quantizer,
    non_uniform_quantizer_scaled,
)
from ofdm_utils import (
    sample_period_ns,
    required_taps,
    exponential_pdp,
    sparse_comb_indices,
    sparse_comb_mask,
    sample_freq_channel_from_chol,
)


# Modulation order (M) for each mod_id value produced by data_gen.get_data_symbol.
# Used by _batched_data_symbols below to look up the alphabet size without re-rolling
# args.modulationScheme. Keys are the exact float literals from get_data_symbol
# (0./4. == 0.0, 1./4. == 0.25, etc.) — all exactly representable in IEEE-754.
_M_BY_MOD_ID = {0./4.: 4, 1./4.: 16, 2./4.: 64, 3./4.: 2, 4./4.: 8}


def _batched_data_symbols(syms, m_id):
    """Apply the constellation mapping from data_gen.get_data_symbol to a batched
    integer symbol tensor. Byte-identical to looping get_data_symbol per element
    of `syms` (with modulationDiversity=False) and stacking the results.

    Args:
        syms: integer ndarray (any shape) of symbol indices in [0, M).
        m_id: float in {0., .25, .5, .75, 1.} — the mod identifier returned by
              get_data_symbol; selects which constellation formula to apply.
    Returns:
        complex ndarray of the same shape as syms.
    """
    if m_id == 0./4.:    # 4QAM
        x = (syms % 2 - 1/2) + 1j * (np.floor(syms / 2) - 1/2)
        x = x / np.sqrt(0.5000000000000001)
    elif m_id == 1./4.:  # 16QAM
        x = (syms % 4 - 3/2) + 1j * (np.floor(syms / 4) - 3/2)
        x = x / np.sqrt(2.5000000000000004)
    elif m_id == 2./4.:  # 64QAM
        x = (syms % 8 - 7/2) + 1j * (np.floor(syms / 8) - 7/2)
        x = x / np.sqrt(10.5)
    elif m_id == 3./4.:  # 2PSK
        angle = 2 * np.pi * syms / (2.)
        x = np.cos(angle) + 1j * np.sin(angle)
    elif m_id == 4./4.:  # 8PSK
        angle = 2 * np.pi * syms / (8.)
        x = np.cos(angle) + 1j * np.sin(angle)
    else:
        raise ValueError(f"unknown m_id={m_id}")
    return x


def _resolve_pdp(args, ds_ns_override=None):
    """Build the (possibly per-task) PDP from args.

    Returns (pdp, n_taps, ts_ns, ds_ns).
    """
    ts_ns = sample_period_ns(args.bandwidth_hz)
    ds_ns = float(ds_ns_override) if ds_ns_override is not None else float(args.delay_spread_ns)
    n_taps = required_taps(ds_ns, ts_ns, threshold_db=-30.0,
                           n_taps_cap=int(getattr(args, 'n_taps_max', 32)))
    n_taps = min(n_taps, int(args.n_sc))
    pdp = exponential_pdp(n_taps, ds_ns, ts_ns, normalize=True)
    return pdp, n_taps, ts_ns, ds_ns


def generate_ofdm_channels(L_mats, args, seed, ds_ns_per_task=None):
    """Sample one OFDM-channel realization per task.

    Args:
        L_mats: list (length B) of complex ndarrays, each shape (NL, NL, K_b)
                — Cholesky factor of the per-task spatial block-diag covariance.
        args: must expose `bandwidth_hz`, `delay_spread_ns`, `n_sc`, `n_taps_max`.
        seed: int seed for reproducibility.
        ds_ns_per_task: optional iterable of length B with per-task DS values.
                        Used at training time when DS is sampled from
                        U[delay_spread_min_ns, delay_spread_max_ns].
    Returns:
        H_list: list of length B of complex ndarrays of shape (n_sc, NL, K_b)
    """
    rng = np.random.default_rng(seed)
    H_list = []
    for b, L in enumerate(L_mats):
        ds_b = None if ds_ns_per_task is None else ds_ns_per_task[b]
        pdp, _, _, _ = _resolve_pdp(args, ds_ns_override=ds_b)
        H_freq = sample_freq_channel_from_chol(L, pdp, n_sc=int(args.n_sc), rng=rng)
        H_list.append(H_freq)
    return H_list


def _draw_ds_per_task(args, batch_size, rng):
    """Sample DS uniformly in [delay_spread_min_ns, delay_spread_max_ns] per task.

    If min == max, returns the constant array.
    """
    lo = float(getattr(args, 'delay_spread_min_ns', args.delay_spread_ns))
    hi = float(getattr(args, 'delay_spread_max_ns', args.delay_spread_ns))
    if lo == hi:
        return np.full(batch_size, lo)
    return rng.uniform(lo, hi, size=batch_size)


def batch_data_gen_quantized_ofdm(
    batch_size, args,
    seed_example=0,
    cov_mats=None, L_mats=None, ls_coeffs=None,
    TESTING=False, SCALING=True,
    train_ds_random=True,
):
    """OFDM-extended quantized data generator.

    Mirrors the API of `data_gen.batch_data_gen_quantized` so downstream code
    (testing.py, train.py) can dispatch on `args.use_ofdm` with minimal change.

    Args:
        batch_size: tasks per batch.
        args: parameter Namespace. Must expose all OFDM args from parameters.py.
        seed_example: random seed.
        cov_mats, L_mats, ls_coeffs: per-task tensors precomputed by the caller
            (same as the flat-fading version; reuses the existing covariance
            machinery from data_gen.py).
        TESTING: deterministic task selection if True.
        SCALING: which quantizer variant to use (see data_gen.py).
        train_ds_random: if True (and not TESTING), DS is drawn per-task from
            U[delay_spread_min_ns, delay_spread_max_ns]; else fixed at args.delay_spread_ns.

    Returns:
        X_batch: list of length B, each (n_sc, T_p+1, K_b) complex — Tx symbols
                 (zeros at silent slots).
        Y_batch: list of length B, each (n_sc, T_p+1, NL) complex — Rx (quantized).
        MODs:    list of length B, each (T_p+1, 1) — modulation id per task
                 (one per task to mimic flat-fading layout).
        R_eval:  list of length B with the spatial covariances of selected tasks.
        meta:    dict with bookkeeping useful for the equalizer / LMMSE baselines:
                 - 'pilot_sc_idx':  ndarray of pilot SC indices (same for all tasks)
                 - 'comb_spacing':  int
                 - 'n_pilot_sc':    int
                 - 'n_data_sc':     int (= n_sc - n_pilot_sc when comb>1)
                 - 'pdp_taps':      ndarray of last-task PDP (debug aid)
                 - 'ds_ns_per_task':ndarray of DS used per task
                 - 'ts_ns':         time-domain sample period
                 - 'pilot_assignments': list of length B of per-UE pilot indices
    """
    np.random.seed(seed_example)
    rng = np.random.default_rng(seed_example)

    n_sc = int(args.n_sc)
    T_p = int(args.dimPilotMatrix)
    n_data = int(args.numofDataSymbols)
    n_slots = T_p + n_data
    NL = args.numofAnt * args.numofAP

    wh_matrix = walsh_hadamard_matrix(T_p)
    pilot_sc_idx = sparse_comb_indices(n_sc, int(args.comb_spacing))
    pilot_sc_set = set(pilot_sc_idx.tolist())
    n_pilot_sc = len(pilot_sc_idx)

    # Task selection (mirrors data_gen.py)
    if TESTING:
        id_rand = np.arange(0, len(cov_mats))
    else:
        id_rand = np.random.choice(np.arange(0, len(cov_mats)),
                                   size=batch_size, replace=False)
    R_eval = [cov_mats[i] for i in id_rand]
    L_eval = [L_mats[i] for i in id_rand]
    ls_eval = [ls_coeffs[i] for i in id_rand]

    # Per-task bit sampling (bit-aware universal training).
    # Off: every task uses args.bits (current single-bit behavior, byte-equivalent).
    if getattr(args, 'bit_aware', False) and not TESTING:
        bit_list = getattr(args, 'bit_train_list', None)
        if bit_list is None or len(bit_list) == 0:
            bit_list = [int(args.bits)]
        bits_per_task = rng.choice(np.asarray(bit_list, dtype=np.int64),
                                   size=len(id_rand))
    else:
        bits_per_task = np.full(len(id_rand), int(args.bits), dtype=np.int64)

    # DS per task: constant at eval, U[lo, hi] at training time.
    if TESTING or not train_ds_random:
        ds_ns_per_task = np.full(len(id_rand), float(args.delay_spread_ns))
    else:
        ds_ns_per_task = _draw_ds_per_task(args, len(id_rand), rng)

    # Sample per-task OFDM channels.
    H_freq_list = generate_ofdm_channels(L_eval, args,
                                         seed=int(seed_example) + 1,
                                         ds_ns_per_task=ds_ns_per_task)

    X_batch, Y_batch, MODs, pilot_assignments = [], [], [], []
    last_pdp = None

    noise_std = np.sqrt((10 ** (args.noise_power_dB / 10.)))

    for ii in range(len(id_rand)):
        H_freq = H_freq_list[ii]               # (n_sc, NL, K)
        K = H_freq.shape[-1]
        ls_coeff_eval = np.real(np.sum(ls_eval[ii], axis=1))  # (NL,)
        last_pdp, _, _, _ = _resolve_pdp(args, ds_ns_override=ds_ns_per_task[ii])

        # --- Pilot assignment (same logic as flat-fading) ---
        if args.n_reuse > 0:
            pilot_assignment = np.random.choice(np.arange(0, T_p), K, replace=False)
            pilot_assignment[-args.n_reuse - 1:] = pilot_assignment[-1]
        else:
            if args.pilot_contamination:
                pilot_assignment = np.random.choice(np.arange(0, T_p), K, replace=True)
            else:
                if T_p < K:
                    raise ValueError("dimPilotMatrix must be >= numofUE when no contamination")
                pilot_assignment = np.random.choice(np.arange(0, T_p), K, replace=False)
        pilot_assignments.append(pilot_assignment.copy())
        pilots_K = wh_matrix[pilot_assignment, :]  # (K, T_p) — same pilot waveform on every pilot SC

        # --- Build X[n_sc, T_p+n_data, K] ---
        # For pilot SCs: t=0..T_p-1 carries pilots_K, t=T_p.. carries fresh data.
        # For data SCs : t=0..T_p-1 carries zeros (silent), t=T_p.. carries fresh data.
        X = np.zeros((n_sc, n_slots, K), dtype=np.complex128)

        # Pilots on pilot SCs
        # pilots_K: (K, T_p) -> broadcast onto (n_pilot_sc, T_p, K)
        pilot_block = np.transpose(pilots_K, (1, 0))  # (T_p, K)
        X[pilot_sc_idx[:, None], np.arange(T_p)[None, :], :] = pilot_block[None, :, :]

        # Data on the last n_data slots, fresh per SC per UE.
        # get_data_symbol returns shape (K, args.numofDataSymbols).
        # Generate independent data per SC. To mirror modulationDiversity
        # (which picks one mod per task), we sample mod once per task and reuse.
        data_first, m_id = get_data_symbol(args, numofUE=K)  # (K, n_data)
        X[0, T_p:, :] = data_first.T
        # Fill the remaining SCs with i.i.d. data symbols of the same modulation.
        # Byte-equivalent batched draw: one randint of shape (n_sc-1, K, n_data)
        # consumes the mt19937 stream in the same order as (n_sc-1) sequential
        # randint((K, n_data)) calls (numpy fills shape arrays in C-order). The
        # constellation mapping is element-wise on the int tensor, so it stays
        # numerically identical to looping get_data_symbol with modulationDiversity
        # off. Saves ~63 Python function calls per task.
        M = _M_BY_MOD_ID[m_id]
        syms_rest = np.random.randint(0, M, (n_sc - 1, K, n_data))
        x_rest = _batched_data_symbols(syms_rest, m_id)        # (n_sc-1, K, n_data)
        X[1:, T_p:, :] = np.transpose(x_rest, (0, 2, 1))

        # --- Per-SC channel application + noise + quantization ---
        # Y[sc, t, :] = H_freq[sc] @ X[sc, t] + n
        # Build noise: independent across (sc, t, antenna).
        noise = (
            np.random.randn(n_sc, n_slots, NL)
            + 1j * np.random.randn(n_sc, n_slots, NL)
        ) * noise_std / np.sqrt(2)

        # H_freq: (n_sc, NL, K) ; X: (n_sc, T_p+n_data, K) ; want Y: (n_sc, T_p+n_data, NL)
        Y = np.einsum('snk,stk->stn', H_freq, X) + noise  # (n_sc, n_slots, NL)

        # Per-antenna scaling (same rule as flat-fading data_gen.py:142-146).
        # The non_uniform_quantizer_scaled function expects axis 0 to be per-row
        # (per-antenna here), so reshape to (NL, n_sc * n_slots) for the SCALING=False
        # path and pass scale of shape (NL, 1).
        Y_NL_first = np.transpose(Y, (2, 0, 1)).reshape(NL, n_sc * n_slots)
        scale_per_ant = (np.sqrt(ls_coeff_eval)[:, None] / np.sqrt(2)
                         + noise_std / np.sqrt(2))  # (NL, 1)
        # Per-task codebook (bit-aware): pick from args.quantization_levels_all
        # when bit_aware=on, else fall back to the single args.quantization_levels.
        if getattr(args, 'bit_aware', False):
            q_lvls = args.quantization_levels_all[int(bits_per_task[ii]) - 1]
        else:
            q_lvls = args.quantization_levels
        if SCALING:
            Y_s = Y_NL_first / scale_per_ant
            Y_q_NL_first = non_uniform_quantizer(Y_s, q_lvls)
        else:
            Y_q_NL_first = non_uniform_quantizer_scaled(
                Y_NL_first, q_lvls, scale_per_ant
            )
        Y_q = np.transpose(Y_q_NL_first.reshape(NL, n_sc, n_slots), (1, 2, 0))

        X_batch.append(X)
        Y_batch.append(Y_q)
        MODs.append(np.ones((n_slots, 1)) * m_id)

    meta = {
        'pilot_sc_idx': pilot_sc_idx,
        'comb_spacing': int(args.comb_spacing),
        'n_pilot_sc': n_pilot_sc,
        'n_data_sc': n_sc - n_pilot_sc,
        'pdp_last': last_pdp,
        'ds_ns_per_task': ds_ns_per_task,
        'ts_ns': sample_period_ns(args.bandwidth_hz),
        'pilot_assignments': pilot_assignments,
        'bits_per_task': bits_per_task,
    }
    return X_batch, Y_batch, MODs, R_eval, meta


def batch_data_gen_unquantized_ofdm(
    batch_size, args,
    seed_example=0,
    cov_mats=None, L_mats=None, ls_coeffs=None,
    TESTING=False, train_ds_random=False,
):
    """OFDM-extended unquantized data generator.

    Same X / Y layout as `batch_data_gen_quantized_ofdm` (n_sc × n_slots × {K, NL}),
    but the Rx Y is the raw H · X + n signal — no scaling, no quantization.
    Used by the LMMSE baselines to: (1) compute Bussgang gain α and distortion via
    a quantized vs. unquantized comparison, and (2) run the b=∞ "no quantization"
    baseline.
    """
    np.random.seed(seed_example)
    rng = np.random.default_rng(seed_example)

    n_sc = int(args.n_sc)
    T_p = int(args.dimPilotMatrix)
    n_data = int(args.numofDataSymbols)
    n_slots = T_p + n_data
    NL = args.numofAnt * args.numofAP

    wh_matrix = walsh_hadamard_matrix(T_p)
    pilot_sc_idx = sparse_comb_indices(n_sc, int(args.comb_spacing))
    n_pilot_sc = len(pilot_sc_idx)

    if TESTING:
        id_rand = np.arange(0, len(cov_mats))
    else:
        id_rand = np.random.choice(np.arange(0, len(cov_mats)),
                                   size=batch_size, replace=False)
    R_eval = [cov_mats[i] for i in id_rand]
    L_eval = [L_mats[i] for i in id_rand]

    if TESTING or not train_ds_random:
        ds_ns_per_task = np.full(len(id_rand), float(args.delay_spread_ns))
    else:
        ds_ns_per_task = _draw_ds_per_task(args, len(id_rand), rng)

    H_freq_list = generate_ofdm_channels(L_eval, args,
                                         seed=int(seed_example) + 1,
                                         ds_ns_per_task=ds_ns_per_task)

    noise_std = np.sqrt((10 ** (args.noise_power_dB / 10.)))
    X_batch, Y_batch, MODs, pilot_assignments = [], [], [], []

    for ii in range(len(id_rand)):
        H_freq = H_freq_list[ii]
        K = H_freq.shape[-1]

        if args.n_reuse > 0:
            pilot_assignment = np.random.choice(np.arange(0, T_p), K, replace=False)
            pilot_assignment[-args.n_reuse - 1:] = pilot_assignment[-1]
        else:
            if args.pilot_contamination:
                pilot_assignment = np.random.choice(np.arange(0, T_p), K, replace=True)
            else:
                if T_p < K:
                    raise ValueError("dimPilotMatrix must be >= numofUE when no contamination")
                pilot_assignment = np.random.choice(np.arange(0, T_p), K, replace=False)
        pilot_assignments.append(pilot_assignment.copy())
        pilots_K = wh_matrix[pilot_assignment, :]

        X = np.zeros((n_sc, n_slots, K), dtype=np.complex128)
        pilot_block = np.transpose(pilots_K, (1, 0))
        X[pilot_sc_idx[:, None], np.arange(T_p)[None, :], :] = pilot_block[None, :, :]

        data_first, m_id = get_data_symbol(args, numofUE=K)
        X[0, T_p:, :] = data_first.T
        # Same byte-equivalent batched fill as in the quantized variant above.
        M = _M_BY_MOD_ID[m_id]
        syms_rest = np.random.randint(0, M, (n_sc - 1, K, n_data))
        x_rest = _batched_data_symbols(syms_rest, m_id)
        X[1:, T_p:, :] = np.transpose(x_rest, (0, 2, 1))

        noise = (
            np.random.randn(n_sc, n_slots, NL)
            + 1j * np.random.randn(n_sc, n_slots, NL)
        ) * noise_std / np.sqrt(2)
        Y = np.einsum('snk,stk->stn', H_freq, X) + noise  # raw, no quantization

        X_batch.append(X)
        Y_batch.append(Y)
        MODs.append(np.ones((n_slots, 1)) * m_id)

    meta = {
        'pilot_sc_idx': pilot_sc_idx,
        'comb_spacing': int(args.comb_spacing),
        'n_pilot_sc': n_pilot_sc,
        'n_data_sc': n_sc - n_pilot_sc,
        'ds_ns_per_task': ds_ns_per_task,
        'ts_ns': sample_period_ns(args.bandwidth_hz),
        'pilot_assignments': pilot_assignments,
    }
    return X_batch, Y_batch, MODs, R_eval, meta
