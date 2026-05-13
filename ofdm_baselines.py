"""OFDM-aware classical baselines for the cell-free ICL extension.

Four functions, all returning (mse_mean, mse_std, ser_mean, ser_std):

    genie_MMSE_ofdm                — oracle lower bound (true channel known)
    centralized_LMMSE_per_sc       — weak baseline: estimate per pilot SC,
                                     nearest-neighbor copy to data SCs
    centralized_LMMSE_per_prg      — strong baseline: aggregate pilot SCs
                                     within each PRG (assumes flat-within-PRG)
    centralized_LMMSE_block_bussgang — oracle joint LMMSE using analytic R_freq
                                       (uses true PDP for cross-SC weighting)

The Bussgang formula and channel-estimate / equalization machinery mirror
`testing.py:centralized_LMMSE` exactly so the OFDM baselines reduce to the
flat-fading baseline when n_sc=1 or DS→0.

Convention notes:
- `Rs_te[task]` shape (N, N, L, K) — per-AP per-UE spatial covariance.
- After block-diagonalization R_u[k][i] is shape (NL, NL).
- All-task channel sampling uses the existing `z @ L_chol` convention so
  Cov(H[sc, :, k]) = L_chol^H @ L_chol (identical to data_gen.py).
"""

import numpy as np
from scipy.linalg import block_diag

from data_gen import (
    walsh_hadamard_matrix,
    get_data_symbol,
    batch_data_gen_unquantized,
)
from ofdm_data_gen import batch_data_gen_quantized_ofdm, batch_data_gen_unquantized_ofdm
from ofdm_utils import (
    sample_period_ns,
    required_taps,
    exponential_pdp,
    sparse_comb_indices,
    prg_partition,
    freq_correlation_analytic,
)


# ---------------------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------------------

def _block_diag_per_ue(Rs_te_stack):
    """Convert Rs_te (..., N, N, L, K, B) into list-of-(NL,NL,B) per-UE block-diags.

    Returns: list of length K, each element is a list of length B of (NL,NL) matrices.
    """
    N, _, L, K, B = (Rs_te_stack.shape[0], Rs_te_stack.shape[1],
                     Rs_te_stack.shape[2], Rs_te_stack.shape[3], Rs_te_stack.shape[4])
    R_u = []
    for k in range(K):
        Rs_u = Rs_te_stack[:, :, :, k, :]  # (N, N, L, B)
        R_u_k = [block_diag(*[Rs_u[:, :, ll, i] for ll in range(L)])
                 for i in range(B)]
        R_u.append(R_u_k)
    return R_u  # K entries; each is a list-of-B (NL, NL) matrices


def _bussgang_calibration(args, cov_mats, L_mats, ls_coeffs, n_calib=None, seed=2**31):
    """Estimate scalar Bussgang gain α and distortion variance.

    Generates the quantized signal (SCALING=False, raw amplitude) and the
    unquantized reference at the SAME seed, so they share the same channel /
    pilots / data realization. The Bussgang decomposition is then:

        α            = E[y_q · y_u^*] / E[|y_u|^2]
        distortion   = E[|α · y_u - y_q|^2]
    """
    n = len(cov_mats) if n_calib is None else min(n_calib, len(cov_mats))
    Xq, Yq, _, _, _ = batch_data_gen_quantized_ofdm(
        n, args, seed_example=seed, cov_mats=cov_mats, L_mats=L_mats,
        ls_coeffs=ls_coeffs, TESTING=True, SCALING=False, train_ds_random=False,
    )
    Xu, Yu, _, _, _ = batch_data_gen_unquantized_ofdm(
        n, args, seed_example=seed, cov_mats=cov_mats, L_mats=L_mats,
        ls_coeffs=ls_coeffs, TESTING=True, train_ds_random=False,
    )
    yq_arr = np.stack(Yq, axis=0)  # (n, n_sc, n_slots, NL)
    yu_arr = np.stack(Yu, axis=0)
    NL = args.numofAnt * args.numofAP
    num = np.mean(yq_arr * np.conj(yu_arr))
    den = np.mean(np.abs(yu_arr) ** 2) + 1e-30
    alpha_scalar = num / den
    alpha = alpha_scalar * np.eye(NL)
    distortion = float(np.mean(np.abs(yu_arr * alpha_scalar - yq_arr) ** 2))
    return alpha, distortion


def _lmmse_channel_estimate_one_ue(R_u_per_task, alpha, distortion, noise_var,
                                   z_u_per_task, T_p_eff,
                                   collision_R_per_task, total_R_per_task):
    """Per-task LMMSE channel estimate for a single UE u.

    Mirrors testing.py:111-114 but with `T_p_eff` in place of `args.dimPilotMatrix` so
    we can plug in T_p (per-SC) or T_p · M (per-PRG).

    Args:
        R_u_per_task: list of (NL, NL)  — Σ for UE u (block-diag).
        alpha:         (NL, NL) Bussgang gain (scalar × I in our quantizer).
        distortion:    scalar.
        noise_var:     scalar.
        z_u_per_task:  list of (NL,) pilot-correlated observations.
        T_p_eff:       float, effective pilot length.
        collision_R_per_task: list of (NL, NL) Σ-sums over UEs sharing UE u's pilot.
        total_R_per_task:     list of (NL, NL) Σ over all UEs.

    Returns:
        h_hats:  (B, NL) complex
        Cs:      (B, NL, NL) residual covariance per task
    """
    B = len(R_u_per_task)
    NL = R_u_per_task[0].shape[0]
    I = np.eye(NL)
    h_hats = np.zeros((B, NL), dtype=np.complex128)
    Cs = np.zeros((B, NL, NL), dtype=np.complex128)
    a = alpha
    for i in range(B):
        Rs_sum = collision_R_per_task[i]
        Rs_tot = total_R_per_task[i]
        Psi = (a @ Rs_sum @ a.conj().T) * T_p_eff \
              + a @ (noise_var * I) @ a.conj().T \
              + distortion * (noise_var * I + Rs_tot)
        Psi_inv = np.linalg.inv(Psi)
        h_hat = np.sqrt(T_p_eff) * R_u_per_task[i] @ a.conj().T @ Psi_inv @ z_u_per_task[i]
        h_hats[i, :] = h_hat
        Cs[i, :, :] = R_u_per_task[i] - T_p_eff * R_u_per_task[i] @ a.conj().T \
                      @ Psi_inv @ a @ R_u_per_task[i]
    return h_hats, Cs


def _equalize_at_sc(h_hats_per_ue_at_sc, Cs_per_ue_at_sc, y_data_at_sc, noise_var):
    """LMMSE combiner + equalize at one SC, for all UEs.

    Args:
        h_hats_per_ue_at_sc: list of K arrays, each (B, NL)
        Cs_per_ue_at_sc:     list of K arrays, each (B, NL, NL)
        y_data_at_sc:        (B, NL) complex Rx at the data slot of this SC
        noise_var:           scalar
    Returns:
        x_hat: (B, K) complex
    """
    B, NL = y_data_at_sc.shape
    K = len(h_hats_per_ue_at_sc)
    I = np.eye(NL)
    x_hat = np.zeros((B, K), dtype=np.complex128)
    for i in range(B):
        sum_inner = np.zeros((NL, NL), dtype=np.complex128)
        sum_C = np.zeros((NL, NL), dtype=np.complex128)
        for k in range(K):
            hk = h_hats_per_ue_at_sc[k][i, :, None]  # (NL, 1)
            sum_inner = sum_inner + hk @ hk.conj().T
            sum_C = sum_C + Cs_per_ue_at_sc[k][i]
        Mmat = sum_inner + sum_C + noise_var * I
        Minv = np.linalg.inv(Mmat)
        for k in range(K):
            hk = h_hats_per_ue_at_sc[k][i, :]  # (NL,)
            comb = Minv @ hk
            x_hat[i, k] = np.conj(comb) @ y_data_at_sc[i, :]
    return x_hat


# ---------------------------------------------------------------------------
# Common preamble: build per-task pilot correlations, R_u, collisions
# ---------------------------------------------------------------------------

def _prepare_estimation_inputs(args, Xs, Ys, Rs_te_list):
    """Compute per-task per-UE quantities needed by every LMMSE variant.

    Returns dict with:
        n_te, K, NL, n_sc, T_p, n_pilot_sc, pilot_sc_idx
        R_u                — list len K of list len B of (NL, NL)
        pilot_assignment   — (B, K) int matrix
        collision_id       — list len B of list len K of np.array
        Rs_u_sum_per_k     — dict: ue_idx -> list len B of (NL, NL)
        Rs_u_tot_per_k     — list len B of (NL, NL)
        z_per_sc_per_ue    — dict (sc, ue) -> list len B of (NL,)
        y_data             — (B, n_sc, NL) Rx at data slot t = T_p
        x_data_truth       — (B, n_sc, K) ground-truth data symbols at slot T_p
    """
    B = len(Xs)
    n_sc = int(args.n_sc)
    T_p = int(args.dimPilotMatrix)
    n_data = int(args.numofDataSymbols)
    K = Xs[0].shape[-1]
    NL = args.numofAnt * args.numofAP

    pilot_sc_idx = sparse_comb_indices(n_sc, int(args.comb_spacing))
    n_pilot_sc = len(pilot_sc_idx)

    # Stack per-task arrays for vectorized operations.
    X = np.stack(Xs, axis=0)  # (B, n_sc, T_p+n_data, K)
    Y = np.stack(Ys, axis=0)  # (B, n_sc, T_p+n_data, NL)

    # Build R_u (block-diag per UE per task).
    Rs_te_stack = np.stack(Rs_te_list, axis=-1)  # (N, N, L, K, B)
    R_u = _block_diag_per_ue(Rs_te_stack)        # K-list of B-list of (NL, NL)

    # Pilot assignment per task: identify which T_p row of WH matrix each UE used.
    # Pilots on pilot SCs are X[b, pilot_sc[0], 0:T_p, k] (shape (T_p,)) and identical across SCs.
    wh = walsh_hadamard_matrix(T_p)  # (T_p, T_p) complex ±1 / sqrt(T_p)?
    # Each UE k transmits one row of wh; recover index by argmax of |inner product|.
    sample_sc = pilot_sc_idx[0]
    pilot_blocks = X[:, sample_sc, :T_p, :]  # (B, T_p, K)
    # Row-level pilot vector for UE k: pilot_blocks[b, :, k]
    pilot_assignment = np.zeros((B, K), dtype=np.int64)
    for b in range(B):
        for k in range(K):
            corr = wh.conj() @ pilot_blocks[b, :, k]  # (T_p,)
            pilot_assignment[b, k] = int(np.argmax(np.abs(corr)))

    # Collision lookup: which UEs share UE k's pilot in task b.
    collision_id = []
    for b in range(B):
        col_b = []
        for k in range(K):
            same = np.where(pilot_assignment[b, :] == pilot_assignment[b, k])[0]
            col_b.append(same)
        collision_id.append(col_b)

    # Per-UE collision-summed and total Σ.
    Rs_u_sum_per_k = {k: [None] * B for k in range(K)}
    Rs_u_tot_per_k = [None] * B
    for b in range(B):
        Rs_u_tot_per_k[b] = sum(R_u[v][b] for v in range(K))
        for k in range(K):
            Rs_u_sum_per_k[k][b] = sum(R_u[v][b] for v in collision_id[b][k])

    # Pilot correlations z_u^{sc} per (SC, UE, task).
    # z_u^{sc} = (1/sqrt(T_p)) · Y_pilot[b, sc, :T_p, :].T @ pilot_u^*
    # pilot_u of UE k at task b = wh[pilot_assignment[b, k]]  shape (T_p,)
    z_per = {}
    for sc in pilot_sc_idx:
        for k in range(K):
            zlist = [None] * B
            for b in range(B):
                p_u = wh[pilot_assignment[b, k]]
                y_pilot_sc = Y[b, sc, :T_p, :]  # (T_p, NL)
                zlist[b] = y_pilot_sc.T @ p_u.conj() / np.sqrt(T_p)
            z_per[(int(sc), k)] = zlist

    # y_data: data slot is t = T_p (assuming numofDataSymbols=1).
    y_data = Y[:, :, T_p, :]                   # (B, n_sc, NL)
    x_data_truth = X[:, :, T_p, :]             # (B, n_sc, K)

    return {
        'B': B, 'K': K, 'NL': NL, 'n_sc': n_sc, 'T_p': T_p,
        'n_pilot_sc': n_pilot_sc, 'pilot_sc_idx': pilot_sc_idx,
        'R_u': R_u, 'pilot_assignment': pilot_assignment,
        'collision_id': collision_id,
        'Rs_u_sum_per_k': Rs_u_sum_per_k,
        'Rs_u_tot_per_k': Rs_u_tot_per_k,
        'z_per': z_per,
        'y_data': y_data, 'x_data_truth': x_data_truth,
    }


def _gen_test_batch(args, Rs_te, UNQUANTIZED=False, seed=2**32 - 1):
    """Build cov / Cholesky / ls inputs and run batch_data_gen_quantized_ofdm.

    Mirrors testing.py:67-77 but for OFDM. Always returns the quantized batch and
    (if UNQUANTIZED) also a 16-bit-codebook reference for Bussgang calibration.
    """
    R_flat = [
        np.stack(
            [block_diag(*[r[:, :, k, i] for k in range(0, r.shape[2])])
             for i in range(0, r.shape[3])],
            axis=-1
        )
        for r in Rs_te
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
    if UNQUANTIZED:
        Xs, Ys, Ms, Rs, meta = batch_data_gen_unquantized_ofdm(
            len(Rs_te), args, seed_example=seed,
            cov_mats=Rs_te, L_mats=L_mats, ls_coeffs=ls_coeffs,
            TESTING=True, train_ds_random=False,
        )
        alpha = np.eye(args.numofAnt * args.numofAP)
        distortion = 0.0
    else:
        Xs, Ys, Ms, Rs, meta = batch_data_gen_quantized_ofdm(
            len(Rs_te), args, seed_example=seed,
            cov_mats=Rs_te, L_mats=L_mats, ls_coeffs=ls_coeffs,
            TESTING=True, SCALING=False, train_ds_random=False,
        )
        alpha, distortion = _bussgang_calibration(
            args, cov_mats=Rs_te, L_mats=L_mats, ls_coeffs=ls_coeffs,
            n_calib=len(Rs_te), seed=seed,
        )
    return Xs, Ys, Ms, Rs, meta, alpha, distortion


# ---------------------------------------------------------------------------
# Genie MMSE (true H known)
# ---------------------------------------------------------------------------

def genie_MMSE_ofdm(args, Rs_te, UNQUANTIZED=False, seed=2**32 - 1,
                    return_per_task=False):
    """Oracle: equalize using the true frequency-domain channel.

    return_per_task=True returns (B,) per-task MSE for robust outside-function
    aggregation (median / trimmed mean).
    """
    Xs, Ys, _, _, meta, _, _ = _gen_test_batch(args, Rs_te, UNQUANTIZED=UNQUANTIZED, seed=seed)
    pre = _prepare_estimation_inputs(args, Xs, Ys, Rs_te)
    B, K, NL, n_sc, T_p = pre['B'], pre['K'], pre['NL'], pre['n_sc'], pre['T_p']
    noise_var = 10 ** (args.noise_power_dB / 10.)
    I = np.eye(NL)
    # Recover H by re-sampling from ofdm_data_gen with same seed_example=seed_example+1
    # — simpler: call generate_ofdm_channels deterministically.
    from ofdm_data_gen import generate_ofdm_channels
    R_flat = [
        np.stack(
            [block_diag(*[r[:, :, kk, i] for kk in range(0, r.shape[2])])
             for i in range(0, r.shape[3])], axis=-1
        )
        for r in Rs_te
    ]
    L_mats = [
        np.stack(
            [np.linalg.cholesky(r[:, :, i].astype(np.complex128) + 1e-12 * np.eye(r.shape[0]))
             for i in range(0, r.shape[2])], axis=-1
        )
        for r in R_flat
    ]
    H_freq_list = generate_ofdm_channels(L_mats, args, seed=int(seed) + 1)
    # H[b]: (n_sc, NL, K). Equalize at every SC at slot T_p.
    x_hat_all = np.zeros((B, n_sc, K), dtype=np.complex128)
    y_data = pre['y_data']  # (B, n_sc, NL)
    for sc in range(n_sc):
        H_sc = np.stack([H_freq_list[b][sc, :, :] for b in range(B)], axis=0)  # (B, NL, K)
        for b in range(B):
            Hb = H_sc[b]                                  # (NL, K)
            inner = Hb @ Hb.conj().T + noise_var * I       # (NL, NL)
            inv = np.linalg.inv(inner)
            comb = inv @ Hb                               # (NL, K)
            x_hat_all[b, sc, :] = comb.conj().T @ y_data[b, sc, :]
    truth = pre['x_data_truth']
    err2 = np.abs(x_hat_all - truth) ** 2
    if return_per_task:
        return err2.mean(axis=(1, 2))  # (B,)
    return float(err2.mean()), float(err2.std()), 0.0, 0.0


# ---------------------------------------------------------------------------
# Per-SC LMMSE (weak baseline)
# ---------------------------------------------------------------------------

def centralized_LMMSE_per_sc(args, Rs_te, UNQUANTIZED=False, seed=2**32 - 1):
    """Per-SC LMMSE: estimate channel at each pilot SC, copy to nearest data SC.

    Each pilot SC k contributes one independent LMMSE estimate using only its
    own T_p pilot samples. Data SCs inherit the estimate of their nearest pilot
    SC (zero-order hold across freq).
    """
    Xs, Ys, _, _, meta, alpha, distortion = _gen_test_batch(
        args, Rs_te, UNQUANTIZED=UNQUANTIZED, seed=seed
    )
    pre = _prepare_estimation_inputs(args, Xs, Ys, Rs_te)
    B, K, NL, n_sc, T_p = pre['B'], pre['K'], pre['NL'], pre['n_sc'], pre['T_p']
    pilot_sc_idx = pre['pilot_sc_idx']
    noise_var = 10 ** (args.noise_power_dB / 10.)
    R_u = pre['R_u']
    Rs_u_tot = pre['Rs_u_tot_per_k']

    # Per pilot SC, LMMSE estimate per UE.
    h_hats_at_sc = {sc: [None] * K for sc in pilot_sc_idx.tolist()}
    Cs_at_sc = {sc: [None] * K for sc in pilot_sc_idx.tolist()}
    for sc in pilot_sc_idx.tolist():
        for k in range(K):
            h_k, C_k = _lmmse_channel_estimate_one_ue(
                R_u_per_task=R_u[k],
                alpha=alpha, distortion=distortion, noise_var=noise_var,
                z_u_per_task=pre['z_per'][(sc, k)],
                T_p_eff=float(T_p),
                collision_R_per_task=pre['Rs_u_sum_per_k'][k],
                total_R_per_task=Rs_u_tot,
            )
            h_hats_at_sc[sc][k] = h_k
            Cs_at_sc[sc][k] = C_k

    # Nearest pilot SC for every SC.
    pilot_arr = np.asarray(pilot_sc_idx, dtype=np.int64)
    nearest = np.zeros(n_sc, dtype=np.int64)
    for sc in range(n_sc):
        nearest[sc] = int(pilot_arr[np.argmin(np.abs(pilot_arr - sc))])

    # Equalize per SC at the data slot.
    truth = pre['x_data_truth']
    y_data = pre['y_data']
    x_hat_all = np.zeros((B, n_sc, K), dtype=np.complex128)
    for sc in range(n_sc):
        sc_src = int(nearest[sc])
        x_hat_all[:, sc, :] = _equalize_at_sc(
            [h_hats_at_sc[sc_src][k] for k in range(K)],
            [Cs_at_sc[sc_src][k] for k in range(K)],
            y_data[:, sc, :], noise_var,
        )
    err2 = np.abs(x_hat_all - truth) ** 2
    return float(err2.mean()), float(err2.std()), 0.0, 0.0


# ---------------------------------------------------------------------------
# Per-PRG LMMSE (strong baseline)
# ---------------------------------------------------------------------------

def centralized_LMMSE_per_prg(args, Rs_te, UNQUANTIZED=False, seed=2**32 - 1,
                              return_per_task=False):
    """Per-PRG LMMSE: aggregate pilot SCs within each PRG.

    Treats the channel as flat within a PRG. Aggregates pilot-correlated
    observations z across the M_p pilot SCs in the PRG, giving an effective
    pilot length T_p · M_p, and estimates one channel per PRG. The estimate is
    applied to all SCs in the PRG (pilot AND data).

    When return_per_task=True, returns the (B,) per-task mean-MSE vector so the
    caller can compute robust statistics (median, trimmed mean) outside this
    function — useful when LMMSE matrix inversion is ill-conditioned for a few
    pathological cov realizations and would otherwise blow up the plain mean.
    """
    Xs, Ys, _, _, meta, alpha, distortion = _gen_test_batch(
        args, Rs_te, UNQUANTIZED=UNQUANTIZED, seed=seed
    )
    pre = _prepare_estimation_inputs(args, Xs, Ys, Rs_te)
    B, K, NL, n_sc, T_p = pre['B'], pre['K'], pre['NL'], pre['n_sc'], pre['T_p']
    pilot_sc_idx = pre['pilot_sc_idx']
    noise_var = 10 ** (args.noise_power_dB / 10.)
    R_u = pre['R_u']
    Rs_u_tot = pre['Rs_u_tot_per_k']

    parts = prg_partition(n_sc, int(args.prg_size))

    # For each PRG: aggregate pilot SCs that fall inside it.
    h_per_prg = []  # list len(parts) of K-list of (B, NL)
    C_per_prg = []  # list len(parts) of K-list of (B, NL, NL)
    for (lo, hi) in parts:
        pilots_in_prg = [int(s) for s in pilot_sc_idx if lo <= s < hi]
        M = len(pilots_in_prg)
        h_k_list = [None] * K
        C_k_list = [None] * K
        if M == 0:
            # No pilot SC in this PRG (only happens when comb_spacing > prg_size).
            # Fall back to nearest-PRG estimate later (or use total-Σ prior here).
            for k in range(K):
                # h_hat = 0 with prior-only residual = R_u itself.
                h_k_list[k] = np.zeros((B, NL), dtype=np.complex128)
                C_k_list[k] = np.stack([R_u[k][i] for i in range(B)], axis=0)
        else:
            T_p_eff = float(T_p * M)
            for k in range(K):
                # z_eff = (1/sqrt(M)) * sum_{s in pilots_in_prg} z_u^{s}
                z_eff = []
                for i in range(B):
                    z_sum = sum(pre['z_per'][(s, k)][i] for s in pilots_in_prg)
                    z_eff.append(z_sum / np.sqrt(M))
                h_k, C_k = _lmmse_channel_estimate_one_ue(
                    R_u_per_task=R_u[k],
                    alpha=alpha, distortion=distortion, noise_var=noise_var,
                    z_u_per_task=z_eff,
                    T_p_eff=T_p_eff,
                    collision_R_per_task=pre['Rs_u_sum_per_k'][k],
                    total_R_per_task=Rs_u_tot,
                )
                h_k_list[k] = h_k
                C_k_list[k] = C_k
        h_per_prg.append(h_k_list)
        C_per_prg.append(C_k_list)

    # Equalize each SC using its PRG's estimate.
    truth = pre['x_data_truth']
    y_data = pre['y_data']
    x_hat_all = np.zeros((B, n_sc, K), dtype=np.complex128)
    for prg_idx, (lo, hi) in enumerate(parts):
        h_list = h_per_prg[prg_idx]
        C_list = C_per_prg[prg_idx]
        for sc in range(lo, hi):
            x_hat_all[:, sc, :] = _equalize_at_sc(
                h_list, C_list, y_data[:, sc, :], noise_var,
            )
    err2 = np.abs(x_hat_all - truth) ** 2
    if return_per_task:
        return err2.mean(axis=(1, 2))  # (B,)
    return float(err2.mean()), float(err2.std()), 0.0, 0.0


# ---------------------------------------------------------------------------
# Block-Bussgang oracle (joint LMMSE across all pilot SCs)
# ---------------------------------------------------------------------------

def centralized_LMMSE_block_bussgang(args, Rs_te, UNQUANTIZED=False, seed=2**32 - 1):
    """Joint LMMSE across all pilot SCs using analytic R_freq for cross-SC weighting.

    "Oracle" because it uses the TRUE PDP (`args.delay_spread_ns`) to compute
    the freq-domain autocorrelation R_freq[Δk]. This gives the optimal classical
    estimator under the assumption of separable freq×spatial channel covariance
    Cov(H[k_i, :, u], H[k_j, :, u]) = R_freq[k_i - k_j] · R_u.
    """
    Xs, Ys, _, _, meta, alpha, distortion = _gen_test_batch(
        args, Rs_te, UNQUANTIZED=UNQUANTIZED, seed=seed
    )
    pre = _prepare_estimation_inputs(args, Xs, Ys, Rs_te)
    B, K, NL, n_sc, T_p = pre['B'], pre['K'], pre['NL'], pre['n_sc'], pre['T_p']
    pilot_sc_idx = pre['pilot_sc_idx']
    noise_var = 10 ** (args.noise_power_dB / 10.)
    R_u = pre['R_u']
    Rs_u_tot = pre['Rs_u_tot_per_k']
    Rs_u_sum_per_k = pre['Rs_u_sum_per_k']

    # Analytic R_freq[Δk] (one-sided 1D vector of length n_sc).
    ts_ns = sample_period_ns(args.bandwidth_hz)
    rho = freq_correlation_analytic(
        n_sc=n_sc, ds_ns=float(args.delay_spread_ns), ts_ns=ts_ns,
    )

    # M_p × M_p freq-correlation block restricted to pilot SCs.
    # Convention: Cov(H[k_i], H[k_j]) = R_freq[k_i - k_j] · R_u  (Hermitian since
    # R_freq[-d] = R_freq[d]^*), so Rho[i, j] = rho[k_i - k_j].
    M_p = len(pilot_sc_idx)
    Rho = np.zeros((M_p, M_p), dtype=np.complex128)
    for i, ki in enumerate(pilot_sc_idx):
        for j, kj in enumerate(pilot_sc_idx):
            d = (int(ki) - int(kj)) % n_sc
            Rho[i, j] = rho[d]

    a = alpha
    I = np.eye(NL, dtype=np.complex128)

    truth = pre['x_data_truth']
    y_data = pre['y_data']
    x_hat_all = np.zeros((B, n_sc, K), dtype=np.complex128)

    # For each task, build the joint Psi block-matrix (M_p · NL, M_p · NL) once.
    for b in range(B):
        # Joint Psi for UE k (depends on collisions via Rs_u_sum_per_k[k][b]).
        # Channel covariance block (j,j') ⊗ R_u: assume one Σ_u (R_u[k][b])
        # is the spatial covariance for UE u. Across pilot SCs we use Rho[i,j] · Σ_u.
        # Pilot energy contribution: a · (Rho ⊗ Rs_sum[u]) · a^* · T_p
        # Noise contribution:        a · (I_M ⊗ noise·I) · a^* (block-diag)
        # Distortion contribution:   distortion · (I_M ⊗ (noise·I + Σ_tot))
        h_per_sc_per_ue = {sc: {} for sc in range(n_sc)}
        C_per_sc_per_ue = {sc: {} for sc in range(n_sc)}
        for k in range(K):
            Rs_sum = Rs_u_sum_per_k[k][b]
            Rs_tot = Rs_u_tot[b]
            # Block matrices using Kronecker identity:
            # (Rho ⊗ Rs_sum) is (M_p·NL, M_p·NL) but huge. Use blockwise inversion via
            # eigendecomp of Rho is overkill; just build it explicitly when M_p is small.
            Sigma_pilot = (np.kron(Rho, a @ Rs_sum @ a.conj().T) * T_p
                           + np.kron(np.eye(M_p), a @ (noise_var * I) @ a.conj().T)
                           + distortion * np.kron(np.eye(M_p), noise_var * I + Rs_tot))
            Sigma_pilot_inv = np.linalg.inv(Sigma_pilot)

            # Stack z observations across pilot SCs.
            z_stack = np.concatenate([pre['z_per'][(int(s), k)][b] for s in pilot_sc_idx])

            # Cross-cov between target H[sc, :, k] and pilot stack:
            # cov_cross[sc] = sqrt(T_p) · (rho[sc - pilot_idx])^* ⊗ R_u[k][b] · a^*
            # Then h_hat[sc] = cov_cross[sc] · Sigma_pilot_inv · z_stack
            R_uk = R_u[k][b]
            for sc in range(n_sc):
                # Cov(H[sc], z^{k_i}) = sqrt(T_p) · R_freq[sc - k_i] · R_u · α^H
                rho_vec = np.array([rho[(sc - int(s)) % n_sc] for s in pilot_sc_idx])
                cross = np.sqrt(T_p) * np.kron(rho_vec[None, :], R_uk @ a.conj().T)
                # (NL, M_p · NL)
                h_hat_sc = cross @ Sigma_pilot_inv @ z_stack
                h_per_sc_per_ue[sc][k] = h_hat_sc
                # Residual covariance:
                C_sc = R_uk - cross @ Sigma_pilot_inv @ cross.conj().T
                C_per_sc_per_ue[sc][k] = C_sc

        # Equalize this task at every SC.
        for sc in range(n_sc):
            h_list = [h_per_sc_per_ue[sc][k][None, :] for k in range(K)]      # each (1, NL)
            C_list = [C_per_sc_per_ue[sc][k][None, :, :] for k in range(K)]   # each (1, NL, NL)
            x_hat_b_sc = _equalize_at_sc(
                h_list, C_list, y_data[b:b+1, sc, :], noise_var,
            )
            x_hat_all[b, sc, :] = x_hat_b_sc[0]

    err2 = np.abs(x_hat_all - truth) ** 2
    return float(err2.mean()), float(err2.std()), 0.0, 0.0
