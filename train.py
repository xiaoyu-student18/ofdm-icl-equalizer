import os
import contextlib
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import IterableDataset, DataLoader, get_worker_info
from data_gen import batch_data_gen_quantized, generate_covariance_matrices
import time
from scipy.linalg import block_diag
from ofdm_utils import sparse_comb_indices
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Module-level AMP toggle. Set by trainNetworkOFDM via args.use_amp before the
# training loop starts; train_step/val_step read it to wrap forward+loss in a
# bfloat16 autocast block. Backward stays in fp32 (autograd handles dtypes),
# so no GradScaler is needed for bf16.
_USE_AMP = False


def _amp_ctx():
    if _USE_AMP and device.type == 'cuda':
        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _to_device(arr_list):
    """Stack a list of numpy arrays and ship to `device`.

    Uses torch.from_numpy (zero-copy view) + pin_memory + non_blocking transfer
    when CUDA is available, so the host-to-device copy overlaps with the next
    DataLoader worker producing the next epoch's data.
    """
    t = torch.from_numpy(np.stack(arr_list, axis=0)).float()
    if device.type == 'cuda':
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


def train_step(model, ys_batch, xs_batch, optimizer):
    model.train()
    ys = _to_device(ys_batch)
    xs = _to_device(xs_batch)
    optimizer.zero_grad(set_to_none=True)
    with _amp_ctx():
        output = model(ys, xs)
        loss = mean_data_squared_error(output, xs)
    # Cast loss back to fp32 before backward to avoid bf16 underflow in reductions.
    loss = loss.float()
    loss.backward()
    optimizer.step()
    return loss.detach().item(), output.detach()


def val_step(model, ys_batch, xs_batch):
    model.eval()
    ys = _to_device(ys_batch)
    xs = _to_device(xs_batch)
    with _amp_ctx():
        output = model(ys, xs)
        norm_err = mean_data_squared_error(output, xs)
    return norm_err.float().detach().item()

def mean_data_squared_error(xs_pred, xs):
    """MSE at the data slot.

    Supports both:
      flat-fading 3D inputs (B, T_p+1, 2)         → loss at xs[:, -1, :]
      OFDM       4D inputs (B, N_sc, T_p+1, 2)    → loss at xs[:, :, -1, :], avg over N_sc
    """
    err = xs - xs_pred
    if err.dim() == 4:
        # OFDM: pick data slot (last on T axis) for every SC.
        norm_err = torch.norm(err[:, :, -1, :], dim=-1)
    else:
        norm_err = torch.norm(err[:, -1:, :], dim=2)
    return norm_err.square().mean()

def complex_to_vec(X):
    "Converts complex matrix to real vector"
    real=np.real(X)
    imag=np.imag(X)
    X_vec = np.concatenate([np.real(X) , np.imag(X) ], axis=1)
    X_vec[:,0:-1:2]=real
    X_vec[:,1::2] = imag
    return X_vec


def sinusoidal_bit_embed(bits_arr):
    """Map bits in {1..8} to a (B, 4) sinusoidal feature vector.

    Encoding: [sin(b*pi/16), cos(b*pi/16), sin(b*pi/4), cos(b*pi/4)].
    Preserves bit ordinality (neighbouring bits map to nearby features) and
    keeps every entry within [-1, 1]. Used as the per-task bit prompt feature
    for the bit-aware universal ICL model.
    """
    b = np.asarray(bits_arr, dtype=np.float32)
    return np.stack([
        np.sin(b * np.pi / 16),
        np.cos(b * np.pi / 16),
        np.sin(b * np.pi / 4),
        np.cos(b * np.pi / 4),
    ], axis=-1)

def LS_ICL_token_processing(X,Y,M,R,args):
    "Prompt processing using large scale fading information"
    R_flat = [np.stack([np.diag(block_diag(*[r[:, :, k, i] for k in range(0, r.shape[2])])) for i in range(0, r.shape[3])], axis=0) for r in R]
    pilots = [np.real(x[:-1, :]) for x in X]
    n_col = [[np.where(np.sum(np.abs(p - p[:, i:i + 1]), axis=0) == 0)[0].tolist() for i in range(p.shape[-1])] for p in pilots]
    [[n[i].remove(i) for i in range(len(n))] for n in n_col]
    [[n[i].insert(0, i) for i in range(len(n))] for n in n_col]
    add_token = [np.stack([np.real(np.pad(r[np.asarray(id), :], ((0, args.numofUE_max - len(id)), (0, 0)))) for id in n], axis=0) for n, r in zip(n_col, R_flat)]
    X, Y = [complex_to_vec(x) for x in X], [complex_to_vec(y) for y in Y]
    if args.modulationAware:
        Y = [np.concatenate((y, m), axis=1) for y, m in zip(Y, M)]
    tk_length = np.max([Y[0].shape[-1], add_token[0].shape[-1]])
    Y = [np.pad(y, ((0, 0), (0, tk_length - y.shape[-1]))) for y in Y]
    add_token = [np.pad(y, ((0, 0), (0, 0), (0, tk_length - y.shape[-1]))) for y in add_token]
    Y = np.concatenate([np.stack([y for _ in range(0, int(t.shape[0]))], axis=0) for y, t in zip(Y, add_token)], axis=0)
    x = np.concatenate([np.stack([x[:, i * 2:(i + 1) * 2] for i in range(0, int(x.shape[-1] / 2))], axis=0) for x in X], axis=0)
    add_token = np.concatenate(add_token, axis=0)
    y = np.concatenate((add_token, Y), axis=1)
    return x,y

def OFDM_axial_token_processing(X, Y, M, R, args, meta=None):
    """Build (xs, ys) batch tensors for TransformerModel_OFDM_Axial.

    Mirrors LS_ICL_token_processing's per-UE row expansion (one row per
    (task, UE) pair) but organizes y on a (N_sc × (T_p+1)) grid and keeps
    per-SC x per UE on its own (N_sc × (T_p+1)) grid.

    Args (data shapes):
        X: list of length B of (n_sc, T_p+n_data, K) complex Tx symbols
        Y: list of length B of (n_sc, T_p+n_data, NL) complex Rx (quantized)
        M: list of length B of (T_p+n_data, 1) modulation id (scalar)
        R: list of length B of (N, N, L, K) spatial covariance per (AP, UE)
        meta: dict from batch_data_gen_quantized_ofdm. When args.bit_aware is
              True and meta['bits_per_task'] is present, the per-task bit value
              is appended as a 4-d sinusoidal feature to both the per-SC y
              tokens and the LS-CSI task tokens (last 4 dims of D_y).

    Returns:
        xs: (K_total, n_sc, T_p+n_data, 2) real — single-UE Tx (real/imag)
        ys: (K_total, n_task + n_sc·(T_p+n_data), D_y) real
            (task tokens prepended; per-SC y in row-major (sc, t) order)

    Conventions:
    - Pilot collisions are inferred from any pilot SC (we use the first).
    - Task tokens are padded to D_y (=2NL + modAware [+ 4 if bit_aware]) so the
      model's read_in Linear accepts a single dim. Padding is on the trailing
      dimension; bit feature occupies the last 4 dims (broadcast within task).
    - All-zero pilot rows in data-SCs are kept (model handles them via cross-SC
      attention).
    """
    n_sc = int(args.n_sc)
    T_p = int(args.dimPilotMatrix)
    n_data = int(args.numofDataSymbols)
    n_slots = T_p + n_data
    NL = args.numofAnt * args.numofAP
    n_task = int(args.numofUE_max)

    # ---- LS-CSI vector per (task, UE) ----
    # R_flat[task]: (K, NL) real — diagonal of the block-diag spatial cov
    R_flat = [
        np.stack(
            [np.diag(block_diag(*[r[:, :, k, i] for k in range(0, r.shape[2])]))
             for i in range(0, r.shape[3])],
            axis=0
        )
        for r in R
    ]

    # ---- Pilot collisions per task ----
    # Use any pilot SC's pilot block (here: the first). pilots[t]: (T_p, K)
    pilot_sc_first = int(sparse_comb_indices(n_sc, int(args.comb_spacing))[0])
    pilots = [np.real(x[pilot_sc_first, :T_p, :]) for x in X]
    n_col = [
        [np.where(np.sum(np.abs(p - p[:, i:i + 1]), axis=0) == 0)[0].tolist()
         for i in range(p.shape[-1])]
        for p in pilots
    ]
    # Original convention (LS_ICL_token_processing): self-UE first in the list.
    [[n[i].remove(i) for i in range(len(n))] for n in n_col]
    [[n[i].insert(0, i) for i in range(len(n))] for n in n_col]

    # Per-task task tokens: (K, n_task, NL) — colliding UEs' LS-CSI, padded to n_task.
    add_token_per_task = [
        np.stack(
            [np.real(np.pad(r[np.asarray(id), :],
                            ((0, n_task - len(id)), (0, 0))))
             for id in n],
            axis=0
        )
        for n, r in zip(n_col, R_flat)
    ]

    # ---- Y (n_sc, T_p+n_data, NL) complex → (n_sc, T_p+n_data, 2NL) real ----
    Y_real = []
    for y in Y:
        # complex_to_vec expects (T, K)-shaped input. Loop per SC.
        yr = np.stack([complex_to_vec(y[sc]) for sc in range(n_sc)], axis=0)
        Y_real.append(yr)  # (n_sc, T_p+n_data, 2NL)

    if args.modulationAware:
        Y_real = [
            np.concatenate(
                [y, np.broadcast_to(m[None, :, :], (n_sc, n_slots, 1))],
                axis=-1
            )
            for y, m in zip(Y_real, M)
        ]

    D_y_pre_bit = Y_real[0].shape[-1]  # 2NL [+ 1]
    # Pad task tokens to the pre-bit width (NL -> D_y_pre_bit).
    add_token_padded = [
        np.pad(tk, ((0, 0), (0, 0), (0, D_y_pre_bit - tk.shape[-1])))
        for tk in add_token_per_task
    ]

    # ---- Bit-aware prompt feature (last 4 dims, broadcast within task) ----
    bit_feat = None
    if getattr(args, 'bit_aware', False) and meta is not None \
            and 'bits_per_task' in meta:
        bit_feat = sinusoidal_bit_embed(meta['bits_per_task'])  # (B, 4)
        if getattr(args, 'suppress_bit_token', False):
            bit_feat = np.zeros_like(bit_feat)
        Y_real_with_bit = []
        for ii, y in enumerate(Y_real):
            bf = np.broadcast_to(
                bit_feat[ii][None, None, :], (n_sc, n_slots, 4)
            ).astype(y.dtype, copy=False)
            Y_real_with_bit.append(np.concatenate([y, bf], axis=-1))
        Y_real = Y_real_with_bit

        tk_with_bit = []
        for ii, tk in enumerate(add_token_padded):
            K_ii = tk.shape[0]
            bf = np.broadcast_to(
                bit_feat[ii][None, None, :], (K_ii, n_task, 4)
            ).astype(tk.dtype, copy=False)
            tk_with_bit.append(np.concatenate([tk, bf], axis=-1))
        add_token_padded = tk_with_bit

    D_y = Y_real[0].shape[-1]  # 2NL [+ 1] [+ 4 if bit_aware]

    # ---- X (n_sc, T_p+n_data, K) complex → per-UE (n_sc, T_p+n_data, 2) real ----
    X_per_ue_per_task = []
    for x in X:
        K = x.shape[-1]
        per_ue = []
        for ue in range(K):
            xv = np.stack(
                [complex_to_vec(x[sc, :, ue:ue + 1]) for sc in range(n_sc)],
                axis=0
            )  # (n_sc, T_p+n_data, 2)
            per_ue.append(xv)
        X_per_ue_per_task.append(np.stack(per_ue, axis=0))  # (K, n_sc, T_p+n_data, 2)

    # ---- Build per-UE-row batch ----
    xs_rows, ys_rows = [], []
    for y_real, tk_padded, xs_per_ue in zip(Y_real, add_token_padded, X_per_ue_per_task):
        K = xs_per_ue.shape[0]
        # Flatten Y per task to (n_sc * (T_p+n_data), D_y) — row-major (sc, t).
        y_flat = y_real.reshape(n_sc * n_slots, D_y)
        for ue in range(K):
            tk_ue = tk_padded[ue]                     # (n_task, D_y)
            y_row = np.concatenate([tk_ue, y_flat], axis=0)  # (n_task + n_sc·(T+n_data), D_y)
            ys_rows.append(y_row)
            xs_rows.append(xs_per_ue[ue])             # (n_sc, T+n_data, 2)

    xs = np.stack(xs_rows, axis=0)  # (K_total, n_sc, T+n_data, 2)
    ys = np.stack(ys_rows, axis=0)  # (K_total, n_task + n_sc·(T+n_data), D_y)
    return xs, ys


def ICL_token_processing(X,Y,M,args):
    "Prompt processing without large scale fading information"
    X, Y = [complex_to_vec(x) for x in X], [complex_to_vec(y) for y in Y]
    if args.modulationAware:
        Y = [np.concatenate((y, m), axis=1) for y, m in zip(Y, M)]
    y = np.concatenate([np.stack([y for _ in range(0, int(x.shape[-1] / 2))], axis=0) for y, x in zip(Y, X)], axis=0)
    x = np.concatenate([np.stack([x[:, i * 2:(i + 1) * 2] for i in range(0, int(x.shape[-1] / 2))], axis=0) for x in X], axis=0)
    return x,y

def trainNetwork(model_GPT2,args):
    optimizer_model_GPT2 = optim.Adam(model_GPT2.parameters(), lr=args.learning_rate)
    seed_setup,seed_task=1,1
    '''Tasks for Validation'''
    Rs_val = generate_covariance_matrices(args.numofAP, args.numofUE_min, args.numofUE_max,args.numofAnt, args.val_data_size, seed_setup+1)
    '''Combining APs Spatial Correlation Matrices'''
    R_flat_val = [np.stack([block_diag(*[r[:, :, k, i] for k in range(0, r.shape[2])]) for i in range(0, r.shape[3])], axis=-1) for r in Rs_val]
    '''Large-scale Fading Coefficients'''
    ls_coeff_val = [np.stack([np.diag(r[:, :, i]) for i in range(0, r.shape[2])], axis=-1) for r in R_flat_val]
    '''Cholesky Factorization to generate circular Gaussians'''
    L_flat_val = [np.stack([np.linalg.cholesky(r[:, :, i]) for i in range(0, r.shape[2])], axis=-1) for r in R_flat_val]
    '''Generating Validation Data'''
    X, Y, M, R = batch_data_gen_quantized(args.val_data_size, args=args, seed_example=2**32-1,cov_mats=Rs_val,L_mats=L_flat_val,ls_coeffs=ls_coeff_val)
    '''Genration of training prompts'''
    if args.large_scale_ICL:
        x_val, y_val = LS_ICL_token_processing(X, Y, M, R, args)
    else:
        x_val, y_val = ICL_token_processing(X, Y, M, args)
    n_it_per_epoch=8
    N_ex=1024
    log_every,best_val  = 50,100
    nbrOfSetups_tr=args.n_tasks
    '''Tasks for Training followed by same pre-processing as Validation'''
    Rs_tr = generate_covariance_matrices(args.numofAP,  args.numofUE_min, args.numofUE_max, args.numofAnt, nbrOfSetups_tr, seed_setup)
    R_flat_tr = [np.stack([block_diag(*[r[:, :, k, i] for k in range(0, r.shape[2])]) for i in range(0, r.shape[3])], axis=-1) for r in Rs_tr]
    ls_coeff_tr = [np.stack([np.diag(r[:, :, i]) for i in range(0, r.shape[2])], axis=-1) for r in R_flat_tr]
    L_flat_tr = [np.stack([np.linalg.cholesky(r[:, :, i]) for i in range(0, r.shape[2])], axis=-1) for r in R_flat_tr]
    print('Training Started')
    for jj in range(args.epochs):
        '''Generating Task data at every epoch, a seed is used to set a maximum N_ex of samples per task'''
        X,  Y, M, R = batch_data_gen_quantized(int(args.batch_size*n_it_per_epoch), args=args, seed_example=int(jj%N_ex),cov_mats=Rs_tr,L_mats=L_flat_tr,ls_coeffs=ls_coeff_tr)
        if args.large_scale_ICL:
            x_tr, y_tr = LS_ICL_token_processing(X, Y, M, R, args)
        else:
            x_tr, y_tr = ICL_token_processing(X, Y, M, args)
        running_loss=0
        for ii in range(int(np.floor(y_tr.shape[0]/args.batch_size))):
            x_batch=x_tr[ii*args.batch_size:(ii+1)*args.batch_size]
            y_batch=y_tr[ii*args.batch_size:(ii+1)*args.batch_size]
            loss, output = train_step(model_GPT2, ys_batch=y_batch, xs_batch=x_batch, optimizer=optimizer_model_GPT2)
            running_loss = running_loss+loss/int(np.floor(y_tr.shape[0]/args.batch_size))
        if jj%log_every == 0:
            val_loss = val_step(model_GPT2, ys_batch=y_val, xs_batch=x_val)
            print('Validation Accuracy:' + str(val_loss))
            if val_loss<best_val:
                if args.modulationDiversity:
                    torch.save(model_GPT2,args.model_directory+'/modAware_'+ str(args.modulationAware) +'_nUEAware_'+ str(args.numberUEAware) +'_numofAP_' + str(args.numofAP) + '_numofUEmin_' + str(args.numofUE_min) + '_numofUEmax_' + str(args.numofUE_max) + '_modulationScheme_Diversity_tasks_' + str(args.n_tasks) + '_NoisePowerdB_' + str(args.noise_power_dB) + '_bits_'+ str(args.bits) + '.pth')
                else:
                    torch.save(model_GPT2,args.model_directory+'/modAware_'+ str(args.modulationAware) +'_nUEAware_'+ str(args.numberUEAware) +'_numofAP_' + str(args.numofAP) + '_numofUEmin_' + str(args.numofUE_min) + '_numofUEmax_' + str(args.numofUE_max) + '_modulationScheme_'+str(args.modulationScheme)+'_tasks_' + str(args.n_tasks) + '_NoisePowerdB_' + str(args.noise_power_dB) + '_bits_'+ str(args.bits) + '.pth')
                best_val=val_loss
                print('Epoch : '+str(jj)+' -- New Best Model with Validation Accuracy:' + str(val_loss))


# ---------------------------------------------------------------------------
# OFDM training loop (M7-axial / M7-base)
# ---------------------------------------------------------------------------

def _prepare_ofdm_cov_inputs(args, n_setups, seed):
    """Build (cov_mats, L_mats, ls_coeffs) for batch_data_gen_quantized_ofdm.

    cov_mats: list of (N, N, L, K) — raw output of generate_covariance_matrices
    L_mats:   list of (NL, NL, K) — Cholesky of block-diag flat spatial cov
    ls_coeffs: list of (NL, K)    — diag of block-diag cov (large-scale fading)
    """
    Rs = generate_covariance_matrices(
        args.numofAP, args.numofUE_min, args.numofUE_max,
        args.numofAnt, n_setups, seed
    )
    R_flat = [
        np.stack(
            [block_diag(*[r[:, :, k, i] for k in range(0, r.shape[2])])
             for i in range(0, r.shape[3])],
            axis=-1
        )
        for r in Rs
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
    return Rs, L_mats, ls_coeffs


def _ofdm_ckpt_path(args):
    """Variant + seed + bits + DS-range -aware checkpoint path."""
    return os.path.join(
        args.model_directory,
        (f"{args.variant_name}_bits{args.bits}_seed{args.seed}"
         f"_dsMin{int(args.delay_spread_min_ns)}_dsMax{int(args.delay_spread_max_ns)}"
         f"_comb{args.comb_spacing}_nsc{args.n_sc}.pth")
    )


class OFDMDataset(IterableDataset):
    """PyTorch IterableDataset that yields one "epoch chunk" of OFDM training data.

    Each chunk = (xs, ys) for `batch_size * n_it_per_epoch` tasks, with FRESH
    channel/pilot/data realizations every call. Multi-worker safe: each worker
    generates with unique seed_example based on (worker_id, iteration), so 4
    workers running in parallel yield 4 independent streams of training data.

    Why this exists: profiling showed batch_data_gen_quantized_ofdm +
    OFDM_axial_token_processing take ~12s per epoch while the 20 SGD steps take
    ~0.5s on A800. GPU utilization < 5% — almost all time is CPU-blocking data
    gen. Wrapping in IterableDataset + DataLoader(num_workers=N) lets N CPU
    processes pre-generate while GPU trains, in theory ~N× throughput.

    Constraints:
      - Workers fork at DataLoader iter start; cov_mats / L_mats / ls_coeffs are
        copied to each (pickle-safe numpy arrays, ~32MB each, total ~128MB for
        4 workers — fine).
      - Returns numpy arrays; main thread converts to torch tensors inside
        train_step (same as before).
    """

    def __init__(self, args, cov_mats, L_mats, ls_coeffs, n_it_per_epoch):
        super().__init__()
        self.args = args
        self.cov_mats = cov_mats
        self.L_mats = L_mats
        self.ls_coeffs = ls_coeffs
        self.required_pool = int(args.batch_size * n_it_per_epoch)

    def __iter__(self):
        from ofdm_data_gen import batch_data_gen_quantized_ofdm
        info = get_worker_info()
        if info is None:
            worker_id, num_workers = 0, 1
        else:
            worker_id, num_workers = info.id, info.num_workers

        iteration = 0
        while True:
            # Unique seed per (worker, iteration). Different from main-loop
            # seed_example=jj%1024 but does the same job: ensure variety.
            seed = (iteration * max(num_workers, 1) + worker_id) % (2**31 - 1)
            X, Y, M, R, meta = batch_data_gen_quantized_ofdm(
                self.required_pool, args=self.args, seed_example=seed,
                cov_mats=self.cov_mats, L_mats=self.L_mats,
                ls_coeffs=self.ls_coeffs,
                TESTING=False, SCALING=True, train_ds_random=True,
            )
            xs, ys = OFDM_axial_token_processing(
                X, Y, M, R, self.args, meta=meta
            )
            yield xs, ys
            iteration += 1


def _identity_collate(x):
    """No-op collate: IterableDataset already returns one batch per __next__."""
    return x


def trainNetworkOFDM(model, args):
    """Training loop for OFDM-aware models (M7-axial or M7-base).

    Mirrors `trainNetwork` but:
      - uses `batch_data_gen_quantized_ofdm` (frequency-selective OFDM channels +
        sparse-comb pilots) instead of flat-fading data
      - uses `OFDM_axial_token_processing` (works for both axial and flat models —
        both accept the same (xs, ys) tuple)
      - checkpoint path encodes variant_name / seed / bits / DS range / comb /
        n_sc so multiple variants and sweeps can coexist

    Returns: best validation loss seen during training.
    """
    from ofdm_data_gen import batch_data_gen_quantized_ofdm

    if not os.path.exists(args.model_directory):
        os.makedirs(args.model_directory, exist_ok=True)

    # ---- AMP + torch.compile toggles (both default off, opt-in via CLI flag) ----
    global _USE_AMP
    _USE_AMP = bool(getattr(args, "use_amp", False))
    if _USE_AMP and device.type == 'cuda':
        print(f"[OFDM] AMP enabled (bfloat16 autocast in train_step/val_step)")
    if getattr(args, "use_compile", False):
        if device.type == 'cuda':
            # mode='default' avoids CUDA Graphs. reduce-overhead would be ~10%
            # faster but bakes the whole step into a graph that's intolerant of
            # cached buffers (e.g. _get_causal_mask in ofdm_axial.py reuses a
            # tensor across calls -> CUDAGraphs "overwritten input" error). Default
            # still does kernel fusion + autograd dispatch elimination, which is
            # ~80% of the compile speedup.
            print(f"[OFDM] torch.compile(mode='default', fullgraph=False) wrapping model")
            model = torch.compile(model, mode='default', fullgraph=False)
        else:
            print(f"[OFDM][WARN] --use_compile ignored on non-CUDA device")

    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    seed_setup = 1
    seed_setup_val = seed_setup + 1

    # ---- Validation OFDM data (fixed) ----
    Rs_val, L_val, ls_val = _prepare_ofdm_cov_inputs(args, args.val_data_size, seed_setup_val)
    X_v, Y_v, M_v, R_v, meta_v = batch_data_gen_quantized_ofdm(
        args.val_data_size, args=args, seed_example=2**32 - 1,
        cov_mats=Rs_val, L_mats=L_val, ls_coeffs=ls_val,
        TESTING=True, SCALING=True, train_ds_random=False,
    )
    x_val, y_val = OFDM_axial_token_processing(
        X_v, Y_v, M_v, R_v, args, meta=meta_v
    )
    print(f"[OFDM] val data ready: xs {x_val.shape}, ys {y_val.shape}")

    # ---- Training task setup (fixed) ----
    Rs_tr, L_tr, ls_tr = _prepare_ofdm_cov_inputs(args, int(args.n_tasks), seed_setup)

    n_it_per_epoch = int(getattr(args, "n_it_per_epoch", 8))
    # Guard: batch_data_gen_quantized_ofdm samples without replacement, so
    # batch_size * n_it_per_epoch must be <= n_tasks. Auto-clamp for small configs.
    required_pool = int(args.batch_size * n_it_per_epoch)
    if required_pool > int(args.n_tasks):
        n_it_per_epoch = max(1, int(args.n_tasks) // int(args.batch_size))
        print(f"[OFDM][WARN] required {required_pool} > n_tasks {args.n_tasks}; "
              f"clamped n_it_per_epoch to {n_it_per_epoch}")
    log_every = int(getattr(args, "log_every", 50))
    save_every = int(getattr(args, "save_every", log_every))
    best_val = 1e9
    ckpt_path = _ofdm_ckpt_path(args)
    print(f"[OFDM] starting training: variant={args.variant_name} bits={args.bits} "
          f"seed={args.seed} epochs={args.epochs}")
    print(f"[OFDM] checkpoint -> {ckpt_path}")

    # ---- Async data loader: N CPU workers pre-generate while GPU trains ----
    num_workers = int(getattr(args, "num_data_workers", 4))
    prefetch = int(getattr(args, "prefetch_factor", 8))
    dataset = OFDMDataset(args, Rs_tr, L_tr, ls_tr, n_it_per_epoch)
    if num_workers > 0:
        loader = DataLoader(
            dataset, batch_size=None, num_workers=num_workers,
            prefetch_factor=prefetch, persistent_workers=True,
            collate_fn=_identity_collate,
        )
        print(f"[OFDM] async DataLoader: {num_workers} CPU workers, prefetch_factor={prefetch}")
    else:
        loader = DataLoader(dataset, batch_size=None, num_workers=0,
                            collate_fn=_identity_collate)
        print(f"[OFDM] sync DataLoader (num_workers=0)")
    data_iter = iter(loader)

    t0 = time.time()
    for jj in range(args.epochs):
        # Pull next epoch's data — blocks only if no worker has finished its
        # current generation; otherwise instant.
        x_tr, y_tr = next(data_iter)
        running_loss = 0.0
        n_batches = int(np.floor(y_tr.shape[0] / args.batch_size))
        if n_batches == 0:
            raise RuntimeError(
                f"epoch produced {y_tr.shape[0]} rows < batch_size={args.batch_size}; "
                f"increase n_tasks or numofUE_max or reduce batch_size"
            )
        for ii in range(n_batches):
            x_b = x_tr[ii * args.batch_size:(ii + 1) * args.batch_size]
            y_b = y_tr[ii * args.batch_size:(ii + 1) * args.batch_size]
            loss, _ = train_step(model, ys_batch=y_b, xs_batch=x_b, optimizer=optimizer)
            running_loss += loss / n_batches

        if jj % log_every == 0:
            # Chunk val into batch_size-sized pieces. val_data_size=1000 expands to
            # ~2500 rows after per-UE token processing; passing all at once makes
            # B·N_sc > 65535 (FlashAttn grid_y limit). Compute weighted-average MSE.
            val_chunk = int(args.batch_size)
            n_val = y_val.shape[0]
            val_loss_sum = 0.0
            for vi in range(0, n_val, val_chunk):
                yc = y_val[vi:vi + val_chunk]
                xc = x_val[vi:vi + val_chunk]
                val_loss_sum += val_step(model, ys_batch=yc, xs_batch=xc) * yc.shape[0]
            val_loss = val_loss_sum / n_val
            elapsed = time.time() - t0
            print(f"[OFDM] epoch {jj:5d}  train {running_loss:.4f}  val {val_loss:.4f}  "
                  f"elapsed {elapsed:.1f}s")
            if val_loss < best_val:
                best_val = val_loss
                if jj % save_every == 0 or jj == args.epochs - 1:
                    torch.save(model, ckpt_path)
                    print(f"[OFDM]   new best val {val_loss:.4f}, saved")

    # Final save at end of run.
    torch.save(model, ckpt_path)
    print(f"[OFDM] training done. best val {best_val:.4f}. final ckpt -> {ckpt_path}")
    return best_val

