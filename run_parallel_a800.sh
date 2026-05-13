#!/bin/bash
# A800 80GB SERIAL training launcher for OFDM-AT variants.
#
# Strategy: train one variant at a time, full GPU + CPU available to that variant.
# Avoids OOM bursts from simultaneous init, eliminates CPU contention between
# numpy data-gen processes (the actual training bottleneck), and gives clean
# real-time logging via `python -u | tee`.
#
# Trade-off:
#   parallel 4-way: each variant slowed ~3x by CPU contention; wave1 wall time
#                   ~10-30h depending on AutoDL instance CPU
#   serial:         each variant fast (~3-8h on A800), total 4 × 5h = 20h
#                   for wave1; predictable, observable, no OOM.
#
# Usage:
#   chmod +x run_parallel_a800.sh
#   ./run_parallel_a800.sh           # wave1: M7-axial x3 seeds + M7-base
#   ./run_parallel_a800.sh wave2     # wave2: M8a / M9a / M9b / M10 ablations
#   ./run_parallel_a800.sh smoke     # 200 epoch tiny config sanity
#
# Real-time monitoring:
#   - In tmux/screen: just run interactively, output shows in terminal
#   - With nohup:     `tail -f wave1_master.log` (catches all variants since
#                     they run sequentially) or `tail -f logs/<current>.log`
#
# Deployment checklist (run on A800 host before this script):
#   cd /root/autodl-tmp/autodl_upload/
#   pip install transformers==4.40.0
#   python tests/test_ofdm_utils.py     # 15/15
#   python tests/test_ofdm_data_gen.py  # 4/4
#   python tests/test_ofdm_baselines.py # 5/5
#   python tests/test_ofdm_axial.py     # 8/8
#   python tests/test_ofdm_ls_base.py   # 8/8
#
# Production training hyperparams.
# IMPORTANT: BATCH ≤ 256 (not 1024 like the original Zecchin paper).
# OFDM-AT reshapes [B, N_sc=64, T=18, D] → [B*N_sc, T, D] for time-axis attn;
# at batch=1024 → B*N_sc=65536 > flash attention's CUDA grid_y limit 65535.
# batch=256 → B*N_sc=16384 keeps flash backend usable. See PROGRESS.md::T-005.
EPOCHS=30000
BATCH=256
N_IT_PER_EPOCH=8
N_TASKS=8192
VAL_SIZE=1000
N_SC=64
COMB=2
PRG=8
BITS=4
LOG_EVERY=10              # log + val every N epochs
NUM_WORKERS=6             # async DataLoader workers (A800 14 vCPU → 6 sweet spot)
WAVE="${1:-wave1}"

mkdir -p logs ofdm_ckpt

# Helper: train one variant at one bit. Logs to terminal AND file (tee + python -u).
run_variant() {
    local variant_name="$1"
    local seed="$2"
    local bits="$3"
    local extra_flags="$4"   # optional, e.g. "--mask_type causal"
    local tag="${variant_name}_s${seed}_b${bits}"
    echo ""
    echo "================================================================"
    echo "[$(date +'%H:%M:%S')] starting ${tag} ${extra_flags}"
    echo "================================================================"
    CUDA_VISIBLE_DEVICES=0 python -u main_ofdm.py \
        --variant_name "$variant_name" --seed "$seed" --bits $bits \
        --epochs $EPOCHS --batch_size $BATCH --n_it_per_epoch $N_IT_PER_EPOCH \
        --n_tasks $N_TASKS --val_data_size $VAL_SIZE \
        --n_sc $N_SC --comb_spacing $COMB --prg_size $PRG \
        --log_every $LOG_EVERY --save_every $LOG_EVERY \
        --num_data_workers $NUM_WORKERS \
        --model_directory ./ofdm_ckpt/${tag} \
        $extra_flags \
        2>&1 | tee logs/${tag}.log
    echo "[$(date +'%H:%M:%S')] finished ${tag}"
}

# Background variant for multi-GPU parallel launches.
# Pins each job to a specific GPU via CUDA_VISIBLE_DEVICES and redirects all
# output to logs/<tag>.log so 4 jobs don't interleave stdout. Caller must
# invoke `wait` after launching the desired number of jobs.
run_variant_bg() {
    local variant_name="$1"
    local seed="$2"
    local bits="$3"
    local gpu_id="$4"
    local extra_flags="$5"
    local tag="${variant_name}_s${seed}_b${bits}"
    echo "[$(date +'%H:%M:%S')] launching ${tag} on GPU ${gpu_id} (bg) ${extra_flags}"
    CUDA_VISIBLE_DEVICES=${gpu_id} python -u main_ofdm.py \
        --variant_name "$variant_name" --seed "$seed" --bits $bits \
        --epochs $EPOCHS --batch_size $BATCH --n_it_per_epoch $N_IT_PER_EPOCH \
        --n_tasks $N_TASKS --val_data_size $VAL_SIZE \
        --n_sc $N_SC --comb_spacing $COMB --prg_size $PRG \
        --log_every $LOG_EVERY --save_every $LOG_EVERY \
        --num_data_workers $NUM_WORKERS \
        --model_directory ./ofdm_ckpt/${tag} \
        $extra_flags \
        > logs/${tag}.log 2>&1 &
    echo "  PID=$! logfile=logs/${tag}.log"
}

echo "================================================================"
echo "=== A800 SERIAL launch: $WAVE ==="
echo "[$(date)] start"
echo "================================================================"

case "$WAVE" in
  wave1)
    # TIER-2 main results: 2 architectures × 3 bits = 6 models, ~6 days serial.
    # Bit values cover severe (b=2), moderate (b=4), and near-lossless (b=8) regimes.
    # Single seed each to keep within deadline; multi-seed left to extended work.
    for b in 4 2 8; do
        run_variant "M7_axial" 0 $b ""
    done
    for b in 4 2 8; do
        run_variant "M7_base"  0 $b ""
    done
    ;;

  wave1_min)
    # TIER-1 minimum: 2 architectures × 1 bit (b=4) = 2 models, ~2 days.
    # For the tightest deadline; main figure becomes "MSE vs DS" at fixed b=4.
    run_variant "M7_axial" 0 4 ""
    run_variant "M7_base"  0 4 ""
    ;;

  wave2)
    # Ablations: M8a / M9a / M9b / M10. Trained at b=4 only (matches main results).
    run_variant "M8a_no_freq_conv" 0 4 ""
    run_variant "M9a_causal"       0 4 "--mask_type causal"
    run_variant "M9b_bidir"        0 4 "--mask_type bidir"
    run_variant "M10_no_film"      0 4 ""
    ;;

  foundation)
    # Bit-aware universal foundation models. 1 universal ckpt replaces 8 bit-
    # specialized ckpts (8x training-cost reduction). Trained at bits=4 as the
    # nominal centre but each task draws a bit uniformly from --bit_train_set.
    # Model is upsized to d=128, l=6 (~2M params) to accommodate the extra
    # prompt distribution.
    #
    # Perf flags (verified locally on 4060 at 2.6x; expected 4-6x on A100 Linux):
    #   --use_amp     : bfloat16 autocast in train_step/val_step
    #   --use_compile : torch.compile(mode='reduce-overhead', fullgraph=False)
    # Both are byte-equivalent-up-to-AMP-ULP-noise on the loss curve; only the
    # FM (bit_aware) path uses them — specialized models (wave1) stay on the
    # original fp32 path to keep them comparable to the in-flight A800 ckpt.
    PERF_FLAGS="--use_amp --use_compile"
    run_variant "M7_axial_FM"    0 4 \
        "--bit_aware --bit_train_set 1,2,4,6,8 --n_embd_axial 128 --axial_layers 6 $PERF_FLAGS"
    run_variant "M7_base_FM"     0 4 \
        "--bit_aware --bit_train_set 1,2,4,6,8 --n_embd_axial 128 --axial_layers 6 $PERF_FLAGS"
    run_variant "M7_axial_no_bit" 0 4 \
        "--n_embd_axial 128 --axial_layers 6 $PERF_FLAGS"
    ;;

  foundation_v2)
    # 3-GPU PARALLEL launch of T1+T2+T3 (PLAN_v3 §3.1, T4 dropped — see comment
    # below) on a 54-vCPU A800 instance (AutoDL spec: 18 vCPU/GPU × 3 GPUs).
    #
    # CRITICAL acceleration: PIN EACH numpy WORKER TO 1 BLAS THREAD.
    # Without this, numpy.linalg.cholesky / einsum / matmul default to using
    # ALL available cores for OpenMP/MKL/OpenBLAS thread pools. With 12
    # workers/job × 3 jobs = 36 worker processes, each trying to spawn 54
    # threads -> 36 × 54 = 1944 thread contention -> context-switching
    # consumes most CPU cycles. UPGRADE.md L367-368 already documents T0 was
    # CPU-bound (GPU 50-60% util) at NUM_WORKERS=6 (BLAS multi-thread); this
    # thread-pinning fixes the actual root cause and enables more workers.
    #
    # After thread pinning: 12 workers × 3 jobs = 36 single-threaded worker
    # procs + 3 main = 39 active threads on 54 vCPU (72% util, 15 core
    # headroom for AMP autocast + GPU stream sync + prefetch). The 6 ->
    # 12 worker bump combined with thread-pinning should push GPU util
    # from 50-60% to 80-90% and cut per-epoch wall time by 30-40%.
    #
    # EPOCHS override: T0 (axial FM, in-flight) converged ~7570 epochs (val
    # 0.0274). 15000 gives 2x margin and should fit 6-9h wall budget per
    # job after acceleration. User can manual pkill earlier when val
    # plateaus (best-by-val auto-saved).
    EPOCHS=15000
    NUM_WORKERS=12           # 12 × 3 jobs = 36 procs on 54 vCPU = 72% util
    PERF_FLAGS="--use_amp"   # compile OFF per踩坑 #1-2 (UPGRADE.md L321-329)

    # Thread pinning: each numpy worker (and the main process) gets exactly
    # 1 BLAS thread. Env vars are inherited by all child processes including
    # DataLoader workers. Without this the worker count above is meaningless.
    export OMP_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1

    # Robust signal handling: kill all bg children on Ctrl-C / SIGTERM.
    trap 'echo "[$(date +%H:%M:%S)] caught signal, killing bg jobs"; jobs -p | xargs -r kill; exit 130' SIGINT SIGTERM SIGHUP

    # T1 noPrompt: bit_aware ON + suppress -> SC-2 prompt mechanism control
    # (Fig.3 line 2, Tab.2 row 2). Same data path as T0, only the 4-d bit
    # prompt feature is zeroed (parameters.py --suppress_bit_token).
    run_variant_bg "M7_axial_FM_noPrompt" 0 4 0 \
        "--bit_aware --bit_train_set 1,2,4,6,8 --suppress_bit_token --n_embd_axial 128 --axial_layers 6 $PERF_FLAGS"
    sleep 30

    # T2 size-matched specialized@b=4: no bit_aware, single-bit training at
    # b=4 BUT with d=128 l=6 = FM size. Defeats reviewer "size unfair" attack
    # (Tab.2 row 4b). NOTE: read_in.in_features=17 -> cannot run bit_sweep_eval.
    run_variant_bg "M7_axial_spec_d128l6" 0 4 1 \
        "--n_embd_axial 128 --axial_layers 6 $PERF_FLAGS"
    sleep 30

    # T3 axial FM seed=1: full reproduction of T0 with seed=1 for ±1σ band
    # on Fig.3 main line (SC-3 reproducibility). Identical command to T0
    # except seed; ckpt subdir M7_axial_FM_s1_b4 keeps it separate from T0.
    # NOTE: T3 is the last launched job on GPU 2 — no stagger sleep needed.
    run_variant_bg "M7_axial_FM" 1 4 2 \
        "--bit_aware --bit_train_set 1,2,4,6,8 --n_embd_axial 128 --axial_layers 6 $PERF_FLAGS"

    # T4 DROPPED 2026-05-12: empirical infeasibility documented in §3 of paper.
    # Reason: flat GPT-2 attention is O(L²) at L=n_task+n_sc*t_tok=1156. Compared
    # to M7-axial's O(T²+N_sc²)=4420, that's 300x more attention compute per
    # token. Empirical proof of infeasibility:
    #   (a) OOM during production smoke at batch=256 (verified 2026-05-12,
    #       tries to alloc 5.10 GB for (256,4,1156²) attn matrix, 80GB exhausted)
    #   (b) Even at batch=64 (4x reduction), each epoch is ~25x slower than
    #       M7-axial due to L² FLOPs + HF GPT-2 default attn impl blocking
    #       FlashAttention (block_mask hack on layer.attn.bias buffer breaks
    #       FA backend compatibility)
    #   (c) Training to T0-equivalent 15.4M samples seen would need ~50-100h
    #       GPU on A800, prohibitively expensive
    # SC-5 (architecture necessity) anchored on §3 design-rationale table
    # (D1-D5) + this empirical OOM/wallclock evidence, rather than running
    # a weak baseline. Defense matrix Q5/Q6 retained intact.
    # ---- (T4 launch line preserved as commented reference) ----
    # run_variant_bg "M7_base_FM" 0 4 3 \
    #     "--bit_aware --bit_train_set 1,2,4,6,8 --n_embd_axial 128 --axial_layers 6 --batch_size 64 --n_it_per_epoch 32 --epochs 8000 $PERF_FLAGS"

    echo ""
    echo "3 jobs launched on GPU 0/1/2 (T4 dropped, see comments above)."
    echo "Monitor with: tail -f logs/<tag>.log  or  jobs  or  nvidia-smi"
    echo "Waiting for all 3 to finish..."
    wait
    echo "[$(date +'%H:%M:%S')] all 3 jobs finished"
    ;;

  smoke)
    # Quick sanity: 200 epochs, small data. Verifies pipeline runs end-to-end.
    python -u main_ofdm.py \
        --variant_name M7_axial --seed 0 --bits 4 \
        --epochs 200 --batch_size 64 --n_tasks 256 --val_data_size 64 \
        --n_sc 16 --comb_spacing 2 --prg_size 4 --numofUE_max 2 \
        --log_every 10 --save_every 10 \
        --model_directory ./ofdm_ckpt/smoke 2>&1 | tee logs/smoke.log
    ;;

  *)
    echo "unknown wave: $WAVE  (use: wave1 | wave1_min | wave2 | foundation | foundation_v2 | smoke)"
    exit 1
    ;;
esac

echo ""
echo "================================================================"
echo "=== finished $WAVE ==="
echo "[$(date)] end"
echo "================================================================"
