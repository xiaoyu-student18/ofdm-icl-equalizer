# Bit-Aware Universal In-Context Equalizer for OFDM Cell-Free MIMO

Reference implementation, trained checkpoints, and reproduction scripts for the
paper *Bit-Aware Universal In-Context Equalizer for OFDM Cell-Free MIMO* (ICCT
2026, single author, under submission).

The work builds on Zecchin et al., *"Cell-Free Multi-User MIMO Equalization via
In-Context Learning"* (arXiv:2404.05538v2), and extends it in two directions:

1. **Universal foundation model** — a single bit-aware transformer trained with
   multi-bit data augmentation replaces 8 specialized models, one per
   fronthaul quantization level. The same checkpoint serves all 8 bit
   resolutions, including 3 OOD values `{3, 5, 7}` not seen at training time,
   yielding 2–12× lower MSE than per-PRG LMMSE across all 8 bits and ~8×
   reduction in deployment storage / training cost.
2. **OFDM-specialized 4D axial transformer** — a purpose-built backbone for
   the spatio-spectral-temporal structure of OFDM signals: time-axis causal
   attention, frequency-axis bidirectional attention with depthwise
   convolutions (kernel = PRG size = 8), and FiLM modulation. Theoretical
   complexity is `O(T² + N_sc²)` per layer versus `O((T·N_sc)²)` for a flat
   transformer (≈60× FLOPs reduction at `T=8, N_sc=64`).

A third finding (dual mechanism) is documented in the paper: the explicit
sinusoidal bit prompt boosts accuracy when correct (a wrong prompt causes
up to 2× MSE degradation), but the model also infers the bit level implicitly
from the codebook signature of the quantized signal and degrades gracefully by
~4% when the prompt is removed.

## Repository layout

```
opensource_release/
├── README.md, LICENSE, requirements.txt, .gitignore
│
├── main_ofdm.py                 Training entry point (dispatcher).
├── parameters.py                CLI flags (`--bit_aware`, `--suppress_bit_token`, …).
├── train.py                     Training loop, AMP, prefetch, bit-prompt token processor.
├── ofdm_axial.py                4D axial transformer (D1–D6 design from the paper).
├── models.py                    GPT-2 + 2D block-causal mask (kept as §3 reference architecture).
├── ofdm_data_gen.py             OFDM data generation: TDL-A PDP + DFT + per-task bit sampling.
├── ofdm_baselines.py            Genie MMSE, per-SC / per-PRG / block-Bussgang LMMSE.
├── ofdm_utils.py                Vectorized Cholesky, sparse-comb mask, FFT helpers.
├── data_gen.py                  Covariance-matrix generator (3GPP UMi geometry).
├── testing.py                   `bit_sweep_eval` and legacy LMMSE wrappers.
│
├── eval_all_ckpts.py            Multi-ckpt 1000-setup bit sweep → results_all_ckpts.pkl.
├── eval_ds_sweep.py             Delay-spread sweep on the universal FM → results_ds_sweep.pkl.
├── eval_prompt_mismatch.py      8×8 (true_b, prompt_b) matrix → prompt_mismatch.txt.
├── eval_bitsweep.py             Single-ckpt bit sweep (legacy, 200 setups).
├── bench_inference.py           Inference-time and storage benchmark for Table 1.
├── codebook_signature.py        §4.3 codebook-signature verification (1:1 unique value match).
├── test_prompt_sensitivity.py   Sanity check: does the model actually use the bit prompt?
│
├── plot_fig3_main.py            Fig. 3 — bit-sweep main result (ICL ±1σ vs LMMSE vs Genie).
├── plot_fig4_ds.py              Fig. 4 — delay-spread robustness (ICL gain vs LMMSE).
├── plot_fig5_dual_mech.py       Fig. 5 — dual-mechanism plot (prompt-mismatch + T1 baseline).
│
├── lloyd_codebooks.npz          Lloyd–Max quantization codebooks for b ∈ {1..8}.
├── run_parallel_a800.sh         3-GPU parallel launcher (T1 / T2 / T3 training wave).
│
├── results_all_ckpts.pkl        Precomputed Fig. 3 / Tab. 2 data (1000 test setups).
├── results_ds_sweep.pkl         Precomputed Fig. 4 data (7 DS values × 8 bits).
├── results_bitsweep.pkl         Precomputed single-ckpt bit sweep (legacy).
├── prompt_mismatch.txt          Precomputed 8×8 prompt-mismatch matrix.
├── codebook_signature.txt       Precomputed codebook-signature analysis.
│
├── ofdm_ckpt/final/             Five released checkpoints (see table below).
├── figures/                     Reference copies of every paper figure (PNG + PDF).
└── tests/                       Seven unit-test files; the suite is 50/50 green.
```

## Released checkpoints

All checkpoints live in `ofdm_ckpt/final/`. Naming carries `bits4_seed*` as a
historical quirk of the training-script defaults; the actual training
configuration is documented below.

| ID    | Filename                                                        | Architecture      | Params | Size  | Role |
|-------|-----------------------------------------------------------------|-------------------|--------|-------|------|
| T0    | `M7_axial_FM_bits4_seed0_dsMin30_dsMax300_comb2_nsc64.pth`      | axial d=128 l=6   | 1.7 M  | 6.6 MB | Main universal FM, `--bit_aware` ON, `bit_train_set=1,2,4,6,8`, seed 0. |
| T3    | `M7_axial_FM_bits4_seed1_dsMin30_dsMax300_comb2_nsc64.pth`      | axial d=128 l=6   | 1.7 M  | 6.6 MB | Same as T0 with seed 1. Used with T0 to draw the ±1σ band in Fig. 3. |
| T1    | `M7_axial_FM_noPrompt_bits4_seed0_dsMin30_dsMax300_comb2_nsc64.pth` | axial d=128 l=6   | 1.7 M  | 6.6 MB | `--suppress_bit_token` ON (bit feature zeroed). Reveals the implicit codebook-signature mechanism (graceful fallback). |
| T2    | `M7_axial_spec_d128l6_bits4_seed0_dsMin30_dsMax300_comb2_nsc64.pth` | axial d=128 l=6   | 1.7 M  | 6.6 MB | Size-matched specialized model trained at b = 4 only. Used for the strict fair comparison in Tab. 2. |
| T_pre | `M7_axial_bits4_seed0_dsMin30_dsMax300_comb2_nsc64.pth`         | axial d=64  l=4   | 0.72 M | 2.8 MB | Zecchin'24-size specialized model at b = 4. Provides the original-paper-size baseline. |

Training hardware was a single A800 80 GB GPU; per checkpoint wall-clock was
≈12 h with AMP (`bf16`) and prefetching enabled.

## Installation

```bash
# Recommended Python ≥ 3.10.
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

A CUDA-capable GPU is required for training, evaluation, and inference
benchmarking. Plotting works on CPU.

To check the installation, run the unit-test suite (≈3 min on a 4060):

```bash
python tests/test_ofdm_utils.py     # 16/16
python tests/test_ofdm_data_gen.py  #  5/5
python tests/test_ofdm_baselines.py #  5/5
python tests/test_ofdm_axial.py     #  8/8
python tests/test_ofdm_ls_base.py   #  8/8
python tests/test_bit_aware.py      #  7/7
python tests/test_amp_compile.py    #  3/3 (1 SKIP on Windows: Triton unavailable)
```

## Reproducing the paper

Three reproduction levels are supported. They differ only in how much of the
pipeline is recomputed from scratch.

### Level 1 — Figures only (≈30 s, CPU is enough)

Regenerates the three experimental figures directly from the bundled `.pkl`
files.

```bash
python plot_fig3_main.py
python plot_fig4_ds.py
python plot_fig5_dual_mech.py
```

Outputs `fig3_main.{png,pdf}`, `fig4_ds.{png,pdf}`,
`fig5_dual_mech.{png,pdf}` in the project root. The reference copies in
`figures/` are byte-equivalent to the figures used in the paper and serve as
a verification baseline.

### Level 2 — Evaluation from released checkpoints (≈1–2 h on one A800, ≈4–8 h on a 4060)

Recomputes every `.pkl` from the released checkpoints, then regenerates the
figures.

```bash
# Main experiment: 5 checkpoints × 8 bits × 1000 test setups + LMMSE + Genie.
python eval_all_ckpts.py             # → results_all_ckpts.pkl

# Delay-spread robustness on the universal FM (7 DS × 8 bits).
python eval_ds_sweep.py              # → results_ds_sweep.pkl

# 8×8 prompt-mismatch matrix on T0 (true bit × prompted bit).
python eval_prompt_mismatch.py       # → prompt_mismatch.txt, prompt_mismatch_8x8.png

# Inference-time / storage benchmark (Tab. 1 numbers).
python bench_inference.py

# Codebook-signature analysis (§4.3 implicit-mechanism evidence).
python codebook_signature.py

# Optional sanity check: does the prompt actually affect the output?
python test_prompt_sensitivity.py

# Replot once the pickles have been refreshed.
python plot_fig3_main.py
python plot_fig4_ds.py
python plot_fig5_dual_mech.py
```

Test-time covariance matrices are regenerated with a fixed seed (`SEED=2026`),
so the same `Rs_te` set is shared across every script and the numbers should
match the released `.pkl` files to within floating-point noise.

### Level 3 — Train from scratch (≈12 h × 3 GPUs, A800 recommended)

Run the three-checkpoint wave on a four-GPU A800 box. The script trains T1,
T2, and T3 in parallel; T0 was trained with the same `foundation` recipe and
is provided as a released checkpoint.

```bash
./run_parallel_a800.sh foundation_v3   # T1 (noPrompt) + T2 (size-matched) + T3 (seed=1) in one wave
```

Single-checkpoint reference command — the universal FM (T0) recipe:

```bash
python main_ofdm.py \
    --variant_name M7_axial_FM --seed 0 --bits 4 \
    --bit_aware --bit_train_set 1,2,4,6,8 \
    --n_embd_axial 128 --axial_layers 6 \
    --epochs 30000 --batch_size 256 --n_tasks 8192 --val_data_size 1000 \
    --n_sc 64 --comb_spacing 2 --prg_size 8 --numofUE_max 4 \
    --num_data_workers 6 --prefetch_factor 8 --use_amp \
    --model_directory ./ofdm_ckpt/final
```

For the T1 ablation, additionally pass `--suppress_bit_token`. For T2 drop
`--bit_aware` and `--bit_train_set` and set `--bits 4`. For T3 simply change
`--seed 1`. The early-stopping rule used during training was *"1 000 epochs
without a new best validation MSE"*; the universal FM converged around epoch
7 500 with `val ≈ 0.0274` at `b = 4, DS = 100 ns`.

## Key configuration flags

| Flag                       | Default        | Meaning |
|----------------------------|----------------|---------|
| `--bit_aware`              | off            | Sample one quantization level per task; concatenate a 4-dim sinusoidal bit feature into the token stream. Loads all 8 codebooks. |
| `--bit_train_set`          | `1,2,4,6,8`    | Comma-separated quantization levels to draw from per task. |
| `--bit_eval_set`           | `1,2,3,4,5,6,7,8` | Bits to scan during `bit_sweep_eval`. The OOD values `3, 5, 7` are evaluated but never trained on. |
| `--bit_encoding`           | `sinusoidal`   | Bit prompt encoding. `onehot` and `scalar` are kept for completeness. |
| `--suppress_bit_token`     | off            | Force the bit feature to zero at runtime (T1 ablation). `d_in` is unchanged so the same architecture can load either kind of checkpoint. |
| `--n_embd_axial`           | `96`           | Axial embedding dim. Released checkpoints use `128` (T0/T1/T2/T3) or `64` (T_pre). |
| `--axial_layers`           | `4`            | Axial transformer depth. Released checkpoints use `6` or `4`. |
| `--comb_spacing`           | `2`            | Sparse-comb pilot spacing (every second subcarrier). |
| `--n_sc`                   | `64`           | Total OFDM subcarriers. |
| `--prg_size`               | `8`            | Subcarriers per PRG; matches the depthwise-conv kernel. |
| `--delay_spread_min_ns` / `--delay_spread_max_ns` | `30` / `300` | Training delay-spread distribution `U[min, max]`. |
| `--use_amp`                | off            | `bfloat16` autocast (≈1.5–2× speed-up on Ampere+). |
| `--use_compile`            | off            | `torch.compile(mode='reduce-overhead')`. Leave off for the released CUDA stack — see the troubleshooting note below. |

## Architecture summary

The 4D axial transformer used for T0/T1/T2/T3 processes a tensor of shape
`(batch, T_p, N_sc, D)` per layer:

1. Time-axis **causal** masked attention — preserves ICL semantics inside
   each subcarrier.
2. Frequency-axis **bidirectional** attention plus a depthwise convolution
   (kernel = PRG size = 8) — captures local correlation within the coherence
   bandwidth and enables interpolation across pilot-free subcarriers.
3. FiLM modulation by a task token carrying large-scale fading, modulation
   index, UE count, and the bit prompt.
4. Bit prompt: `sin(b π/16), cos(b π/16), sin(b π/4), cos(b π/4)`, broadcast
   into the per-token feature vector. Sinusoidal encoding gives smooth
   interpolation across unseen bits.

Reference: `ofdm_axial.py`, classes `OFDMAxialBlock` and `OFDM_Axial_LS`.

## Troubleshooting

* **`torch.compile` crashes on the first step** with
  `accessing tensor output of CUDAGraphs that has been overwritten` or
  `illegal memory access`. Drop `--use_compile`; AMP alone delivers most of
  the speed-up and is stable. See `UPGRADE.md` (kept in the original
  workspace) for the diagnosis.
* **`bit_sweep_eval` crashes with `CUDA error: invalid configuration`** on
  large evaluations. The B·N_sc dimension exceeds the CUDA grid_y limit
  (65 535). Reduce `chunk_size` in `eval_all_ckpts.py` (default 200) or batch
  size in `bit_sweep_eval`.
* **Windows OpenMP duplicate-init warning** spam. Set
  `KMP_DUPLICATE_LIB_OK=TRUE` before launching Python (only a workaround,
  not a fix).
* **`weights_only=False` deprecation warning** from `torch.load`. The
  released checkpoints are full pickled `nn.Module` objects (not state-dicts),
  so `weights_only=False` is intentional. Trust the checkpoints only if you
  trust the source you downloaded them from.

## Citation

If you use this code, the checkpoints, or the released evaluation pickles,
please cite both the original Zecchin et al. paper and this work:

```bibtex
@inproceedings{zecchin2024cellfree,
  title     = {Cell-Free Multi-User {MIMO} Equalization via In-Context Learning},
  author    = {Zecchin, Matteo and Yu, Kai and Simeone, Osvaldo},
  booktitle = {IEEE SPAWC},
  year      = {2024},
  eprint    = {2404.05538}
}

@inproceedings{ofdmicl2026,
  title  = {Bit-Aware Universal In-Context Equalizer for {OFDM} Cell-Free {MIMO}},
  year   = {2026},
  note   = {Under submission to IEEE ICCT}
}
```

## License

Released under the MIT License (`LICENSE`). The Lloyd–Max codebooks shipped
in `lloyd_codebooks.npz` were generated for and released with Zecchin et al.
2024 and are redistributed unchanged under the same license.

## Acknowledgments

The 4D axial transformer follows Ho et al. (axial attention), Perez et al.
(FiLM), and Vaswani et al. (sinusoidal positional encoding). The cell-free
MIMO ICL paradigm and the per-PRG LMMSE baseline implementation follow
Zecchin et al. 2024.
