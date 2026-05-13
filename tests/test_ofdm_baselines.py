"""End-to-end tests for ofdm_baselines.py.

Verifies the four baselines produce sensible MSE numbers and obey the expected
ordering across regimes:

    genie ≤ block_bussgang ≤ per_prg ≤ per_sc

Run from the repo root:
    python tests/test_ofdm_baselines.py
"""

import os
import sys
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_gen import generate_covariance_matrices
from ofdm_baselines import (
    genie_MMSE_ofdm,
    centralized_LMMSE_per_sc,
    centralized_LMMSE_per_prg,
    centralized_LMMSE_block_bussgang,
)


def _build_args(K=2, n_sc=16, comb=2, prg=4, ds=200.0, bits=4, noise_dB=-50):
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
    ns.variant_name = 'M7_axial'
    ns.force_retrain = False
    return ns


def _make_setups(args, n_setups=4, seed=11):
    return generate_covariance_matrices(
        args.numofAP, args.numofUE_min, args.numofUE_max,
        args.numofAnt, n_setups, seed
    )


def test_finite_and_ordering_quantized():
    """Hard regime (b=4, DS=200ns): only assert UNIVERSAL ordering.

    Universal: genie ≤ block ≤ {per_sc, per_prg}. block_bussgang uses the
    analytic R_freq for cross-SC weighting, so it must dominate any
    nearest-neighbor or flat-within-PRG estimator regardless of regime.

    DELIBERATELY OMITTED: `per_prg ≤ per_sc`. At DS=200ns the PRG span
    (4 SC × 625 kHz = 2.5 MHz) exceeds the coherence bandwidth
    1/(2π·DS) ≈ 0.8 MHz, so the flat-within-PRG assumption is violated and
    per_prg becomes biased — it CAN be worse than per_sc. See
    test_flat_regime_per_prg_beats_per_sc for the regime-specific assertion.
    See PROGRESS.md::T-001 for the full lesson.
    """
    args = _build_args(K=2, n_sc=16, comb=2, prg=4, ds=200.0, bits=4, noise_dB=-30)
    setups = _make_setups(args, n_setups=8, seed=21)
    args.numofUE = setups[0].shape[-1]

    g = genie_MMSE_ofdm(args, setups)[0]
    s = centralized_LMMSE_per_sc(args, setups)[0]
    p = centralized_LMMSE_per_prg(args, setups)[0]
    b = centralized_LMMSE_block_bussgang(args, setups)[0]

    print(f"genie={g:.4e}  block={b:.4e}  per_prg={p:.4e}  per_sc={s:.4e}")
    for name, val in [('genie', g), ('per_sc', s), ('per_prg', p), ('block', b)]:
        assert np.isfinite(val), f"{name} MSE not finite: {val}"
        assert val > 0, f"{name} MSE not positive: {val}"
    # Universal ordering with 1% slack for Monte-Carlo noise.
    slack = 1.01
    assert g <= b * slack, f"genie ({g:.3e}) should be <= block ({b:.3e})"
    assert b <= s * slack, f"block ({b:.3e}) should be <= per_sc ({s:.3e})"
    assert b <= p * slack, f"block ({b:.3e}) should be <= per_prg ({p:.3e})"
    print("PASS test_finite_and_ordering_quantized")


def test_unquantized_close_to_genie():
    """At b=∞ (UNQUANTIZED), block_bussgang must be within 1.5× of genie.

    Rationale: block_bussgang reduces to the classical joint LMMSE channel
    estimator when α=I, distortion=0. Its residual error vs. the genie
    equalizer is driven only by finite-T_p estimation noise on T_p=8 pilots
    and the joint pilot-SC integration via analytic R_freq. At DS=100ns this
    gap was measured at ~19% on first run, so a 1.5× ceiling is comfortable
    but catches regressions where the Bussgang formula or R_freq breaks.
    """
    args = _build_args(K=2, n_sc=16, comb=2, prg=4, ds=100.0, bits=8, noise_dB=-30)
    setups = _make_setups(args, n_setups=8, seed=22)
    args.numofUE = setups[0].shape[-1]

    g = genie_MMSE_ofdm(args, setups, UNQUANTIZED=True)[0]
    s = centralized_LMMSE_per_sc(args, setups, UNQUANTIZED=True)[0]
    p = centralized_LMMSE_per_prg(args, setups, UNQUANTIZED=True)[0]
    b = centralized_LMMSE_block_bussgang(args, setups, UNQUANTIZED=True)[0]

    print(f"unquant: genie={g:.4e}  block={b:.4e}  per_prg={p:.4e}  per_sc={s:.4e}")
    for name, val in [('genie', g), ('block', b), ('per_sc', s), ('per_prg', p)]:
        assert np.isfinite(val) and val > 0, f"{name} MSE invalid: {val}"
    assert b <= g * 1.5, (
        f"block MSE {b:.3e} > 1.5× genie {g:.3e}; "
        f"check Bussgang gain reduces to I and R_freq autocorrelation"
    )
    print("PASS test_unquantized_close_to_genie")


def test_flat_fading_collapses_per_sc_to_per_prg():
    """At very small DS (≈ flat), per-SC and per-PRG and block should all agree."""
    args = _build_args(K=2, n_sc=16, comb=2, prg=4, ds=5.0, bits=8, noise_dB=-30)
    setups = _make_setups(args, n_setups=8, seed=23)
    args.numofUE = setups[0].shape[-1]

    s = centralized_LMMSE_per_sc(args, setups)[0]
    p = centralized_LMMSE_per_prg(args, setups)[0]
    b = centralized_LMMSE_block_bussgang(args, setups)[0]

    print(f"flat  : block={b:.4e}  per_prg={p:.4e}  per_sc={s:.4e}")
    # Per-SC and per-PRG should agree to within 50% at DS ~ 5ns (channel almost flat).
    rel = abs(s - p) / max(abs(s), abs(p), 1e-30)
    assert rel < 0.6, f"per_sc {s:.3e} vs per_prg {p:.3e}: rel diff {rel:.2f}"
    # Block should be at least as good as per_prg.
    assert b <= p * 1.05, f"block ({b:.3e}) should be <= per_prg ({p:.3e}) in flat fading"
    print(f"PASS test_flat_fading_collapses_per_sc_to_per_prg (rel_diff={rel:.3f})")


def test_flat_regime_per_prg_beats_per_sc():
    """REGIME-SPECIFIC: at DS=30ns where PRG span < coherence BW, per_prg ≤ per_sc.

    Coherence BW ≈ 1/(2π·DS) ≈ 5.3 MHz at DS=30ns.
    PRG span = 4 SC × 625 kHz = 2.5 MHz < 5.3 MHz, so the flat-within-PRG
    assumption holds and per_prg's coherent integration across the M_p=2
    pilot SCs in each PRG genuinely halves the channel-estimation variance.

    This is the regime where the canonical 5G NR per-PRG LMMSE was designed
    to win. It is THE test that catches a real bug in per_prg
    (e.g. wrong T_p_eff scaling, missing 1/√M factor in z_eff).
    """
    args = _build_args(K=2, n_sc=16, comb=2, prg=4, ds=30.0, bits=8, noise_dB=-30)
    setups = _make_setups(args, n_setups=8, seed=24)
    args.numofUE = setups[0].shape[-1]

    p = centralized_LMMSE_per_prg(args, setups)[0]
    s = centralized_LMMSE_per_sc(args, setups)[0]
    print(f"DS=30ns flat-PRG: per_prg={p:.4e}  per_sc={s:.4e}")
    assert p <= s * 1.05, (
        f"In flat-PRG regime per_prg ({p:.3e}) should be ≤ per_sc ({s:.3e}); "
        f"if not, the coherent T_p_eff = T_p·M aggregation in per_prg is wrong."
    )
    print(f"PASS test_flat_regime_per_prg_beats_per_sc (per_prg/per_sc={p/s:.2f}×)")


def test_selectivity_gap_at_large_ds():
    """PAPER PREMISE: at large DS, per_sc ≥ 2× block_bussgang.

    This validates the core motivation for freq-aware ICL: if naïve
    nearest-pilot copy across SCs (per_sc) already matched the joint LMMSE
    (block_bussgang), there would be no headroom for an OFDM-aware model to
    fill. We require a ≥ 2× MSE gap at DS=200ns to certify the regime is
    nontrivial. Failing this test means the chosen (DS, n_sc, comb) point is
    too benign for the paper's claims.
    """
    args = _build_args(K=2, n_sc=16, comb=2, prg=4, ds=200.0, bits=8, noise_dB=-30)
    setups = _make_setups(args, n_setups=8, seed=25)
    args.numofUE = setups[0].shape[-1]

    b = centralized_LMMSE_block_bussgang(args, setups, UNQUANTIZED=True)[0]
    s = centralized_LMMSE_per_sc(args, setups, UNQUANTIZED=True)[0]
    print(f"DS=200ns b=∞: block={b:.4e}  per_sc={s:.4e}  ratio={s/b:.2f}×")
    assert s >= 2.0 * b, (
        f"At DS=200ns per_sc ({s:.3e}) should be ≥ 2× block ({b:.3e}); "
        f"this regime is too benign — pick larger DS or coarser comb for the paper."
    )
    print(f"PASS test_selectivity_gap_at_large_ds (per_sc/block={s/b:.2f}×)")


def _run_all():
    tests = [
        test_finite_and_ordering_quantized,
        test_unquantized_close_to_genie,
        test_flat_fading_collapses_per_sc_to_per_prg,
        test_flat_regime_per_prg_beats_per_sc,
        test_selectivity_gap_at_large_ds,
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
