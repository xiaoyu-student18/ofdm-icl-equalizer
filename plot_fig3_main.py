"""Fig.3 -- Bit-sweep main result (PLAN_v3 §三, paper §4.1).

Clean minimal design: three curves (ICL FM with ±1σ band / per-PRG LMMSE /
Genie MMSE) over b ∈ {1..8}. OOD bits marked with star superscript on the
x-tick labels; no annotations, no shaded regions -- the analysis text in §4.1
calls out the gain numbers.
"""

import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['CMU Serif', 'DejaVu Serif', 'Times New Roman'],
    'mathtext.fontset': 'cm',
    'font.size': 11,
    'axes.labelsize': 13,
    'axes.titlesize': 13,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 10.5,
    'axes.linewidth': 1.0,
    'xtick.major.width': 1.0,
    'ytick.major.width': 1.0,
    'xtick.major.size': 4.5,
    'ytick.major.size': 4.5,
    'xtick.minor.size': 2.6,
    'ytick.minor.size': 2.6,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'lines.linewidth': 2.2,
    'lines.markersize': 7.5,
    'grid.linewidth': 0.45,
    'grid.alpha': 0.32,
    'grid.linestyle': '--',
    'grid.color': '0.65',
    'legend.frameon': True,
    'legend.framealpha': 0.95,
    'legend.edgecolor': '0.25',
    'legend.handlelength': 2.2,
    'legend.borderpad': 0.45,
    'legend.labelspacing': 0.4,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.dpi': 320,
    'savefig.bbox': 'tight',
})

OOD_BITS = {3, 5, 7}

COL_ICL   = '#1f5fa6'
COL_LMMSE = '#b8351f'
COL_GENIE = '#4a4a4a'


def main():
    with open('results_all_ckpts.pkl', 'rb') as f:
        data = pickle.load(f)
    bits = data['bits']
    bits_arr = np.array(bits, dtype=float)

    t0 = np.array([data['ckpts']['T0']['results'][b][0] for b in bits])
    t3 = np.array([data['ckpts']['T3']['results'][b][0] for b in bits])
    icl_mean = (t0 + t3) / 2.0
    icl_std = np.abs(t0 - t3) / np.sqrt(2.0)
    icl_lower = np.maximum(icl_mean - icl_std, 1e-5)
    icl_upper = icl_mean + icl_std

    lmmse_med = np.array([data['lmmse_per_prg'][b][0] for b in bits])
    genie_med = np.array([data['genie'][b][0] for b in bits])

    fig, ax = plt.subplots(figsize=(6.4, 4.2))

    ax.fill_between(bits_arr, icl_lower, icl_upper,
                    color=COL_ICL, alpha=0.22, linewidth=0,
                    zorder=2, label='_nolegend_')

    ax.plot(bits_arr, genie_med,
            linestyle=':', color=COL_GENIE,
            marker='^', markersize=7, markerfacecolor=COL_GENIE,
            markeredgewidth=0, zorder=3,
            label=r'Genie MMSE (oracle)')

    ax.plot(bits_arr, lmmse_med,
            linestyle='--', color=COL_LMMSE,
            marker='s', markersize=7, markerfacecolor=COL_LMMSE,
            markeredgewidth=0, zorder=4,
            label=r'LMMSE per-PRG')

    ax.plot(bits_arr, icl_mean,
            linestyle='-', color=COL_ICL,
            marker='o', markersize=8, markerfacecolor=COL_ICL,
            markeredgewidth=0, zorder=5,
            label=r'ICL FM (ours, $\pm 1\sigma$)')

    ax.set_xticks(bits_arr)
    xtick_labels = [f'{int(b)}$^\\ast$' if int(b) in OOD_BITS else str(int(b))
                    for b in bits_arr]
    ax.set_xticklabels(xtick_labels)
    ax.set_xlabel(r'Fronthaul quantization bit $b$  ($^{\ast}$ = OOD)')
    ax.set_ylabel(r'Test MSE')
    ax.set_yscale('log')
    ax.set_xlim(0.5, 8.5)
    ax.set_ylim(0.0015, 2.5)
    ax.grid(True, which='major', axis='both')
    ax.grid(True, which='minor', axis='y', alpha=0.15)

    leg = ax.legend(loc='lower left', framealpha=0.95,
                    edgecolor='0.25', fancybox=False)
    leg.get_frame().set_linewidth(0.8)

    plt.tight_layout(pad=0.3)
    plt.savefig('fig3_main.pdf')
    plt.savefig('fig3_main.png')
    print("Saved: fig3_main.pdf, fig3_main.png")

    print("\n--- Fig.3 numerical data ---")
    print(f"{'bit':<5}{'ICL_mean':<12}{'ICL_std':<12}{'LMMSE_med':<12}{'Genie_med':<12}{'ICL/LMMSE':<10}")
    for i, b in enumerate(bits):
        ood = '*' if b in OOD_BITS else ' '
        print(f"{b}{ood:<4}{icl_mean[i]:<12.4f}{icl_std[i]:<12.4f}"
              f"{lmmse_med[i]:<12.4f}{genie_med[i]:<12.4f}"
              f"{lmmse_med[i] / icl_mean[i]:<10.2f}")


if __name__ == "__main__":
    main()
