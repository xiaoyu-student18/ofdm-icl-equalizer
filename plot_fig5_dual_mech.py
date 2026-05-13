"""Fig.5 -- Dual mechanism: explicit prompt + implicit codebook signature.

Clean minimal design: two solid curves (MSE vs prompt_b for true_b ∈ {4, 8})
and two horizontal dashed lines (T1 zero-prompt baseline per true_b). The
curve dip at prompt_b = true_b and the closeness of the T1 baseline to the
dip together tell the dual-mechanism story; §4.3 text reads off the
numbers (matching dip, mismatch penalty, T1 ≈ matched dip).

Output: fig5_dual_mech.pdf + fig5_dual_mech.png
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
    'lines.markersize': 8,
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


PROMPT_MISMATCH = {
    4: np.array([0.0674, 0.0466, 0.0397, 0.0391, 0.0395, 0.0396, 0.0395, 0.0396]),
    8: np.array([0.0555, 0.0351, 0.0281, 0.0266, 0.0265, 0.0265, 0.0265, 0.0265]),
}
PROMPT_BITS = np.arange(1, 9)

C4 = '#2e8b3d'
C8 = '#b8351f'


def main():
    with open('results_all_ckpts.pkl', 'rb') as f:
        e1 = pickle.load(f)
    t1_b4 = e1['ckpts']['T1']['results'][4][0]
    t1_b8 = e1['ckpts']['T1']['results'][8][0]

    mse4 = PROMPT_MISMATCH[4]
    mse8 = PROMPT_MISMATCH[8]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))

    ax.plot(PROMPT_BITS, mse4,
            linestyle='-', color=C4, marker='s',
            markerfacecolor=C4, markeredgewidth=0,
            label=r'true $b = 4$ (prompt sweep)')
    ax.plot(PROMPT_BITS, mse8,
            linestyle='-', color=C8, marker='o',
            markerfacecolor=C8, markeredgewidth=0,
            label=r'true $b = 8$ (prompt sweep)')

    ax.axhline(t1_b4, color=C4, linestyle='--', linewidth=1.7, alpha=0.85,
               label=r'T1 zero-prompt ($b=4$)')
    ax.axhline(t1_b8, color=C8, linestyle='--', linewidth=1.7, alpha=0.85,
               label=r'T1 zero-prompt ($b=8$)')

    ax.set_xticks(PROMPT_BITS)
    ax.set_xlabel(r'Prompt bit $b_{\mathrm{prompt}}$ fed to model')
    ax.set_ylabel(r'Test MSE')
    ax.set_yscale('log')
    ax.set_xlim(0.5, 8.5)
    ax.set_ylim(0.022, 0.085)
    ax.grid(True, which='major', axis='both')
    ax.grid(True, which='minor', axis='y', alpha=0.15)

    leg = ax.legend(loc='upper right', framealpha=0.95,
                    edgecolor='0.25', fancybox=False)
    leg.get_frame().set_linewidth(0.8)

    plt.tight_layout(pad=0.3)
    plt.savefig('fig5_dual_mech.pdf')
    plt.savefig('fig5_dual_mech.png')
    print("Saved: fig5_dual_mech.pdf, fig5_dual_mech.png")

    print("\n--- Fig.5 dual mechanism numerical evidence ---")
    print(f"true_b=4: matching MSE = {mse4[3]:.4f}  worst = {mse4.max():.4f} "
          f"({mse4.max()/mse4[3]:.2f}x)  T1 = {t1_b4:.4f} ({t1_b4/mse4[3]:.2f}x)")
    print(f"true_b=8: matching MSE = {mse8[7]:.4f}  worst = {mse8.max():.4f} "
          f"({mse8.max()/mse8[7]:.2f}x)  T1 = {t1_b8:.4f} ({t1_b8/mse8[7]:.2f}x)")


if __name__ == "__main__":
    main()
