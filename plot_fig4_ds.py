"""Fig.4 -- ICL advantage over LMMSE per-PRG as delay spread grows.

Clean minimal design: three curves (one per representative bit) showing the
LMMSE/ICL MSE ratio vs DS. The ratio grows monotonically as DS exceeds the
per-PRG coherence band -- no annotations needed; §4.2 text reads off the
numbers (1×→27× at b=8 as DS goes 10→500 ns).

Output: fig4_ds.pdf + fig4_ds.png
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

REPR_BITS = [1, 4, 8]
BIT_STYLES = {
    1: dict(color='#1f5fa6', marker='o'),
    4: dict(color='#2e8b3d', marker='s'),
    8: dict(color='#b8351f', marker='^'),
}


def main():
    with open('results_ds_sweep.pkl', 'rb') as f:
        data = pickle.load(f)
    ds_list = np.array(data['ds_list'])
    results = data['results']

    fig, ax = plt.subplots(figsize=(6.4, 4.2))

    for b in REPR_BITS:
        ratios = np.array([
            results[ds]['lmmse'][b]['median'] / results[ds]['icl'][b][0]
            for ds in ds_list
        ])
        st = BIT_STYLES[b]
        ax.plot(ds_list, ratios,
                linestyle='-', color=st['color'],
                marker=st['marker'], markerfacecolor=st['color'],
                markeredgewidth=0,
                label=rf'$b = {b}$')

    ax.set_xlabel(r'Delay spread DS (ns)')
    ax.set_ylabel(r'MSE gain over LMMSE per-PRG ($\times$)')
    ax.set_xscale('log')
    ax.set_xticks([10, 30, 100, 300, 500])
    ax.set_xticklabels(['10', '30', '100', '300', '500'])
    ax.set_xlim(8, 640)
    ax.set_ylim(0, 30)
    ax.grid(True, which='major', axis='both')
    ax.grid(True, which='minor', axis='x', alpha=0.15)

    leg = ax.legend(loc='upper left', framealpha=0.95,
                    edgecolor='0.25', fancybox=False,
                    title=r'Quantization bit')
    leg.get_frame().set_linewidth(0.8)
    leg.get_title().set_fontsize(10.5)

    plt.tight_layout(pad=0.3)
    plt.savefig('fig4_ds.pdf')
    plt.savefig('fig4_ds.png')
    print("Saved: fig4_ds.pdf, fig4_ds.png")

    print("\n--- Fig.4 ICL/LMMSE gain ratio ---")
    print(f"{'DS (ns)':<10}{'b=1':<10}{'b=4':<10}{'b=8':<10}")
    for ds in ds_list:
        row = [f'{ds:<10.0f}']
        for b in REPR_BITS:
            icl = results[ds]['icl'][b][0]
            lm = results[ds]['lmmse'][b]['median']
            row.append(f'{lm / icl:<10.2f}')
        print(''.join(row))


if __name__ == "__main__":
    main()
