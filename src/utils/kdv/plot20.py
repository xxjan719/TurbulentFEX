"""Paper-style high-order moments to T = 20 (training data end at T = 10, dashed line): ground truth (black),
FEX-TFDM (orange), FEX-SRAN (pink), FEX-VAE (green); all with the feedback expression of their own pipeline."""
import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
M4 = ((0, 0, 0, 0), (1, 1, 1, 1), (2, 2, 2, 2), (0, 0, 1, 1))
M6 = ((0, 0, 0, 0, 0, 0), (1, 1, 1, 1, 1, 1), (2, 2, 2, 2, 2, 2), (0, 0, 1, 1, 2, 2))
ROWS = [((0, 1, 2), 'Low modes\n' + r'$(a_1,a_2,a_3)$'), ((3, 4, 5), 'High modes\n' + r'$(a_5,a_{11},a_{16})$')]
t = np.arange(2001) * 0.01
def central(U, tup, cols):
    V = U[:, list(cols), :].astype(np.float64); C = V - V.mean(0, keepdims=True); P = np.ones((len(V), V.shape[2]))
    for i in tup: P = P * C[:, i, :]
    return P.mean(0)
data = {'gt': np.load(model_path('traj_truth20.npy')), 'tfdm': np.load(model_path('traj20_tfdm.npy')), 'sran': np.load(model_path('traj20_sran.npy')), 'vae': np.load(model_path('traj20_vae.npy'))}
STY = [('gt', 'Ground Truth', 'black', 2.0), ('tfdm', 'FEX-TFDM', '#ff7f0e', 1.6), ('sran', 'FEX-SRAN', '#e377c2', 1.6), ('vae', 'FEX-VAE', '#2ca02c', 1.6)]
fs = 28
fig, axes = plt.subplots(2, 8, figsize=(5.5 * 8, 4.25 * 2), sharex=True)
for r, (cols, rlab) in enumerate(ROWS):
    c = 0
    for order, tups in ((4, M4), (6, M6)):
        for tup in tups:
            ax = axes[r, c]
            for key, lab, colr, lw in STY: ax.plot(t, central(data[key], tup, cols), '-', color=colr, lw=lw)
            ax.axvline(10, color='gray', ls='--', lw=1.0)
            if r == 0: ax.set_title(rf'$\langle M^{{({order})}}\rangle_{{{"".join(str(i + 1) for i in tup)}}}$', fontsize=fs)
            if c == 0: ax.set_ylabel(rlab, fontsize=fs - 2, labelpad=16)
            if r == 1: ax.set_xlabel('Time', fontsize=fs)
            ax.tick_params(axis='both', labelsize=fs - 6); ax.grid(True, alpha=0.25, linestyle='-', linewidth=0.6)
            ax.yaxis.get_offset_text().set_fontsize(fs - 8); c += 1
handles = [Line2D([0], [0], color=colr, lw=2.5, label=lab) for _, lab, colr, _ in STY]
fig.legend(handles=handles, loc='upper center', ncol=4, fontsize=fs, frameon=False, bbox_to_anchor=(0.5, 1.03), borderaxespad=0.0)
plt.tight_layout(rect=[0.03, 0.02, 1, 0.93])
plt.savefig(fig_path('kdv32_high_order_moments_T20_2x8_grid.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(fig_path('kdv32_high_order_moments_T20_2x8_grid.png'), dpi=110, bbox_inches='tight')
# table: moment errors (mean over 32 states) on [0,10] and (10,20]
T = np.load(model_path('mom_truth20.npy')); out = []
for k in ['tfdm', 'sran', 'vae', 'floor']:
    M = np.load(model_path(f'mom20_{k}.npy'))
    for a, b, nm in [(0, 1001, '0-10'), (1001, 2001, '10-20')]:
        e = np.nanmean(np.abs(M[a:b] - T[a:b]), axis=(0, 2)); out.append(f'{k:6s} t {nm:6s} mean {e[0]:.4f}  var {e[1]:.4f}  skew {e[2]:.4f}  kurt {e[3]:.4f}')
open(table_path('moments_T20_table.txt'), 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
