"""Before vs after feedback, paper style, prediction to T = 20 (training data end at T = 10, dashed line).
Rows: FEX-TFDM, FEX-SRAN, FEX-VAE. Columns: 4th/6th-order central moments of low modes (a1,a2,a3) and
high modes (a5,a11,a16). Curves: ground truth (black), Stage I expression + Stage II trained on Stage I residuals
(blue), feedback expression + Stage II trained on the feedback residuals (orange)."""
import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
COLS = [((0, 1, 2), (0, 0, 0, 0)), ((0, 1, 2), (0, 0, 1, 1)), ((0, 1, 2), (0, 0, 0, 0, 0, 0)), ((0, 1, 2), (0, 0, 1, 1, 2, 2)),
        ((3, 4, 5), (0, 0, 0, 0)), ((3, 4, 5), (0, 0, 1, 1)), ((3, 4, 5), (0, 0, 0, 0, 0, 0)), ((3, 4, 5), (0, 0, 1, 1, 2, 2))]
ROWS = [('tfdm', 'FEX-TFDM'), ('sran', 'FEX-SRAN'), ('vae', 'FEX-VAE')]
t = np.arange(2001) * 0.01
def central(U, tup, cols):
    V = U[:, list(cols), :].astype(np.float64); C = V - V.mean(0, keepdims=True); P = np.ones((len(V), V.shape[2]))
    for i in tup: P = P * C[:, i, :]
    return P.mean(0)
GT = np.load(model_path('traj_truth20.npy'))
cache = {c: central(GT, tup, cols) for c, (cols, tup) in enumerate(COLS)}
fs = 28
fig, axes = plt.subplots(3, 8, figsize=(5.5 * 8, 4.25 * 3), sharex=True)
for r, (k, rlab) in enumerate(ROWS):
    pre, post = np.load(model_path(f'traj20_{k}_pre.npy')), np.load(model_path(f'traj20_{k}.npy'))
    for c, (cols, tup) in enumerate(COLS):
        ax = axes[r, c]
        ax.plot(t, cache[c], color='black', lw=2.0)
        ax.plot(t, central(pre, tup, cols), color='#1f77b4', lw=1.5)
        ax.plot(t, central(post, tup, cols), color='#ff7f0e', lw=1.5)
        ax.axvline(10, color='gray', ls='--', lw=1.0)
        if r == 0:
            ax.set_title(rf'$\langle M^{{({len(tup)})}}\rangle_{{{"".join(str(i + 1) for i in tup)}}}$', fontsize=fs)
        if c == 0: ax.set_ylabel(rlab, fontsize=fs, labelpad=16)
        if r == 2: ax.set_xlabel('Time', fontsize=fs)
        ax.tick_params(axis='both', labelsize=fs - 6); ax.grid(True, alpha=0.25, linestyle='-', linewidth=0.6)
        ax.yaxis.get_offset_text().set_fontsize(fs - 8)
handles = [Line2D([0], [0], color='black', lw=2.5, label='Ground Truth'),
           Line2D([0], [0], color='#1f77b4', lw=2.5, label='Stage I + Stage II (before feedback)'),
           Line2D([0], [0], color='#ff7f0e', lw=2.5, label='Feedback + Stage II (after feedback)')]
fig.legend(handles=handles, loc='upper center', ncol=3, fontsize=fs, frameon=False, bbox_to_anchor=(0.5, 1.045), borderaxespad=0.0)
plt.tight_layout(rect=[0.03, 0.02, 1, 0.92])
for c0, lab in ((0, r'Low modes $(u_1,u_2,u_3)=(a_1,a_2,a_3)$'), (4, r'High modes $(u_1,u_2,u_3)=(a_5,a_{11},a_{16})$')):
    x0 = axes[0, c0].get_position().x0; x1 = axes[0, c0 + 3].get_position().x1; y = axes[0, c0].get_position().y1 + 0.045
    fig.text((x0 + x1) / 2, y, lab, ha='center', va='bottom', fontsize=fs)
    fig.add_artist(Line2D([x0, x1], [y - 0.006, y - 0.006], transform=fig.transFigure, color='gray', lw=1.0))
plt.savefig(fig_path('kdv32_before_after_feedback_T20_3x8_grid.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(fig_path('kdv32_before_after_feedback_T20_3x8_grid.png'), dpi=110, bbox_inches='tight')
T = np.load(model_path('mom_truth20.npy')); out = []
for k, lab in ROWS + [('floor', 'MC floor')]:
    for suf, nm in ([('_pre', 'before'), ('', 'after')] if k != 'floor' else [('', '')]):
        M = np.load(model_path(f'mom20_{k}{suf}.npy')); row = f'{lab:9s} {nm:6s}'
        for a, b in ((0, 1001), (1001, 2001)):
            e = np.nanmean(np.abs(M[a:b] - T[a:b]), axis=(0, 2)); row += f' | mean {e[0]:.4f} var {e[1]:.4f} skew {e[2]:.3f} kurt {e[3]:.3f}'
        out.append(row)
open(table_path('moments_before_after_T20.txt'), 'w').write('columns: t in [0,10] | t in (10,20]\n' + '\n'.join(out) + '\n'); print('\n'.join(out))
