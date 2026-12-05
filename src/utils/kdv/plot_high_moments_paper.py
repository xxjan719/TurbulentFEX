"""KdV-32 high-order mixed central moments in the paper's style (utils/plot.py,
plot_discussion_choice5_high_order_moments_grid): rows = state triads, 8 columns = orders 4 and 5 with the
repository's index tuples (MOMENT_4_INDICES, MOMENT_5_INDICES), black ground truth, light grid, legend on top."""
import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
# KdV states are close to symmetric in law, so odd mixed moments are ~0; use even orders 4 and 6
M4 = ((0, 0, 0, 0), (1, 1, 1, 1), (2, 2, 2, 2), (0, 0, 1, 1))
M6 = ((0, 0, 0, 0, 0, 0), (1, 1, 1, 1, 1, 1), (2, 2, 2, 2, 2, 2), (0, 0, 1, 1, 2, 2))
ROWS = [((0, 1, 2), 'Low modes\n' + r'$(a_1,a_2,a_3)$'), ((3, 4, 5), 'High modes\n' + r'$(a_5,a_{11},a_{16})$')]
t = np.arange(1001) * 0.01
UMAX = 2 * float(np.abs(np.load(model_path('traj_truth.npy'))).max())     # diverging = leaves twice the truth's range
def load(f):
    U = np.load(f).astype(np.float64); ok = np.nan_to_num(np.abs(U), nan=1e9).max((1, 2)) < UMAX
    return U[ok], int((~ok).sum())
def central(U, tup, cols):
    V = U[:, list(cols), :]; C = V - V.mean(0, keepdims=True); P = np.ones((len(V), V.shape[2]))
    for i in tup: P = P * C[:, i, :]
    return P.mean(0)
data = {'gt': load(model_path('traj_truth.npy')), 'st1': load(model_path('traj_stage1.npy')), 'fb': load(model_path('traj_feedback.npy'))}
print({k: v[1] for k, v in data.items()}, 'trajectories removed (diverged)')
STY = [('gt', 'Ground Truth', 'black', 2.0), ('st1', 'FEX-TFDM (Stage I, no feedback)', '#1f77b4', 1.6),
       ('fb', 'FEX-TFDM (with feedback)', '#ff7f0e', 1.6)]
fs, fsx, fsy = 28, 28, 28
fig, axes = plt.subplots(2, 8, figsize=(5.5 * 8, 4.25 * 2), sharex=True)
for r, (cols, rlab) in enumerate(ROWS):
    c = 0
    for order, tups in ((4, M4), (6, M6)):
        for tup in tups:
            ax = axes[r, c]
            for key, lab, colr, lw in STY: ax.plot(t, central(data[key][0], tup, cols), '-', color=colr, lw=lw)
            if r == 0: ax.set_title(rf'$\langle M^{{({order})}}\rangle_{{{"".join(str(i + 1) for i in tup)}}}$', fontsize=fs)
            if c == 0: ax.set_ylabel(rlab, fontsize=fsy - 2, labelpad=16)
            if r == 1: ax.set_xlabel('Time', fontsize=fsx)
            ax.tick_params(axis='both', labelsize=fsy - 6); ax.grid(True, alpha=0.25, linestyle='-', linewidth=0.6)
            ax.yaxis.get_offset_text().set_fontsize(fsy - 8)
            c += 1
handles = [Line2D([0], [0], color=colr, lw=2.5, label=lab) for _, lab, colr, _ in STY]
fig.legend(handles=handles, loc='upper center', ncol=3, fontsize=fs, frameon=False, bbox_to_anchor=(0.5, 1.03), borderaxespad=0.0)
plt.tight_layout(rect=[0.03, 0.02, 1, 0.93])
plt.savefig(fig_path('kdv32_high_order_moments_order46_2x8_grid.pdf'), dpi=300, bbox_inches='tight')
plt.savefig(fig_path('kdv32_high_order_moments_order46_2x8_grid.png'), dpi=110, bbox_inches='tight')
