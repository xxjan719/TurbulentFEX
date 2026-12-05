"""Dispatch KdV pipeline steps without new top-level scripts.

Usage from existing entrypoints, or directly:
  python -m utils.kdv.run stage1 -- --trees 60 --iters 10
  python -m utils.kdv.run stage2 -- B_stage1.npy stage1
  python -m utils.kdv.run feedback_gen -- gen_samples_stage1.npy cal
  python -m utils.kdv.run wsindy -- mean
"""
from __future__ import annotations
import runpy
import sys
from pathlib import Path

STEPS = {
    'stage1': 'stage1.py',
    'stage1_second': 'stage1_second.py',
    'stage2': 'stage2.py',
    'stage2_alt': 'stage2_alt.py',
    'feedback': 'feedback_gen.py',
    'feedback_gen': 'feedback_gen.py',
    'feedback_ols': 'feedback_ols.py',
    'feedback_basic': 'feedback.py',
    'wsindy': 'wsindy_kdv.py',
    'rollout': 'rollout20.py',
    'rollout20': 'rollout20.py',
    'predict_moments': 'predict_moments.py',
    'evaluate': 'evaluate.py',
    'approx_error': 'approx_error_kdv.py',
    'diag_heun_fit': 'diag_heun_fit.py',
    'table': 'table_kdv_v2.py',
    'plot20': 'plot20.py',
    'plot_pre_post': 'plot_pre_post.py',
    'plot_high_moments': 'plot_high_moments_paper.py',
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in {'-h', '--help'}:
        print('KdV steps:', ', '.join(sorted(STEPS)))
        print('Example: python -m utils.kdv.run stage1 -- --trees 60 --iters 10')
        return 0
    step = argv[0]
    if step not in STEPS:
        raise SystemExit(f'Unknown KdV step {step!r}. Choose from: {", ".join(sorted(STEPS))}')
    rest = argv[1:]
    if rest[:1] == ['--']:
        rest = rest[1:]
    script = Path(__file__).resolve().parent / STEPS[step]
    # Scripts parse sys.argv[1:]; present as if invoked directly.
    sys.argv = [str(script), *rest]
    runpy.run_path(str(script), run_name='__main__')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
