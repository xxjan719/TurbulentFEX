# Finite Expression Method for Turbulent Dynamics with High-Order Moment Recovery

**Two-stage data-driven modeling for turbulent dynamical systems — symbolic drift discovery + generative stochastic correction.**

This repository implements the finite expression framework for turbulent dynamics with high-order moment recovery:

1. **Stage 1 (`1stage_deterministic.py`)** learns a compact symbolic/feature-based drift model (FEX).
2. **Stage 2 (`2stage_stochastic_time_*.py`)** learns stochastic corrections (single-net or ensemble) on top of the deterministic core.

The repo also includes a WSINDy comparison workflow for MC-triad datasets (`comparison_wsindy.py`) and plotting/diagnostics utilities for learned dynamics.

## Contents

- [Install](#install)
- [Quickstart](#quickstart)
- [WSINDy workflow](#wsindy-workflow)
- [KdV-32 example](#kdv-32-example)
- [Repository layout](#repository-layout)
- [Dependencies](#dependencies)

## Install

For this repo setup, use the direct config-based install flow:

```bash
cd src
python config.py
```



## Quickstart

### 1) Stage 1: deterministic drift discovery

```bash
cd src
python 1stage_deterministic.py --params_name cascade --DEVICE cpu
```

### 2) Stage 2: stochastic model learning (time-dependent or time-independent)

```bash
cd src
python 2stage_stochastic_time_dependent.py
# or
python 2stage_stochastic_time_independent.py
```

Use the time-dependent or time-independent Stage-2 script according to your final discussion setup.  
The discussion/test run generates the full set of discussion outputs, and the WSINDy workflow below is part of that same evaluation flow.

### Perturbed cascade

Perturbed cascade uses the same Stage-I and time-independent Stage-II entry points.
Its batch orchestration and checkpoint helpers are inside `src/1stage_deterministic.py`;
shared result-path and input checks are in `src/config.py`.

From the repository root:

```bash
python src/1stage_deterministic.py --params_name perturbed_cascade \
    --PERTURB_EPSILON 0.2 --SEED 1234 --DEVICE cuda:0 --STAGE1_ACTION all \
    --SIM_TRAJECTORIES 1000 --TRAINING_DETER_SAMPLES 700
python src/2stage_stochastic_time_independent.py --params_name perturbed_cascade \
    --PERTURB_EPSILON 0.2 --SEED 1234 --DEVICE cuda:0
```

Stage II retains choices 1 (TFDM: ODE targets), 2 (VAE), 3 (SRAN: direct residual), and 4 (evaluation).
Add `--STAGE2_CHOICE 1`, `2`, `3`, or `4` for noninteractive execution.
The Slurm array indexes **dimensions 1, 2, and 3**, all with **seed 1234**.
Prepare the shared dataset once, run the three searches, then fit the three
equations together and run one time-independent Stage-II job. From the repository
root, submit the dependency chain:

```bash
prep_job=$(sbatch --parsable --array=1 src/slurm/srun_perturbed_cascade.sh prepare)
search_job=$(sbatch --parsable --dependency=afterok:"$prep_job" src/slurm/srun_perturbed_cascade.sh search)
fit_job=$(sbatch --parsable --array=1 --dependency=afterok:"$search_job" src/slurm/srun_perturbed_cascade.sh integrate)
stage2_job=$(sbatch --parsable --dependency=afterok:"$fit_job" src/slurm/srun_perturbed_cascade_stage2.sh)
sbatch --dependency=afterok:"$stage2_job" src/slurm/srun_perturbed_cascade_feedback.sh
```

The `search` mode defaults to `--array=1-3`; task ID is passed directly to
`--TRAIN_WORKING_DIM`. The `prepare` and `integrate` modes each use only task 1.
Stage II is a single job with no array because it models all three components
together. The integration job also exports the final expressions and evaluates
the drift. No search task performs joint fitting or starts Stage II.
The feedback job runs once after baseline Stage II, then retrains/evaluates
time-independent Stage II using the corrected expressions.
Use this same code and output directory when resuming an interrupted task.
For example, `sbatch --array=2 src/slurm/srun_perturbed_cascade.sh search` resumes
dimension 2. If an upstream job fails or times out, resubmit the affected jobs
and queue downstream jobs against the new successful job IDs.
The original FEX tree, training settings, and other regimes' workflows are retained.
The perturbed-cascade preparation job generates one shared set of 1,000 trajectories on
`t = 0–10` with `dt = 0.01` (1,000 simulation steps, 1,001 stored states).
It fits on 700 finite trajectories and splits the remainder equally between
validation and test sets. Search remains 20 rounds with 200 trees per round
for each of dimensions 1–3, followed by 50,000 integrated fitting epochs.
Outputs use the usual CPU/GPU Results tree, with an additional
`perturbed_cascade/epsilon_0.2/seed_1234` directory for this experiment.
Use `--CASE_DIR` for a custom seed directory, or the same `OUTPUT_ROOT` for both Slurm scripts.
Human-readable records are saved in `seed_1234/noise_1.0/`, matching the existing
cases' filenames:

- `log_dimension_1_1.0.txt`, `log_dimension_2_1.0.txt`, `log_dimension_3_1.0.txt`
- `best_candidates_pool_summary_1.txt`, `_2.txt`, `_3.txt`
- `final_expressions.txt` (also under `deter1000/`)
- `log_prepare_1.0.txt`, `log_integrated_1.0.txt`, `log_evaluate_1.0.txt`
- `record_dimension_1_1.0.txt` (and dimensions 2/3), `record_integrated_1.0.txt`
- `data_record.txt`, `experiment_record.txt`, `evaluation.txt`
- `log_stage2_1_1.0.txt` through `log_stage2_4_1.0.txt`, `stage2_input_record.txt`

Text logs append on restart and capture print output, logging messages, and
runtime errors. Slurm `.out` files receive the full live output, including stderr;
the sequential `--STAGE1_ACTION all` command also forwards every child's output.
Resume/provenance information is kept in `.pt` checkpoints. New runs do not write
JSON reports. Existing legacy JSON metadata can still be read where needed.

Feedback defaults to the trained **TFDM** model and 100,000 raw generated residual
increments. It estimates covariance from those samples, refits the recovered
expression coefficients on the saved Stage-I training trajectories, and retains
all recovered terms. For perturbed cascade, quadratic-only conservation/skew
constraints, pruning and time-frequency tuning are disabled. This is the existing
expanded-basis coefficient refit, not a new FEX tree search or insertion of the true
rational perturbation. No ground-truth covariance matching is used in feedback.

The new `src/slurm/srun_perturbed_cascade_feedback.sh` creates
`epsilon_0.2/feedback_round_1/seed_1234/`. Its `noise_1.0/` contains the corrected
`final_expressions.txt`, the Stage-II copy under `deter1000/`, and
`feedback_finished_finite_expression.txt` with both the original and corrected
expressions. The original dataset is linked into this new case; stochastic caches,
models, logs and figures are generated there from scratch, preserving the baseline.
`feedback_report.txt` records the refit and the learned covariance. The feedback log
is `log_feedback_TFDM_1.0.txt` in the input case's `noise_1.0/`, also printed in Slurm
output. The normal Stage-II plotting conventions are unchanged.

Set `FEEDBACK_MODEL=SRAN` or `VAE` to select another already-trained model, or leave
the default `TFDM`. The rerun defaults to `STAGE2_CHOICES="1 2 3 4"`.
`RESIDUAL_SAMPLES` defaults to 20000 and must match the baseline model folder.
The same feedback job can be resubmitted after interruption: completed feedback
is reused only if its input signatures match, and Stage II keeps its existing
cache/retraining behavior. Incomplete feedback outputs require a new `FEEDBACK_ROUND`.
For a second feedback cycle, set `FEEDBACK_ROUND=2` and
`FEEDBACK_INPUT_CASE_DIR` to the completed first round's `seed_1234` directory.
Source manifests reject resumes across code changes; runs created before this
consolidation need a fresh output directory. Existing saved results are retained.

## WSINDy workflow (included in discussion/evaluation)

`comparison_wsindy.py` fits WSINDy on MC-triad bundles and can produce side-by-side diagnostics and rollout plots.

Example (batch mode, triad-enforced dynamics, with plots):

```bash
cd src
python comparison_wsindy.py --batch --cases equipart cascade --noise_level 1.0 \
  --wsindy_only --no_standardize --triad_interaction_only \
  --plot_wsindy --prediction_t_max 20
```

Common outputs in each case folder:

- `wsindy_fit_comparison.png`
- `wsindy_prediction_extended.png`
- `wsindy_truth_paired_tmax.png` (when `--paired_truth` is enabled)

Useful flags:

- `--all` to run all supported triad cases
- `--paired_truth` and `--paired_seed` for paired-noise validation
- `--stoch_paths`, `--plot_seed`, `--stoch_clip_margin` for rollout diagnostics
- `--no_keep_constant_terms` to drop constant terms in triad-enforced exports

## KdV-32 example

KdV **data/system** lives under `src/Example/KdV/` (like `MC_triad`).
Pipeline code is under `src/utils/kdv/` and is launched from the **existing** entrypoints with `--Model kdv` (or `--params_name kdv`).
All artifacts resolve under `src/Example/KdV/Results/` (gitignored).

Stochastic truncated KdV, 16 Fourier modes (32 real states `u = (a1,b1,...,a16,b16)`):

```text
du = [L u + B(u,u)] dt + sigma dW
```

Paper setting: `alpha = 1` (`u u_x`), `beta = 0.002` (dispersion), `sigma = 0.05`, no damping/forcing.
Data: 1000 train / 1000 test trajectories, `h = 0.01`, `T = 10` (1001 time points), RK4 drift + `sigma sqrt(h) xi`,
equipartition initial data `a_k, b_k ~ N(0, 1/32)`.

### Files in `src/Example/KdV/`

- `kdv.py` — Galerkin-truncated KdV drift
- `common.py` — simulate / `get_data()` / `Results/` paths
- `basis.py` — quadratic monomial library for expressions
- `Results/` — gitignored outputs (`data/`, `models/`, figures, tables, …)

### Generate data

```bash
cd src
python -c "from Example.KdV.common import get_data; get_data()"
```

### Run pipeline via existing scripts

```bash
cd src

# Stage I search  (forwards to utils.kdv.stage1)
python 1stage_deterministic.py --Model kdv --params_name kdv \
  --KDV_ARGS "--trees 60 --iters 10 --sub 20000 --adam 20"

# Stage I second training on pool index 2
python 1stage_deterministic.py --Model kdv --params_name kdv \
  --KDV_STEP stage1_second --KDV_ARGS "2"

# Stage II TFDM
python 2stage_stochastic_time_independent.py --Model kdv --params_name kdv \
  --KDV_ARGS "B_stage1.npy stage1"

# Stage II SRAN / VAE
python 2stage_stochastic_time_independent.py --Model kdv --params_name kdv \
  --KDV_STEP stage2_alt --KDV_ARGS "sran B_stage1.npy stage1"

# Feedback
python feedback.py --case kdv --kdv-args "gen_samples_stage1.npy cal"

# WSINDy
python comparison_wsindy.py --params_name kdv --KDV_ARGS "mean"
```

Direct module form (same code):

```bash
python -m utils.kdv.run stage1 -- --trees 60 --iters 10
python -m utils.kdv.run stage2 -- B_stage1.npy stage1
```

## Repository layout

```text
TurbulentFEX/
├── src/
│   ├── 1stage_deterministic.py
│   ├── 2stage_stochastic_time_dependent.py
│   ├── 2stage_stochastic_time_independent.py
│   ├── discussion_test.py
│   ├── comparison_wsindy.py
│   ├── NN_comparison.py
│   ├── config.py
│   ├── utils/
│   │   ├── FEX.py
│   │   ├── FEX_with_force.py
│   │   ├── ODEParser.py
│   │   ├── wsindy.py
│   │   ├── plot.py
│   │   └── ...
│   └── Example/
│       ├── MC_triad/MC_triad.py
│       ├── KdV/                 # KdV-32 scripts + Results/ (gitignored)
│       └── Tree_structure.svg
└── README.md
```

## Dependencies

Core packages used by the project include:

- `torch`
- `numpy`
- `scipy`
- `matplotlib`
- `sympy`
- `pandas`
- `scikit-learn`

## Notes

- Triad experiment data/results are under `src/Example/MC_triad/Results/` (gitignored).
- KdV experiment data/models/results are under `src/Example/KdV/Results/` (gitignored).
- For detailed script-level behavior and options, see comments/docstrings in the corresponding files under `src/`.

## Contact

If you have questions, please email:

- `xingjianxu@ufl.edu`
- `qidi@purdue.edu`
- `chunmei.wang@ufl.edu`

## License

MIT — see [LICENSE](LICENSE).
# Discussion 4: method-specific feedback and Stage-II reruns

Menu choice 3 retains the original baseline figure by default. To perform one
feedback correction separately with TFDM, VAE, and SRAN for all five regimes,
retrain each corresponding stochastic model, and plot the corrected 5×8 grid:

```bash
python -u src/discussion_test.py --DEVICE cpu --NOISE_LEVEL 1.0 \
  --RESIDUAL_SAMPLES 10000 --DISCUSSION_CHOICE 3 --DISCUSSION_FEEDBACK run
```

This keeps the existing training algorithms and settings (including 2,000 neural
network epochs) and loads baseline `second_stage_10000_constant` checkpoints.
With `--RESIDUAL_SAMPLES 10000`, the existing Discussion 4 convention runs
500,000 Monte Carlo paths per regime over t=0–20, dt=0.01. An explicit
`--DISCUSSION_TRAJECTORIES N` changes only the evaluation path count.

Each method is saved in that case at `noise_<level>/feedback/<TFDM|VAE|SRAN>/`.
The folder contains before/after expressions, a readable feedback report, text
training logs, and its own `noise_1.0/second_stage_10000_*` assets. The baseline
Stage-II dataset is reused, with residuals recomputed using that method's corrected drift.
Periodic cascade uses its current saved final expression by default.
`--DISCUSSION_PERIODIC_EXPRESSION /path/to/selected_pool_expressions.txt` selects
an explicit alternative without changing the baseline file.

Use `--DISCUSSION_FEEDBACK prepare`, `train`, or `plot` for separate phases.
`train` also performs or verifies feedback preparation. Completed training and
per-regime rollouts are reused only when recorded inputs and outputs match.
Discussion 4 writes each method under `<case>/noise_<level>/feedback/<method>/`.
`--DISCUSSION_FEEDBACK_ROOT` is only an optional override of that location.
`--DISCUSSION_RESULTS_ROOT /path/to/Results` overrides baseline lookup.
These paths work with either CPU or CUDA. No Stage-I search is rerun.

Each case first gets `noise_<level>/one_row_feed_step_comparison.pdf`
(feedback FEX-TFDM, FEX-SRAN, FEX-VAE, and OLS + Gaussian) and
`noise_<level>/origin_feedback_comparison.pdf` (previous Stage-II FEX original,
FEX feedback, and both Gaussian controls). The combined
`Results/discussion_choice4_cov_moments_grid.pdf` then stacks every case.
The per-case figures use the existing mean/std-matched
evaluation unless `--DISCUSSION_NOISE_MODE raw` is set.

Corrected training computes all 100,000 TFDM ODE rows inside the case feedback
folder. CPU feedback reruns use
disk-backed neighbor arrays and smaller ODE working batches to limit memory;
training sample counts, 2,048 neighbors and 2,000 solver steps remain unchanged.

To preview only completed equipartition SRAN/VAE runs without waiting for TFDM:

```bash
python -u src/discussion_test.py --DEVICE cpu --NOISE_LEVEL 1.0 \
  --RESIDUAL_SAMPLES 10000 --DISCUSSION_CHOICE 3 --DISCUSSION_FEEDBACK plot \
  --DISCUSSION_REGIMES equipart --DISCUSSION_FEEDBACK_METHODS SRAN VAE \
  --DISCUSSION_TRAJECTORIES 10000
```

This produces a separate 1×8 preview and omits the unfinished method. The full
five-regime run and its 500,000-path evaluation budget are unchanged.

### Equipartition reviewer baseline

```bash
python -u src/discussion_test.py --DEVICE cpu --params_name equipart \
  --NOISE_LEVEL 1.0 --RESIDUAL_SAMPLES 10000 --DISCUSSION_CHOICE 3 \
  --DISCUSSION_FEEDBACK plot --DISCUSSION_REGIMES equipart \
  --DISCUSSION_FEEDBACK_METHODS SRAN VAE --DISCUSSION_TRAJECTORIES 50000 \
  --DISCUSSION_END_TIME 10 --DISCUSSION_REGRESSION_BASELINE
```

This uses the full degree-two dictionary
`[1,u1,u2,u3,u1²,u1u2,u1u3,u2²,u2u3,u3²]` in each equation (30 free
coefficients). Ordinary least squares fits `(u[n+1]-u[n])/dt` from the same
saved training dataset used for feedback. No true coefficients enter the fit.
At each training timestamp, residual **increments** receive a Gaussian MLE
with a three-component mean and full 3×3 covariance. All finite training
trajectories are used; newly simulated evaluation paths are independent.
The ordinary fit imposes no energy/skew/damping constraints. For reporting,
`A=L-D`, `L=(A-A.T)/2`, and `D=-(A+A.T)/2`; D is therefore symmetric and may
have off-diagonal entries. The quadratic tensor is symmetric in its last two
indices. Full L, D, B, f values are exported as text.

A separate OLS + Gaussian + feedback variant performs one existing
covariance-weighted, energy/skew-constrained coefficient refit with pruning
(alpha=0.01), then refits each timestamp Gaussian. Its feedback covariance is
the analytic covariance of the fitted Gaussian mixture over training times.
The plain OLS baseline remains separately available.

Two figures compare original FEX, feedback FEX, OLS + Gaussian, and
OLS + Gaussian + feedback against paired GT: **raw** fitted/generated
increments, and the existing **calibrated** evaluation that matches each
model's increments to truth mean/std. Calibration applies to the Gaussian
controls too. Both use the existing Heun drift rollout and dt=0.01. The
Gaussian fit is not extrapolated beyond its 0–10 training interval.

Case figures and rollout caches stay in `equipart/noise_<level>/`. Completed
fits and rollouts can be resumed with matching recorded inputs.
Add TFDM to `--DISCUSSION_FEEDBACK_METHODS` once its ODE-target training is complete.
For other Discussion 4 plots, `--DISCUSSION_NOISE_MODE raw` disables the
legacy calibration; the default remains `calibrated`.

To show FEX through t=20 while the timestamp-fitted Gaussian curves stop at
their training support (t=10), preserving the original mean/std-matched
evaluation:

```bash
python -u src/discussion_test.py --DEVICE cpu --params_name equipart \
  --NOISE_LEVEL 1.0 --RESIDUAL_SAMPLES 10000 --DISCUSSION_CHOICE 3 \
  --DISCUSSION_FEEDBACK plot --DISCUSSION_REGIMES equipart \
  --DISCUSSION_FEEDBACK_METHODS SRAN VAE --DISCUSSION_TRAJECTORIES 50000 \
  --DISCUSSION_END_TIME 20 --DISCUSSION_REGRESSION_BASELINE \
  --DISCUSSION_REVIEWER_NOISE_MODES calibrated
```

A vertical line marks the end of Gaussian support. No Gaussian parameters
are repeated, frozen, or extrapolated after t=10. Error records separate the
shared 0–10 interval from FEX-only predictions over 10–20. This is a limit of
the timestamp-fitted baseline as specified; a stationary Gaussian baseline
could be extended under an additional stationarity assumption.

The raw diagnostic disables a matching step in the original evaluation and
must not be described as a reproduction of the full original plotting
pipeline. Saved normalization, denormalization, and diff_scale are applied
in both modes.

Method naming correction (2026-12-02): TFDM uses `Neural_Network.pth` with
`data_inference.pt` (ODE targets); SRAN uses `Residual_Network.pth` with
`data_inference_residual.pt` (direct residual fitting). Earlier feedback outputs
and figures reversed these names. Use the corrected outputs and migration record;
legacy figures must not be interpreted with their old method labels.

For CPU feedback cases, TFDM now saves `ODE_partial.npy`, `ode_progress.pt`,
and a readable `ode_progress.txt` after each ODE batch. An interrupted run
rebuilds neighbor inputs, checks the seed/data/expression/solver signature,
and resumes only unfinished ODE batches; training settings are unchanged.


### Corrected raw feedback training (2026-12-02)

Fresh training fixes component/time flattening for TFDM and VAE, computes all
100,000 TFDM ODE targets, and keeps the last partial working batch. SRAN pairs
Gaussian inputs with residual vectors using recursive coordinate ranks instead
of independent norm sorting. It preserves every empirical residual vector.
SRAN regularization matches the observed residual second moment. VAE moment
regularization now uses prior-generated samples in physical increment units,
matching empirical residual means and second moments. These are training-method
corrections, not just a plotting change; old checkpoints remain archived.
No ground-truth noise statistics enter these training corrections.

Architectures, 100,000 selected samples, 2,000 training epochs, Adam learning
rate 0.01 and weight decay 1e-6 remain unchanged. TFDM also retains 2,048
neighbors and 2,000 ODE solver steps. CPU ODE batches checkpoint progress.

Run from the repository root. Outputs go into each case's `noise_1.0` folder:

```bash
python -u src/discussion_test.py --DEVICE cpu --params_name equipart \
  --NOISE_LEVEL 1.0 --RESIDUAL_SAMPLES 10000 --DISCUSSION_CHOICE 3 \
  --DISCUSSION_REGIMES equipart --DISCUSSION_FEEDBACK train \
  --DISCUSSION_FEEDBACK_METHODS TFDM SRAN VAE
python -u src/discussion_test.py --DEVICE cpu --params_name equipart \
  --NOISE_LEVEL 1.0 --RESIDUAL_SAMPLES 10000 --DISCUSSION_CHOICE 3 \
  --DISCUSSION_REGIMES equipart --DISCUSSION_FEEDBACK plot \
  --DISCUSSION_FEEDBACK_METHODS TFDM SRAN VAE \
  --DISCUSSION_TRAJECTORIES 50000 --DISCUSSION_END_TIME 20 \
  --DISCUSSION_NOISE_MODE calibrated
```

`one_row_feed_step_comparison.pdf` is the 1×8 feedback-step figure:
feedback-FEX-TFDM, feedback-FEX-SRAN, feedback-FEX-VAE, and OLS + Gaussian.
`origin_feedback_comparison.pdf` adds the previous Stage-II FEX original and
FEX feedback curves, with both Gaussian controls. Neural predictions extend to
t=20; timestamp Gaussian predictions stop at t=10. The default figure matches
increments to the truth mean and standard deviation. A version/source guard
rejects stale training caches in the selected case folder.
