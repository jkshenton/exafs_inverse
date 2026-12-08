---
name: exafs-inverse
description: Use the `exafs_inverse` JAX package for three branches. (A) Train a differentiable EXAFS GNN from an MD trajectory (.extxyz) plus FEFF8 results.h5. (B) Invert an experimental or held-out EXAFS spectrum into lattice parameter, spring constants, correlated MSRDs (σ²₁–σ²₄), S0² and ΔE0. (C) Render a standalone Quarto HTML report with the report figures.
---

# exafs-inverse

Run all commands from the repo root with `uv run`. Pick one workflow, or chain A → B → C. Each step ends with a **Done when** check; do not move on until it holds.

Canonical commands are shown below. For every other override, read the live flag list with `uv run python -m exafs_inverse.train --help` or `uv run python -m exafs_inverse.inverse --help`.

Fixed conventions: `k_grid` is 400 points (0.05–20.00 Å⁻¹), `results.h5` stores unweighted χ(k), and the model predicts k²χ(k). The default R-factor is the complex R-space R-factor.

## Workflow A: Trajectory + FEFF8 `results.h5` → trained GNN (`.eqx`)

1. **Inspect inputs and write the dataset YAML.**
   - In `results.h5`, check `site_results/k_grid.shape == (400,)` and count `site_results/success`.
   - In the `.extxyz`, check the frame count, the cell, and that all frames share the same atom count.
   - Choose `frame_slice` and `site_to_atom` for each source. The HDF5 file does not record them, so take them from the pipeline log or the user. `frame_index f` maps to the f-th frame of `extxyz[frame_slice]`.
   - Copy `skills/exafs-inverse/assets/datasets_template.yaml` and edit it. Use one `datasets:` entry per trajectory or temperature.
   - Format-4 files have a 401-point `k_grid` with a spurious `k=0` NaN column. `data.py` strips it automatically and emits a `UserWarning`. Expect the warning, not an error.
    - If `site_index` already holds global atom indices, set `site_to_atom: "identity"` (or `null`) for that source.
    - Read `references/data-and-physics-gotchas.md` when the HDF5 layout, slicing, or index ranges look unexpected.
   - **Done when:** `load_dataset_records(load_sources_from_yaml(yaml))` and `build_cluster_dataset(records, r_cluster, max_nodes)` run without error. `pos` is `(M, max_nodes, 3)`, `chi_k` is `(M, 400)`, and M equals the successful (frame, site) count. `extract_pbc_cluster` raises when a cluster exceeds `max_nodes`, so no error means no overflow. On an error, raise `--max-nodes` or fix the mapping.

2. **Verify the environment and cost.**
   - Run `uv run pytest -v`.
   - On a new machine or a much larger dataset, run a 3-epoch probe: `uv run python -m exafs_inverse.train --config <datasets.yaml> --checkpoint /tmp/probe.eqx --epochs 3`. Take s/epoch from the later epochs, not the first (it includes JIT compilation).
   - **Done when:** all tests pass and the steady-state s/epoch is known, so you can set `--epochs`.

3. **Train.**
   ```bash
   uv run python -m exafs_inverse.train --config <datasets.yaml> --checkpoint checkpoints/<name>.eqx --epochs <N> \
     --split-mode block
   ```
   Train/val/test splitting is by frame, so every absorber of a frame lands in the same split. The loss is k-space MSE plus `lambda_r` × R-space MSE. The best-validation model is saved.
   - **Defaults:** `TrainConfig` now defaults to `--normalize-loss`, `--kmin-mse 1.0`, flat-top C² cutoffs (`--r-on-abs 5.2 --r-cut-abs 6.0 --r-on-ss 3.2 --r-cut-ss 4.0`), and `--use-angles` (3-body collinear focusing). `r_cut_abs <= r_cluster` and `0 <= r_on_abs < r_cut_abs` are enforced so atoms never cross the cluster boundary with non-zero weight; if you lower `--r-cluster` (e.g. to 5.5 Å), also set `--r-cut-abs` and `--r-on-abs` accordingly. Use `--eval-every <K>` to reduce validation overhead on slow CPU runs.
   - **Multi-temperature data:** without `--normalize-loss`, unweighted MSE weights 100 K about 16× more than 500 K, so weak high-T spectra are drowned out. For a generalisation test, hold out a whole temperature with `--split-mode loto --holdout-temperatures <T>`. Use `--resume-from checkpoints/<old>.eqx` to continue training an existing model.
   - **Strained and rattled training data:** `data.generate_strained_rattled_structures(base_atoms, strains, rattle_stds, n_per_combo, seed)` builds structures over a grid of lattice strains and rattle amplitudes. Strain and thermal disorder then vary independently, which helps the model learn the lattice-parameter dependence.
   - **Done when:** `<name>.eqx` and `<name>.json` exist. For single-source data, `metadata.test_metrics.ensemble_rfactor_1_6` is below 0.02; for multi-temperature data, **do not judge by the pooled `ensemble_rfactor_1_6`** (which averages across temperatures)—check `metadata.test_metrics_by_source` and `metadata.test_metrics_source_summary` (`max_ensemble_rfactor_1_6 < 0.02`). If a temperature plateaus above 0.02, state the plateau (`metadata.history`) and its likely cause in your report.
   - Report per-snapshot `snapshot_rfactor_1_6` per source as well. It is much larger than the ensemble value and is the honest single-site error.

## Workflow B: Experimental (or held-out) spectrum → structure and disorder parameters

1. **Validate the spectrum.**
   - Load it with `load_experimental_spectrum(path, k_grid)`. It requires two columns `(k, chi)` with strictly increasing, non-negative k, and raises on swapped columns.
   - Confirm the data covers the fit window `[kmin, kmax] = [3, 18]` Å⁻¹. Outside the data the loader pads with zeros, which silently weakens the fit.
   - **Done when:** the spectrum interpolates onto the 400-point `k_grid` and the overlap with `[3, 18]` is stated.

2. **Run the inverse optimisation.**
   ```bash
   uv run python -m exafs_inverse.inverse --checkpoint checkpoints/<name>.eqx --case b \
     --exp-path <spectrum.dat> --n-cells 3 --optimizer lbfgs \
     --n-samples 256 --n-eval-samples 1024 --x64 --whitened-crn --multi-kweight \
     --two-stage --enforce-k2-le-k1 --compute-uq --output-json <results.json>
   ```
   - **Gate before inverting an experiment:** run Case A validation (`--case a --sources-yaml <datasets.yaml>`) on held-out MD and, for multi-temperature training, leave-one-temperature-out (`--split-mode loto`). `a` and the shell `msrds` (`sigma2_1`, `sigma2_2`) must recover the MD ground truth at the held-out temperature. Do not require individual `k1` / `k2` to match: they are not separately identifiable (`k1`, `k2`, `k1_perp` are strongly correlated and can differ by a factor of 1.5 at equal R-factor), so judge them through `msrds`. Add `--case-a-fit-nuisance` to also fit `S0^2` / `dE0` (truth: 1 / 0) and see whether they drift on noise-free data. If the recovery fails, do not invert the experiment.
   - **Recommended settings:** `--x64 --whitened-crn --multi-kweight --two-stage --enforce-k2-le-k1 --compute-uq`, plus `--quantum` for $T \lesssim \Theta_D$, `--n-samples 512` if `rfactor_eval` is well above `rfactor_opt` (do not use `--qmc` with fewer than 256 samples: it fits worse than pseudo-random banks), `--n-starts 3` for far initial guesses, and `--fit-anharmonic` / `--fit-transverse` **or** `--allow-negative-k2` (not both: together `(k1, k2, k1_perp)` form a ridge) when the physics calls for them (e.g. $T \ge 300$ K anharmonicity or Cauchy-violating metals with $\sigma^2_2 / \sigma^2_1 > 1.37$). `--x64` loads float32 checkpoints directly and upcasts them to float64.
   - **Priors:** on short windows `S0^2`, `dE0`, `a` and the disorder drift together (`S0^2` rising above 1 for negligible R-factor gain). Add Gaussian priors with `--s02-prior MEAN SIGMA` (e.g. `0.85 0.1`) and `--g3-prior MEAN SIGMA` (e.g. `0 0.3`, with `--fit-anharmonic`). One sigma costs `--prior-scale` (default 0.005) in the R-factor; `rfactor_opt` / `rfactor_eval` stay plain R-factors and `objective_opt` includes the penalty. The Gauss-Newton uncertainties then include the prior. Priors are only applied when the parameter is fitted. `--k1-prior MEAN SIGMA` / `--k2-prior MEAN SIGMA` (eV/A^2; `k2` only when free) take MLIP phonon force constants: `scripts/phonon_prior.py` runs a janus-core 3x3x3 phonon calc on conventional fcc Cu (needs `janus-core` + an MLIP in a separate venv, no JAX), projects the force constants onto the spring model and writes `k1`, `k2`, `k1_perp`, `k2_perp` JSON plus an MSRD cross-check. The Gauss-Newton errors weight the prior like the optimiser does (`prior_scale` in R-factor units), and `uq["priors"]` reports each prior's z-score and `shrinkage` (posterior over prior variance); a `... is prior-dominated` diagnostic means the fitted value is the prior, not a measurement (`prior_scale` 0.005 exceeds a good first-shell R-factor, so a `k1` / `k2` prior of that strength mostly pins them). To keep the phonon information without pinning the stiffness, fix the dimensionless ratios instead: `--fix-k2-ratio` (`k2/k1`) and `--fix-k1-perp-ratio` (`k1_perp/k1`) from `phonon_prior.json`, leaving `k1` free. `--k2-prior` is ignored where `k2` is tied to `k1` (the default window unless `--free-k2-on-default`). `--kmin` / `--kmax` / `--dk` set the FFT window; keep `kmax + dk/2` below the last measured `k` to avoid a zero-padded tail. Use a wide sigma (about 20 % of the mean): the 0 K harmonic value ignores thermal softening, and `k1` scales steeply with the lattice parameter (run it with `--a` at the experimental `a`).
   - **Python APIs for general materials & dynamics:**
     - `optimize_temperature_series(...)` (`inverse.py`): jointly fits multi-T spectra to break the $k/T$ and $S_0^2/\sigma^2$ degeneracies.
     - `build_crystal_topology(atoms, ...)` (`ensemble.py`) + `optimize_crystal(...)` + `screen_candidate_structures(...)` (`inverse.py`): fits any ASE crystal, multi-element compound, or finite nanoparticle and ranks candidates by BIC.
     - `compute_reciprocal_msrds_and_dos(atoms, k_par, q_mesh, ...)` (`ensemble.py`): thermodynamic-limit MSRDs and phonon DOS.
     - `reweighted_ensemble_k2chi(...)` (`ensemble.py`): differentiable Boltzmann potential reweighting.
     - `optimize_cluster_rmc(...)` (`inverse.py`): differentiable local-structure refinement with an energy / MLIP prior.
   - `--case b` fits the `extended` [1, 4.8] Å window first, then fixes `k2 / k1` on the 1st-shell-only `default` [1, 3] Å window (pass `--free-k2-on-default` to override) so the unidentifiable `(k1, k2)` ridge does not distort the 1st-shell fit. With `--fit-transverse`, `k1_perp / k1` is carried over from the extended fit as well, and a negative `k2 / k1` is kept under `--allow-negative-k2`. A warning is issued when the k-window taper (`kmax + dk/2`) extends beyond the measured data. Always compare `rfactor_eval_kw2` against `kweight=2` reference fits (`fit_a`, `fit_b`).
   - `--case a` recovers (a, k1, k2) from the held-out MD ensemble spectrum for validation, and also reports `gnn_direct_rfactor` / `gnn_direct_rfactor_kw2` (the GNN's direct ensemble error on those same test snapshots) to separate GNN error from harmonic-ensemble/anharmonicity error. `--case all` also runs the Einstein smoke test.
   - For a custom initial guess, R window, temperature, or element, call `optimize_harmonic(...)` and `build_fcc_harmonic_topology(...)` from Python. Their signatures are in `exafs_inverse/inverse.py` and `exafs_inverse/ensemble.py`.
   - **Done when:** the JSON holds finite `rfactor_opt` (CRN, S = 256) and an independent `rfactor_eval` (S ≥ 1024) for each fit. Each fit also has `diagnostics` (warnings), and with `--compute-uq` the `uq` block has `msrd_stderr` for `sigma2_1`, `sigma2_2`, which stay tight when individual spring constants are unidentifiable, and an information-matrix `cond_number`. Each fit also has `a`, `k1`, `k2`, `s02`, `de0` and `msrds` (keys 1–4).

3. **Sanity-check the physics.**
   - Check that `a` is near the expected lattice parameter, that `msrds[1] < msrds[2]` (σ²₁ < σ²₂, from correlated motion), that S0² ∈ [0.6, 1.1], and that |ΔE0| < 10 eV.
   - Compare `rfactor_eval` with `rfactor_opt`. A large gap means the fit overfits its 64 noise draws.
   - Compare the `default` and `extended` windows, and compare Case A fits with the MD ground truth in the JSON.
   - Read `references/data-and-physics-gotchas.md` when `rfactor_eval` is far above `rfactor_opt`, when `k2` collapses toward zero, when `a` sits systematically off, or when moving to another element or temperature.
   - **Done when:** every fitted parameter and every large discrepancy is explained or flagged as a known limitation, and results are quoted with `rfactor_eval`.

4. **Close the loop with FEFF verification.**
   - Draw 20–50 snapshots from the inferred ensemble. Run FEFF on each and compare the FEFF χ(k) with the GNN prediction on the same geometries.
   - If the residuals are not zero-mean within noise, the GNN is biased out of distribution. Fine-tune the checkpoint on these snapshots, refit, and check again.
   - **Done when:** the FEFF-vs-GNN residual has no systematic trend across the snapshots, and the refit a, k1, k2, msrds and S0² are stated with that check.

## Workflow C: Standalone Quarto HTML report

1. **Set up the report directory.**
   - Pick `reports/<run_name>/`.
   - Copy `skills/exafs-inverse/assets/report_template.md` there, renaming it `<run_name>.md`, and copy `skills/exafs-inverse/assets/custom.css` unchanged.
   - **Done when:** both files sit side by side in the directory.

2. **Generate the figures.**
   ```bash
   uv run python skills/exafs-inverse/scripts/render_report_plots.py \
     --checkpoint checkpoints/<name>.eqx --inverse-json <results.json> --out-dir <report_dir>/figures
   ```
   Run `--help` for the flags that switch between inference-only and full train + eval + inverse figures. Read `references/report-guide.md` for the figure inventory, the flags each figure needs, and the visual checks.
   - **Done when:** every figure that applies to the run exists as a PNG, and you have opened each one and seen no overlapping text and no clipped axes.

3. **Fill the template.**
   - Replace every `{{PLACEHOLDER}}` with exact values from `<name>.json` and `<results>.json`.
   - Delete sections that do not apply, for example the training sections in an inference-only report.
   - Keep the physical caveats from Workflow B step 3 in the discussion.
   - **Done when:** `grep -c '{{' <report>.md` prints 0, and every number in tables and prose matches the JSON.

4. **Render and verify.**
   ```bash
   quarto render <report_dir>/<run_name>.md
   ```
   - **Done when:** the exit code is 0 with no Quarto warnings, `<run_name>.html` is a single standalone file with all figures embedded, and the checklist in `references/report-guide.md` passes.

## Reference map

- `references/data-and-physics-gotchas.md`: read for the `results.h5` schema and anomalies, spectrum file pitfalls, FFT conventions, hardware and precision choices, inverse-fit interpretation (including bias in `a`), multi-temperature loss weighting, CRN variance reduction, quantum and (k, T) degeneracy, and adapting to other elements or crystals.
- `references/report-guide.md`: read for Quarto YAML, the figure inventory and plotting flags, palette constants, and the render checklist.
