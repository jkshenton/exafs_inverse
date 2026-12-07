# Data and physics gotchas

Read this when inputs look unexpected, when an inverse fit looks wrong, or when adapting the pipeline to a new element or dataset.

## `results.h5` schema

`site_results/` (N rows = frames × sites; the reference dataset has N = 1000):

| Dataset | Shape / dtype | Note |
|---|---|---|
| `chi` | `(N, 400)` float32 | Unweighted χ(k). Multiply by k² for k²χ. |
| `k_grid` | `(400,)` float64 | 0.05, 0.10, …, 20.00 Å⁻¹. The loader asserts this shape. |
| `frame_index` | `(N,)` int | Index into the sliced trajectory, not into the raw file. |
| `site_index` | `(N,)` int | Index into `site_to_atom`. |
| `success` | `(N,)` bool | The loader keeps only `True` rows. Report how many were dropped. |
| `absorber_element` | `(N,)` bytes | For example `b'Cu'`. Use it to confirm the element. |

- The reference dataset's row order is `frame_index = i // 10`, `site_index = i % 10`. Another dataset may differ, so rely on the index arrays.
- `aggregates/overall_average` holds `k`, `chi`, `r` (326 points), `chir_re`, `chir_im` and `chir_mag`. It is an exact check for `exafs_inverse/fft.py` against Larch.
- **`aggregates/site_averages/site_0009` has 401 points** (k = 0.00–20.00), while everything else has 400. Train only from `site_results/chi`, and never mix in aggregate arrays without checking their length.
- **`path_results/angle` is NaN** for 2-leg and 4-leg paths and defined only for 3-leg paths. Mask NaNs if you analyse path data.
- **The `frames` group is empty.** The HDF5 file records neither the trajectory slice nor the absorber atoms, so supply `frame_slice` and `site_to_atom` in the dataset YAML. The mapping is `frame_index f → extxyz[frame_slice][f]` and `site_index s → atom site_to_atom[s]`. Example: `frame_slice: "0:200:2"` means f maps to extxyz frame 2f. A wrong mapping does not raise an error. It trains on mismatched geometry and spectra and gives a poor test R-factor. If the test R-factor is unexpectedly bad, verify the mapping before changing the model.
- `temperature_K` in a source entry is metadata only. The GNN does not take it as an input.
- **Format-4 401-point `k_grid`:** the spurious `k=0` NaN column is stripped automatically, with a `UserWarning` naming the file. Keep that warning in the logs. The result is still `(400,)`.
- **Global atom indices:** if `site_index` already stores global atom indices, set `site_to_atom: "identity"` (or `null`) in the YAML. No mapping is needed. The default mapping still applies otherwise.

## Experimental spectrum files

- Load `(k, chi)` files, such as `cuexp_k_chi.dat`. `cuexp.txt` has **swapped columns (chi, k)** and `load_experimental_spectrum` rejects it. Swap the columns into a new `(k, chi)` file instead of editing the loader.
- Inputs must be unweighted χ(k), as in `results.h5`. If a file holds k²χ, divide by k² first. A k²-weighted file has a flat or growing envelope at high k, while unweighted χ decays.
- Data outside the file's k-range is padded with zeros, so a spectrum ending at k = 14 Å⁻¹ gives a window [3, 18] that is partly empty. Pass narrower `kmax` to `FFTWindowConfig` or state the limit.

## FFT convention (`exafs_inverse/fft.py`)

The JAX transform reproduces Larch `xftf` as stored in `results.h5`. Keep these settings so R-factors stay comparable.
- Prepend a k = 0 point with χ(0) = 0, so Δk = 0.05 and the grid starts at 0.
- Weight by k^`kweight` (default 2) and a Larch Hanning window (`kmin 3`, `kmax 18`, `dk 4`, sin²/cos² ramps of width `dk`; `dk ≤ 0` gives a boxcar).
- Zero-pad to `nfft = 2048` and take `rfft`, scaled by `kstep / sqrt(pi)`. The transform uses the e^(−ikr) sign convention.
- The R-grid is `r_m = m·π/(kstep·nfft)` ≈ 0.0307 Å steps, with the first `n_r = 326` points (0–9.97 Å).
- ΔE0 maps k' = sqrt(k² − 0.262468·ΔE0), and χ is then re-interpolated and scaled by S0². The shift is safe under autodiff. A ΔE0 pushing k² below zero zeroes those points.
- The R-factor is complex (Re and Im), so phase information constrains `a` and ΔE0.

## Hardware and precision

- Use CPU JAX. On Apple Silicon do not install `jax-metal`: it lacks `eigh`, complex `rfft` and float64, all of which this package needs.
- Default float32 is enough for training and for Adam inverse runs. Use `--x64` on `exafs_inverse.inverse` for L-BFGS line-search accuracy, for example when the loss plateaus early or you compare tiny R-factor differences. float64 is slower on CPU.
- `--x64` now loads float32 checkpoints directly. `load_model` deserialises them and upcasts to float64, so no retraining or conversion is needed.
- `jax.config.update("jax_enable_x64", True)` must run before any array is created when you call the Python API directly.

## Interpreting inverse fits

- **Quote `rfactor_eval`.** `rfactor_opt` is computed on the 256 draws (CRN, common random numbers) that the optimiser sees, so it is optimistic; it excludes stability and prior penalties (`objective_opt` includes them). `rfactor_eval` uses fresh draws (S ≥ 1024, `eval_seed`). With `n_samples = 256` the whitened bank has 128 independent antithetic draws in 3 N dimensions, so it still over-fits on a first-shell window; `n_samples = 512` removed the gap in tests. A growing gap means overfitting to the draws: raise `--n-samples`, or use `--resample-each-step` with Adam.
- **Bias in `a`.** The 3D Cartesian harmonic spring model already captures perpendicular thermal bond lengthening: ⟨r₁⟩ − a/√2 ≈ +0.0039 Å in the model, against +0.0038 Å in 300 K Cu MD. The systematic −0.4% to −0.7% contraction in `a` at ≥ 300 K is mainly unmodelled pair anharmonicity, a positive third cumulant (C₃ > 0). Example: C₃,₁ = +1.37×10⁻⁴ Å³ in 300 K EMT Cu, against ≈ 0 in a symmetric harmonic model. The phase error −(4/3)C₃k³ is absorbed into the fit as Δa ≈ −(2√2/3)C₃k_eff². At 100 K, which is nearly harmonic, the bias drops to −0.002 Å. Address it with `--fit-anharmonic` or potential reweighting (`reweighted_ensemble_k2chi`), together with multi-volume strained training data (`generate_strained_rattled_structures`). Do not claim 0.001 Å accuracy on the strength of the Einstein smoke test.
- **Soft `k2` and the 1.37× central-spring ceiling.** In periodic FCC, first-neighbour springs already couple second-neighbour atoms, so `k2` alone is weakly determined—especially on the [1, 3] Å window, which does not see the 2nd shell (`R ≈ 3.3 Å`). For positive central springs (`k1 > 0, k2 > 0, k1_perp = 0`), the correlated FCC model has a hard mathematical upper bound $\sigma^2_2 / \sigma^2_1 \le 1.37$ (`n_cells=3`; $1.385$ in the thermodynamic limit), whereas real and EMT Cu reach $1.43\text{–}1.55$ due to Cauchy-violating non-central/many-body interactions. Enable `--fit-transverse` (which allows dynamically stable signed `k1_perp / k1 ∈ [-0.14, 1.0]`) or `--allow-negative-k2` when fitting multi-shell spectra with $\sigma^2_2 / \sigma^2_1 > 1.37$.
- **MSRD ordering ($\sigma^2_1 < \sigma^2_2$).** In `HarmonicFCCTopology(n_cells=3)`, $\sigma^2_1 \ge \sigma^2_2$ occurs whenever $k_2 / k_1 \ge 0.68$ (even when $k_2 \le k_1$). `--enforce-k2-le-k1` caps $k_2 / k_1 \le 0.60$ to keep $\sigma^2_1 < \sigma^2_2$, `--two-stage` freezes outer-shell springs during 1st-shell Stage 1, and `run_test_case_b` fixes $k_2 / k_1$ on the 1st-shell-only `[1, 3] Å` window from the extended `[1, 4.8] Å` fit.
- **Cutoff boundary smoothness.** Always maintain `0 < r_on_abs < r_cut_abs <= r_cluster`. Setting `r_cut_abs > r_cluster` leaves non-zero cutoff weight at the cluster boundary and breaks smoothness; `train_model` raises `ValueError` if violated.
- **Multi-k-weight R-factors vs `kweight=2` benchmarks.** Under `--multi-kweight`, `rfactor_eval` is the mean over `kweights=(1, 2, 3)` (which amplifies high-$k$ noise and $C_3 k^3$ anharmonicity via $k^3$). Always compare `rfactor_eval_kw2` against `kweight=2` references (`fit_a`, `fit_b`, and the 0.02 gate). Note that baseline R-factors are much larger on `[1, 4.8] Å` (~0.04–0.07 even for exact FEFF8) than on `[1, 3] Å` (~0.005–0.01); judge cross-window stability by the agreement of identifiable parameters (`a`, `S0²`, `ΔE0`, `σ²₁`), not by expecting equal R-factors on different windows.
- **Unknown experimental temperature.** In the classical harmonic ensemble, fitted `a` and `σ²` are invariant to assumed $T$, whereas `k1, k2` scale linearly with `temperature_K_assumed` (default 300 K). Do not quote classical `k1, k2` as physical force constants when the experimental temperature is unknown.

## Loss, sampling and degeneracies

- **CRN variance reduction:** use `--whitened-crn` (`make_whitened_eps_bank`). It gives antithetic pairs with exactly zero mean and unit variance per coordinate. Without it (`--no-whitened-crn`), `--x64` L-BFGS overfits the raw draws, and at 500 K the fit can diverge. Pair it with `--enforce-k2-le-k1` and `--two-stage` (and `--multi-kweight` / `--compute-uq`). Judge the result by `rfactor_eval`, not `rfactor_opt`.
- **High-T MSE starvation:** unweighted multi-T MSE weights 100 K about 16× more heavily than 500 K, so the high-T spectra, which have the weakest amplitude, are drowned out. Train with `--normalize-loss`. Check `metadata.test_metrics_by_source` in the training JSON for each temperature, not just the pooled metric.
- **Low-k smoothness:** `--kmin-mse 1.0` (instead of the default 3.0) keeps the k-space loss stable under ΔE0 shifts at low k.
- **Quantum zero-point motion:** the classical covariance omits zero-point motion, so it underestimates σ² by a factor of y·coth(y) ≥ 1 (y = ħω/2kT). The error matters at T ≲ Θ_D. Use `--quantum` in the inverse fit (`quantum=True` in `ensemble.py` / `inverse.py`).
- **(k, T) and (S0², σ²) degeneracy:** a single temperature cannot separate the k/T and S0²/σ² pairs. Use `optimize_temperature_series` on multi-T experimental spectra, which fits the temperatures jointly.

## Adapting to other metals, temperatures or datasets

- **Dataset knobs:** in the YAML give `site_to_atom` for the new absorbers and `temperature_K` per source. In `TrainConfig`/CLI set `--r-cluster` and `--max-nodes` large enough for the cluster. The cluster atom count depends on the density, so check the overflow error.
- **Element:** `GNNConfig.num_elements = 100` and the model embeds atomic numbers with `eqx.nn.Embedding`, so other elements need no architecture change. Multi-element data is fine, since each cluster carries its own atomic numbers.
- **Inverse model:** the CLI builds the Cu FCC topology. For another FCC metal call `build_fcc_harmonic_topology(n_cells=3, r_cluster_ref=…, a_ref=<its lattice parameter>, max_nodes=…, atomic_number=<Z>)` and pass it to `optimize_harmonic` with that element's checkpoint. Use the same `max_nodes` as in training. Use `n_cells ≥ 3` so shells 1–4 use exact minimum-image distances.
- **Non-FCC crystals:** `build_fcc_harmonic_topology` covers FCC only. For any ASE crystal, multi-element compound or finite nanoparticle, use `build_crystal_topology(atoms, n_cells, absorber_index, ...)` in `ensemble.py`. It builds the spring graph and MSRD shells from the atoms. Then:
  - `compute_reciprocal_msrds_and_dos(atoms, k_par, q_mesh, ...)` gives thermodynamic-limit MSRDs and phonon DOS.
  - `optimize_crystal`, `screen_candidate_structures` (ranks candidates by BIC), and `optimize_cluster_rmc` (local refinement with an energy / MLIP prior) in `inverse.py` fit and select general structures directly.
- **Multi-temperature data:** use `--normalize-loss --kmin-mse 1.0 --split-mode block`, and `--split-mode loto --holdout-temperatures <T>` to hold out a whole temperature for the generalisation test. Multi-volume strained data (`generate_strained_rattled_structures`) is the main route to reducing the bias in `a`. Set `InverseConfig.temperature_K` to match the fitted spectrum.
