# AGENTS.md

`exafs_inverse` is a **pure-JAX** (Equinox + Optax; ASE for structure I/O only) differentiable EXAFS forward surrogate and inverse-design library in active early alpha.

## Run & Environment

- **Runner**: Use `uv run` for all commands (`uv run pytest`, `uv run python -m exafs_inverse.train --help`, `uv run python -m exafs_inverse.inverse --help`). Consult `--help` and `pyproject.toml` for current flags and dependencies.
- **Hardware**: JAX auto-selects its backend; the library never hard-codes a device. On Apple Silicon run on **CPU** and keep `jax-metal` uninstalled—it lacks `eigh`, complex `rfft`, and `float64`. On NVIDIA machines install the CUDA extra (`uv sync --extra cuda12`, or `cuda13` to match the driver; the two conflict) and run with `uv run --extra cuda12 ...`. The extra keeps `jax` and `jax-cuda*-plugin` at the same version; a mismatch fails with `Unexpected option name passed to PJRT_Client_Create`. Set `JAX_PLATFORMS=cuda` to fail loudly instead of silently falling back to CPU, and `JAX_PLATFORMS=cpu` to force CPU. `float64` (`--x64`) is slow on consumer GPUs.
- **Precision (`x64`)**: Enable `jax.enable_x64(True)` (or CLI `--x64`) for inverse optimization, FFT comparisons, and finite-difference gradient checks. Float32 checkpoints load directly under `x64`.
- **Tests**: Tests that need external MD/FEFF data read it from the `EXAFS_TEST_DATA_DIR` environment variable and silently skip when it is unset or missing; synthetic tests always run.

## Architecture

End-to-end pipeline in `exafs_inverse/`:

- `data.py` — `results.h5` + `extxyz` loading, PBC absorber-centered cluster extraction, frame-level splitting, experimental spectrum loading.
- `model.py` — `EXAFSGNN` dense masked message-passing network `(pos, Z, mask) -> k²χ(k)` and checkpoint I/O.
- `fft.py` — differentiable Larch-compatible `xftf` (`k → R`), windowing, complex R-space and k-space losses, information criteria.
- `ensemble.py` — differentiable thermal cluster samplers (Einstein, FCC harmonic, general crystal, quantum covariance, reweighting) and `ensemble_predict_k2chi`.
- `train.py` — Optax AdamW training loop, evaluation metrics, CLI.
- `inverse.py` — autodiff parameter inversion (L-BFGS / Adam), UQ, diagnostics, CLI.
- `skills/exafs-inverse/scripts/phonon_prior.py` — standalone janus-core (MLIP) phonon calc projected onto the spring model (`k1`, `k2`, `k1_perp`, `k2_perp`); feeds `inverse --k1-prior/--k2-prior` or `--fix-k2-ratio/--fix-k1-perp-ratio`. Needs `janus-core`, not JAX, so run it from a separate venv.

**Lazy exports**: `exafs_inverse/__init__.py` loads `train` and `inverse` symbols lazily via `_LAZY_ATTRS`. Register new public exports from those modules in both `_LAZY_ATTRS` and `__all__`.

## Invariants & Silent Traps

- **`k²χ` vs unweighted `χ`**: `EXAFSGNN`, training targets, `k_space_mse`, and `combined_exafs_loss` take **`k²χ(k)`**. `exafs_fft`, `r_space_*`, `multi_kweight_rfactor`, inverse objectives, and `results.h5` (`site_results/chi`) use **unweighted `χ(k)`** (`exafs_fft` applies `k^kweight` internally). Mixing these fails silently.
- **Units & Larch FFT**: Positions in Å, `k` in Å⁻¹, ΔE₀ in eV (`k' = √(k² − 0.262468 ΔE₀)` via safe double-`where`), force constants in eV/Å², masses in amu, T in K. `make_k_grid()` contains positive `k` only (`kstep = k_grid[0]`); `exafs_fft` prepends `χ(0) = 0`, scales by `kstep/√π`, and evaluates complex (Re + Im) R-factors.
- **Clusters & PBC**: Apply PBC only in `data.extract_pbc_cluster`. `EXAFSGNN` assumes unwrapped, absorber-centered clusters with node `0` at the origin; padded nodes are masked to zero value and zero gradient, and clusters exceeding `max_nodes` raise `ValueError`.
- **HDF5 mapping & splits**: Supply `frame_slice` and `site_to_atom` via dataset YAML (`results.h5` leaves its `frames` group empty; a wrong mapping silently trains on mismatched pairs). Preserve exact source ordering when reproducing frame splits from checkpoint metadata.
- **Checkpoints**: `.eqx` stores parameter leaves only; the `.json` sidecar holds `GNNConfig` and metadata. Trust the sidecar `config` over current code defaults when inspecting or loading checkpoints.
- **Custom VJPs (`ensemble.py`)**: `symmetric_pinv_sqrt` and `symmetric_pinv_quantum_sqrt` use Daleckii–Krein custom VJPs for degenerate crystal eigenvalues. Pass `temperature_K` and `tol` as concrete Python floats (nondiff); `jax.jacfwd` cannot trace custom VJPs (UQ falls back to finite differences).
- **Priors**: `--s02/g3/k1/k2-prior MEAN SIGMA` add `prior_scale · z²` (R-factor units; default 5e-3, larger than a good first-shell R-factor) to the objective, and the UQ information matrix weights them the same way. Read `uq["priors"]` / the `prior-dominated` diagnostic before quoting a prior-constrained parameter; `k2_prior` is inactive where `k2/k1` is fixed.
- **Inverse CRN**: Optimize against a fixed noise bank (CRN) and report out-of-sample `rfactor_eval` from an independent draw bank (`rfactor_opt` is optimistically biased).

## Reference Pointers

Read on demand when working in the matching branch:

- **End-to-end training, inversion, or report runs** (or editing the bundled skill) → `skills/exafs-inverse/SKILL.md`
- **Data/physics gotchas** (HDF5 anomalies, experimental-file pitfalls, FFT math, interpreting fit biases, multi-T weighting, adapting to new elements/crystals) → `skills/exafs-inverse/references/data-and-physics-gotchas.md`
- **Quarto reports & plotting conventions** → `skills/exafs-inverse/references/report-guide.md`
