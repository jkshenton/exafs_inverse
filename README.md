# exafs_inverse

A differentiable EXAFS forward surrogate and inverse-design library, written in pure JAX
(Equinox + Optax; ASE for structure I/O only).

> [!WARNING]
> **This is a quick prototype, not ready for real use.**
>
> - It is early-alpha research code, written fast, mostly vibe-coded, to explore an idea. APIs, CLI flags, file
>   formats and checkpoint layouts will change without notice.
> - The test suite is incomplete. Several tests need private MD/FEFF data that is **not
>   included** and are skipped without it.
> - It has only been tried on one material (bulk Cu) with a small model and a small dataset.
>   Nothing here is a validated benchmark. Do not cite it or base scientific conclusions on it.
> - Fitted parameters (force constants, σ², ΔE₀, S₀²) depend on the surrogate's accuracy and
>   on modelling choices that have not been checked outside the Cu test cases.
> - It comes with no support and no guarantee of correctness. See the [LICENSE](LICENSE).

## What it does

1. **Forward model.** A smooth, E(3)-invariant graph neural network maps an
   absorber-centred atomic cluster to k²χ(k). It is trained on FEFF spectra of MD snapshots.
2. **Differentiable FFT.** A Larch-compatible `xftf` (k → R) and R-space/k-space losses.
3. **Thermal ensembles.** Differentiable samplers for the thermal distribution of clusters
   (Einstein, FCC harmonic, general crystal, quantum covariance).
4. **Inverse design.** Gradient-based recovery of structural and thermal parameters from an
   EXAFS spectrum (L-BFGS / Adam), with uncertainty estimates.

## Install and test

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

Run JAX on CPU. Do not install `jax-metal`, which lacks `eigh`, complex `rfft` and `float64`.
Use `--x64` (or `jax.enable_x64(True)`) for inverse optimization.

```bash
uv run python -m exafs_inverse.train --help
uv run python -m exafs_inverse.inverse --help
```

## Data

The training data is not included. Training expects FEFF results in HDF5 plus the matching
MD trajectory in extxyz, with an explicit frame/site mapping given in a dataset YAML (see
`skills/exafs-inverse/assets/datasets_template.yaml`).

There are no default data paths. Every data location is an explicit input:

- `exafs_inverse.train` requires `--config <datasets.yaml>`.
- `exafs_inverse.inverse` requires `--sources-yaml` for `--case a` / `all` and `--exp-path`
  for `--case b` / `all`. `--reference-json` is optional (built-in reference fits are used
  otherwise).
- Tests that need external MD/FEFF data read the directory from the `EXAFS_TEST_DATA_DIR`
  environment variable and are skipped when it is unset.

Trained checkpoints are not included either. Tests that need them are skipped.

## Layout

| Path | Purpose |
| --- | --- |
| `exafs_inverse/data.py` | HDF5 and extxyz loading, PBC cluster extraction |
| `exafs_inverse/model.py` | `EXAFSGNN` and checkpoint I/O |
| `exafs_inverse/fft.py` | Differentiable `xftf` and losses |
| `exafs_inverse/ensemble.py` | Thermal cluster samplers |
| `exafs_inverse/train.py` | Training loop and CLI |
| `exafs_inverse/inverse.py` | Inverse optimization, UQ and CLI |
| `tests/` | Test suite |
| `AGENTS.md` | Notes for coding agents, including units and conventions that fail silently |

Read `AGENTS.md` before modifying anything. It lists conventions that fail silently, such as
k²χ vs χ and the units.

## License

BSD 3-Clause. See [LICENSE](LICENSE).
