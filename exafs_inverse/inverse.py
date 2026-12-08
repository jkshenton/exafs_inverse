"""Inverse design: recover (a, k1, k2[, S0^2, dE0]) from EXAFS spectra by autodiff through
a differentiable thermal ensemble -> GNN -> k->R FFT -> complex R-space R-factor.

The optimizers are decoupled from the forward model: ``forward_fn(pos_batch, atomic_numbers,
node_mask) -> k^2 chi(k)`` (shape ``(len(k_grid),)``, already averaged over the ensemble) may be
any JAX-traceable callable (typically ``ensemble_predict_k2chi`` bound to a trained GNN).

Besides the bulk-FCC harmonic fit (``optimize_harmonic``) this module provides a joint
temperature-series fit, general ASE crystal / nanoparticle fits with BIC structure screening,
Gauss-Newton parameter uncertainties and a differentiable local-structure refinement (RMC).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.optimize import Bounds, minimize

from .data import (
    DatasetSourceConfig,
    build_cluster_dataset,
    compute_md_ground_truth,
    load_dataset_records,
    load_experimental_spectrum,
    load_sources_from_yaml,
    split_by_frame,
)
from .ensemble import (
    KB_EV_PER_K,
    CrystalSpringTopology,
    EinsteinTopology,
    HarmonicFCCTopology,
    build_einstein_topology,
    build_fcc_harmonic_topology,
    build_hessian,
    compute_analytical_msrds,
    compute_cluster_shell_cumulants,
    compute_crystal_msrds,
    ensemble_predict_k2chi,
    from_positive,
    hessian_stability_penalty,
    make_whitened_eps_bank,
    sample_crystal_clusters,
    sample_einstein_clusters,
    sample_harmonic_clusters,
    to_positive,
)
from .fft import (
    estimate_r_noise,
    exafs_fft,
    information_criteria,
    k2chi_to_chi,
    make_k_grid,
    multi_kweight_rfactor,
    nyquist_nidp,
    r_space_rfactor,
    shift_and_scale_chi,
)
from .model import load_model

ForwardFn = Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray]

# Parameter normalisation so that one learning rate moves all parameters at similar rates.
A_SCALE = 0.1  # Angstrom
DE0_SCALE = 2.0  # eV
ALPHA_T_SCALE = 1e-4  # 1/K
K_RATIO_SCALE = 0.2  # dimensionless spring ratio (k2/k1 or k1_perp/k1)
CRYSTAL_SCALE_STEP = 0.05
SIGMA_MIN = 1e-4

_A_BOUNDS = (3.2, 4.1)
_LOGK1_BOUNDS = (math.log(0.1), math.log(20.0))
_LOGK2_BOUNDS = (math.log(0.01), math.log(10.0))
# k2 / k1 <= 0.60 enforces both k2 <= k1 and physical MSRD ordering sigma2_1 < sigma2_2
# (in HarmonicFCCTopology(n_cells=3), sigma2_1 >= sigma2_2 occurs for k2 / k1 >= 0.68).
_LOGK2_RATIO_BOUNDS = (math.log(1e-3), math.log(0.60))
_K2_SIGNED_RATIO_BOUNDS = (-0.22, 0.60)
_LOGS02_BOUNDS = (math.log(0.3), math.log(1.5))
_DE0_BOUNDS = (-15.0, 15.0)
# Dimensionless k1_perp / k1 bounds: negative values (Cauchy violation in FCC metals) stay
# dynamically stable down to ~ -0.15 for n_cells <= 4 and unlock sigma2_2 / sigma2_1 > 1.37.
_K1PERP_RATIO_BOUNDS = (-0.14, 1.0)
_G3_BOUNDS = (-2.0, 3.0)  # 1/Angstrom
_ALPHA_BOUNDS = (-5e-4, 5e-4)  # 1/K
_CRYSTAL_SCALE_BOUNDS = (0.85, 1.15)
_CRYSTAL_LOGK_BOUNDS = (math.log(0.01), math.log(25.0))

_EIN_LO = np.array([_A_BOUNDS[0] / A_SCALE, -np.inf])
_EIN_HI = np.array([_A_BOUNDS[1] / A_SCALE, np.inf])

REFERENCE_FITS_BUILTIN = {
    "fit_a": {
        "default": {"s02": 0.781, "de0": 2.236, "rfactor": 0.0083},
        "extended": {"s02": 0.769, "de0": 0.907, "rfactor": 0.0455},
    },
    "fit_b": {
        "default": {"s02": 0.806, "de0": 0.061, "alpha": -0.006, "rfactor": 0.0056},
        "extended": {"s02": 0.794, "de0": 0.852, "alpha": -0.003, "rfactor": 0.0693},
    },
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class FFTWindowConfig:
    kmin: float = 3.0
    kmax: float = 18.0
    dk: float = 4.0
    kweight: float = 2.0
    rmin: float = 1.0
    rmax: float = 3.0


@dataclass
class InverseConfig:
    """Settings shared by all inverse fits.

    ``s02_prior`` / ``g3_prior`` / ``k1_prior`` / ``k2_prior`` are optional Gaussian priors
    ``(mean, sigma)`` on ``S0^2`` (only when it is fitted), the anharmonic ``g3`` (only under
    ``fit_anharmonic``) and the force constants ``k1`` and ``k2`` in eV/A^2 (``k2`` only when it is
    free, i.e. without ``fix_k2_ratio``; e.g. from ``scripts/phonon_prior.py``). A deviation of
    one sigma adds ``prior_scale`` to the R-factor objective. The statistical noise model is far
    smaller than the systematic misfit, so ``prior_scale`` is expressed in R-factor units
    (default 5e-3, about the typical model-vs-experiment floor) instead of chi^2 units.
    ``fix_k1_perp_ratio`` holds ``k1_perp / k1`` fixed (like ``fix_k2_ratio`` does for ``k2 / k1``).
    """

    n_samples: int = 256
    n_eval_samples: int = 1024
    resample_each_step: bool = False
    optimizer: str = "lbfgs"
    num_steps: int = 150
    lr: float = 2e-2
    temperature_K: float = 300.0
    seed: int = 0
    eval_seed: int = 9999
    window: FFTWindowConfig = field(default_factory=FFTWindowConfig)
    whitened_crn: bool = True
    qmc: bool = False
    kweights: tuple[float, ...] | None = None
    compute_uq: bool = False
    two_stage: bool = False
    n_starts: int = 1
    enforce_k2_le_k1: bool = False
    allow_negative_k2: bool = False
    fix_k2_ratio: float | None = None
    fix_k1_perp_ratio: float | None = None
    quantum: bool = False
    mass_amu: float = 63.546
    fit_anharmonic: bool = False
    fit_transverse: bool = False
    stability_weight: float = 100.0
    grad_chunk_size: int = 64
    s02_prior: tuple[float, float] | None = None
    g3_prior: tuple[float, float] | None = None
    k1_prior: tuple[float, float] | None = None
    k2_prior: tuple[float, float] | None = None
    prior_scale: float = 5e-3

    def __post_init__(self):
        for name in ("s02_prior", "g3_prior", "k1_prior", "k2_prior"):
            prior = getattr(self, name)
            if prior is not None:
                prior = (float(prior[0]), float(prior[1]))
                if not prior[1] > 0:
                    raise ValueError(f"{name} sigma must be positive, got {prior[1]}")
                setattr(self, name, prior)
        if self.allow_negative_k2 and self.enforce_k2_le_k1:
            warnings.warn(
                "enforce_k2_le_k1 has no effect together with allow_negative_k2: the signed "
                f"k2/k1 ratio is already bounded to {_K2_SIGNED_RATIO_BOUNDS}",
                UserWarning,
                stacklevel=3,
            )
        if self.allow_negative_k2 and self.fit_transverse:
            warnings.warn(
                "allow_negative_k2 and fit_transverse both lift the central-spring MSRD ceiling; "
                "together (k1, k2, k1_perp) are strongly degenerate. Prefer one of them.",
                UserWarning,
                stacklevel=3,
            )
        if self.qmc and self.n_samples < 256:
            warnings.warn(
                f"qmc with n_samples={self.n_samples} (< 256) is not effective in 3*n_atoms "
                "dimensions and gave worse fits than pseudo-random banks; use n_samples >= 256.",
                UserWarning,
                stacklevel=3,
            )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dtype():
    return jnp.result_type(float)


def _fft_kwargs(w: FFTWindowConfig) -> dict:
    return {"kmin": w.kmin, "kmax": w.kmax, "dk": w.dk, "kweight": w.kweight}


def make_eps_bank(
    topology: EinsteinTopology | HarmonicFCCTopology | CrystalSpringTopology,
    n_samples: int,
    seed: int,
    whitened: bool = False,
    qmc: bool = False,
) -> jnp.ndarray:
    """Standard-normal bank of shape ``(n_samples, n_atoms_or_nodes, 3)`` for a topology.

    ``whitened=True`` (or ``qmc=True``) returns the antithetic zero-mean, unit-variance bank of
    ``make_whitened_eps_bank`` (``n_samples`` must then be even).
    """
    if isinstance(topology, EinsteinTopology):
        n = topology.base_unit_coords.shape[0]
    else:
        n = topology.n_atoms
    if whitened or qmc:
        return make_whitened_eps_bank(n_samples, n, seed, dtype=_dtype(), qmc=qmc)
    return jax.random.normal(jax.random.PRNGKey(seed), (n_samples, n, 3), dtype=_dtype())


def _opt_bank(topology, cfg: InverseConfig) -> jnp.ndarray:
    return make_eps_bank(topology, cfg.n_samples, cfg.seed, cfg.whitened_crn, qmc=cfg.qmc)


def _eval_bank(topology, cfg: InverseConfig) -> jnp.ndarray:
    return make_eps_bank(topology, cfg.n_eval_samples, cfg.eval_seed, cfg.whitened_crn, qmc=cfg.qmc)


def _forward_chunked(
    forward_fn: ForwardFn,
    pos: jnp.ndarray,
    z: jnp.ndarray,
    mask: jnp.ndarray,
    chunk_size: int = 64,
) -> jnp.ndarray:
    """Differentiable ensemble-mean forward with bounded peak memory.

    Falls back to a single direct call when the batch is not larger than (or not a multiple of)
    ``chunk_size``; otherwise averages checkpointed chunk means inside ``jax.lax.scan``.
    """
    n = pos.shape[0]
    if chunk_size is None or chunk_size <= 0 or n <= chunk_size or n % chunk_size != 0:
        return forward_fn(pos, z, mask)
    n_chunks = n // chunk_size
    chunks = pos.reshape((n_chunks, chunk_size) + pos.shape[1:])
    fwd = jax.checkpoint(lambda p: forward_fn(p, z, mask))
    out = jax.eval_shape(fwd, chunks[0])

    def body(total, p):
        return total + fwd(p), None

    total, _ = jax.lax.scan(body, jnp.zeros(out.shape, out.dtype), chunks)
    return total / n_chunks


def _eval_ensemble_in_chunks(
    forward_fn: ForwardFn,
    pos_batch: jnp.ndarray,
    atomic_numbers: jnp.ndarray,
    node_mask: jnp.ndarray,
    chunk_size: int = 64,
) -> jnp.ndarray:
    """Ensemble-mean k^2 chi over ``pos_batch`` evaluated in chunks to bound peak memory."""
    n = pos_batch.shape[0]
    fwd = jax.jit(forward_fn)
    total = None
    for s in range(0, n, chunk_size):
        chunk = pos_batch[s : s + chunk_size]
        part = fwd(chunk, atomic_numbers, node_mask) * chunk.shape[0]
        total = part if total is None else total + part
    return total / n


class _Objective:
    """R-space R-factor of a predicted chi(k) against a fixed target.

    Uses the single window k-weight, or the mean over ``kweights`` (``multi_kweight_rfactor``).
    """

    def __init__(self, chi_target, k_grid, w: FFTWindowConfig, kweights=None):
        self.chi_target, self.k_grid, self.w = chi_target, k_grid, w
        self.kweights = tuple(float(x) for x in kweights) if kweights else None
        self.r_grid, self.chir_target = exafs_fft(chi_target, k_grid, **_fft_kwargs(w))

    def __call__(self, chi, s02=1.0, de0=0.0, rmin=None, rmax=None):
        w = self.w
        rmin = w.rmin if rmin is None else rmin
        rmax = w.rmax if rmax is None else rmax
        if self.kweights is None:
            _, chir = exafs_fft(chi, self.k_grid, s02=s02, de0=de0, **_fft_kwargs(w))
            return r_space_rfactor(chir, self.chir_target, self.r_grid, rmin=rmin, rmax=rmax)
        return multi_kweight_rfactor(
            chi, self.chi_target, self.k_grid, self.kweights,
            kmin=w.kmin, kmax=w.kmax, dk=w.dk, rmin=rmin, rmax=rmax, s02=s02, de0=de0,
        )

    def residual_fn(self):
        """``resid(chi, s02, de0)``: [Re, Im] of chir_pred - chir_target on the fit window.

        Under multi-k-weight objectives, each k-weight block is rescaled to the target signal norm
        of the primary ``w.kweight`` window so all k-weights contribute equally (matching
        ``multi_kweight_rfactor``) and residuals stay in primary ``chir`` units matching
        ``estimate_r_noise`` (no division by ``sqrt(len(kws))`` because ``scale = n_idp / n_pts``
        already accounts for the concatenated block length).
        """
        w = self.w
        kws = self.kweights or (w.kweight,)
        r = np.asarray(self.r_grid)
        idx = jnp.asarray(np.nonzero((r >= w.rmin) & (r <= w.rmax))[0])
        ref_t = self.chir_target[idx]
        ref_norm = jnp.sqrt(jnp.sum(ref_t.real**2 + ref_t.imag**2) + 1e-30)
        targets = []
        scales = []
        for kw in kws:
            ct = exafs_fft(
                self.chi_target, self.k_grid, kmin=w.kmin, kmax=w.kmax, dk=w.dk, kweight=kw
            )[1]
            targets.append(ct)
            if self.kweights is None:
                scales.append(1.0)
            else:
                ct_w = ct[idx]
                norm_w = jnp.sqrt(jnp.sum(ct_w.real**2 + ct_w.imag**2) + 1e-30)
                scales.append(ref_norm / norm_w)

        def resid(chi, s02, de0):
            parts = []
            for kw, ct, sc in zip(kws, targets, scales):
                _, chir = exafs_fft(
                    chi, self.k_grid, kmin=w.kmin, kmax=w.kmax, dk=w.dk, kweight=kw,
                    s02=s02, de0=de0,
                )
                d = (chir - ct)[idx] * sc
                parts += [d.real, d.imag]
            return jnp.concatenate(parts)

        return resid


def _minimize(
    value_and_grad: Callable,
    u0: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    cfg: InverseConfig,
    eps_bank: jnp.ndarray,
) -> dict:
    """Minimise ``value_and_grad(u, eps)`` over normalised variables ``u`` within ``[lo, hi]``.

    Returns ``{"u": best u (np.ndarray), "loss_history": [...], "optimizer": str}``.
    """
    optimizer = cfg.optimizer.lower()
    if optimizer not in ("adam", "lbfgs"):
        raise ValueError(f"unknown optimizer {cfg.optimizer!r}; expected 'adam' or 'lbfgs'")
    if cfg.resample_each_step and optimizer == "lbfgs":
        warnings.warn("resample_each_step=True is stochastic; using Adam instead of L-BFGS")
        optimizer = "adam"

    dtype = _dtype()
    u0 = np.clip(np.asarray(u0, dtype=np.float64), lo, hi)
    history: list[float] = []

    if optimizer == "lbfgs":
        cache: dict[bytes, float] = {}

        def fun(x):
            f, g = value_and_grad(jnp.asarray(x, dtype=dtype), eps_bank)
            f, g = float(f), np.asarray(g, dtype=np.float64)
            if not (np.isfinite(f) and np.all(np.isfinite(g))):
                f, g = 1e6, np.zeros_like(g)
            cache[x.tobytes()] = f
            if not history:
                history.append(f)
            return f, g

        def callback(xk, *_):
            history.append(cache.get(np.asarray(xk, dtype=np.float64).tobytes(), history[-1]))

        res = minimize(
            fun,
            u0,
            jac=True,
            method="L-BFGS-B",
            bounds=Bounds(lo, hi),
            callback=callback,
            options={"maxiter": cfg.num_steps, "ftol": 1e-8, "gtol": 1e-6},
        )
        return {"u": np.asarray(res.x, dtype=np.float64), "loss_history": history,
                "optimizer": "lbfgs"}

    schedule = optax.cosine_decay_schedule(cfg.lr, max(cfg.num_steps, 1), alpha=0.05)
    opt = optax.adam(schedule)
    lo_j, hi_j = jnp.asarray(lo, dtype=dtype), jnp.asarray(hi, dtype=dtype)

    @jax.jit
    def step(u, state, eps):
        loss, g = value_and_grad(u, eps)
        updates, state = opt.update(g, state)
        return jnp.clip(optax.apply_updates(u, updates), lo_j, hi_j), state, loss

    key = jax.random.PRNGKey(cfg.seed)
    u = jnp.asarray(u0, dtype=dtype)
    state = opt.init(u)
    best_u, best_loss = np.asarray(u, dtype=np.float64), np.inf
    for i in range(cfg.num_steps):
        if cfg.resample_each_step:
            if cfg.whitened_crn or cfg.qmc:
                eps = make_whitened_eps_bank(
                    eps_bank.shape[0], eps_bank.shape[1], cfg.seed + 1 + i, dtype=dtype,
                    qmc=cfg.qmc,
                )
            else:
                eps = jax.random.normal(jax.random.fold_in(key, i), eps_bank.shape, dtype=dtype)
        else:
            eps = eps_bank
        u_next, state, loss = step(u, state, eps)
        loss = float(loss)
        if not np.isfinite(loss):
            break
        history.append(loss)
        if loss < best_loss:
            best_loss, best_u = loss, np.asarray(u, dtype=np.float64)
        u = u_next

    if cfg.resample_each_step:
        return {"u": np.asarray(u, dtype=np.float64), "loss_history": history,
                "optimizer": "adam"}
    final_loss = float(value_and_grad(u, eps_bank)[0])
    history.append(final_loss)
    if np.isfinite(final_loss) and final_loss < best_loss:
        best_u = np.asarray(u, dtype=np.float64)
    return {"u": best_u, "loss_history": history, "optimizer": "adam"}


_PHASE_SCAN_OFFSETS = (-1.8, -1.4, -1.0, -0.6, -0.3, 0.0, 0.3, 0.6, 1.0, 1.4, 1.8)
_STIFFNESS_SCAN_OFFSETS = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0)


def _coarse_phase_lock(
    val_fn: Callable,
    u_start: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    eps_bank: jnp.ndarray,
    dtype,
) -> np.ndarray:
    """Coordinate-wise forward-only coarse scan over u[0] (lattice/scale) then u[1] (log k1).

    Prevents local gradient optimisers from collapsing spring stiffnesses (k -> 0, chi -> 0,
    R -> 1) when an initial lattice parameter or stiffness sits outside the EXAFS phase/amplitude
    basin (e.g. stiff init at 500 K where R > 1 at the starting point).
    """
    best_u = np.clip(u_start.copy(), lo, hi)
    best_f = float(val_fn(jnp.asarray(best_u, dtype=dtype), eps_bank))
    # Pass 1: lock phase (lattice parameter / scale u[0])
    u_base = best_u.copy()
    for delta in _PHASE_SCAN_OFFSETS:
        cand = u_base.copy()
        cand[0] = float(np.clip(u_base[0] + delta, lo[0], hi[0]))
        f = float(val_fn(jnp.asarray(cand, dtype=dtype), eps_bank))
        if np.isfinite(f) and (not np.isfinite(best_f) or f < best_f):
            best_f, best_u = f, cand
    # Pass 2: lock amplitude/disorder (log k1 in u[1]) at locked phase
    if len(best_u) >= 2:
        u_base = best_u.copy()
        for delta in _STIFFNESS_SCAN_OFFSETS:
            cand = u_base.copy()
            cand[1] = float(np.clip(u_base[1] + delta, lo[1], hi[1]))
            f = float(val_fn(jnp.asarray(cand, dtype=dtype), eps_bank))
            if np.isfinite(f) and (not np.isfinite(best_f) or f < best_f):
                best_f, best_u = f, cand
    return best_u


def _fit_staged(
    make_loss: Callable[[float, float], Callable],
    starts: list[np.ndarray],
    lo: np.ndarray,
    hi: np.ndarray,
    cfg: InverseConfig,
    eps_bank: jnp.ndarray,
    stage1_freeze_idx: tuple[int, ...] = (),
) -> dict:
    """Run (optionally two-stage) minimisations from each start; keep the lowest ``rfactor_opt``.

    When ``cfg.two_stage`` is enabled:
      0. Forward-only coarse phase + stiffness lock scan over ``u[0]`` and ``u[1]`` so L-BFGS
         enters the true EXAFS basin instead of collapsing stiffnesses.
      1. If ``rmax > 3.2``, fit the smoother 1st-shell window ``[rmin, 3.0]`` first while
         freezing any outer-shell variables in ``stage1_freeze_idx`` so unidentifiable springs
         cannot drift onto box bounds before Stage 2.
      2. Warm-start and refine all parameters on the full window ``[rmin, rmax]``.
    ``make_loss(rmin, rmax)`` returns a plain scalar ``loss_fn(u, eps)``.
    """
    w = cfg.window
    split_window = cfg.two_stage and w.rmax > 3.2 and w.rmin < 3.0
    loss_full = make_loss(w.rmin, w.rmax)
    vg_full = jax.jit(jax.value_and_grad(loss_full))
    freeze_set = {int(i) for i in stage1_freeze_idx if 0 <= int(i) < len(lo)}
    active_idx = [i for i in range(len(lo)) if i not in freeze_set]
    if split_window:
        loss_first = make_loss(w.rmin, 3.0)
        val_phase = jax.jit(loss_first)
        if freeze_set and active_idx:
            active_j = jnp.asarray(active_idx, dtype=jnp.int32)

            def _make_vg_first(u_base):
                u_ref = jnp.asarray(u_base, dtype=_dtype())

                def loss_sub(u_act, eps):
                    return loss_first(u_ref.at[active_j].set(u_act), eps)

                return jax.jit(jax.value_and_grad(loss_sub))

            vg_first = None
        else:
            vg_first = jax.jit(jax.value_and_grad(loss_first))
            _make_vg_first = None
    else:
        vg_first = None
        _make_vg_first = None
        val_phase = jax.jit(loss_full) if cfg.two_stage else None
    dtype = _dtype()

    best: dict | None = None
    start_rfactors: list[float] = []
    for u_start in starts:
        history: list[float] = []
        u = u_start.copy()
        if cfg.two_stage:
            u = _coarse_phase_lock(val_phase, u, lo, hi, eps_bank, dtype)
        if split_window:
            if _make_vg_first is not None:
                out = _minimize(
                    _make_vg_first(u), u[active_idx], lo[active_idx], hi[active_idx], cfg, eps_bank
                )
                history += out["loss_history"]
                u = u.copy()
                u[active_idx] = out["u"]
            else:
                out = _minimize(vg_first, u, lo, hi, cfg, eps_bank)
                history += out["loss_history"]
                u = out["u"]
        out = _minimize(vg_full, u, lo, hi, cfg, eps_bank)
        history += out["loss_history"]
        f = float(vg_full(jnp.asarray(out["u"], dtype=dtype), eps_bank)[0])
        start_rfactors.append(f)
        if best is None or (
            np.isfinite(f) and (not np.isfinite(best["rfactor_opt"]) or f < best["rfactor_opt"])
        ):
            best = {"u": out["u"], "rfactor_opt": f, "loss_history": history,
                    "optimizer": out["optimizer"]}
    best["start_rfactors"] = start_rfactors
    return best


def _evaluate_fresh(
    forward_fn: ForwardFn,
    pos_eval: jnp.ndarray,
    atomic_numbers: jnp.ndarray,
    node_mask: jnp.ndarray,
    k_grid: jnp.ndarray,
    w: FFTWindowConfig,
    objective: _Objective,
    s02,
    de0,
) -> dict:
    k2chi = _eval_ensemble_in_chunks(forward_fn, pos_eval, atomic_numbers, node_mask)
    chi = k2chi_to_chi(k2chi, k_grid)
    r_grid, chir = exafs_fft(chi, k_grid, s02=s02, de0=de0, **_fft_kwargs(w))
    rfac = objective(chi, s02, de0)
    rfac_kw2 = r_space_rfactor(chir, objective.chir_target, r_grid, rmin=w.rmin, rmax=w.rmax)
    chi_out = shift_and_scale_chi(chi, k_grid, s02, de0)
    out = {
        "rfactor_eval": float(rfac),
        "rfactor_eval_kw2": float(rfac_kw2),
        "chi_pred_eval": np.asarray(chi_out),
        "r_grid": np.asarray(r_grid),
        "chir_pred_eval": np.asarray(chir),
        "chir_target": np.asarray(objective.chir_target),
    }
    if objective.kweights is not None:
        by_kw = {}
        for kw in objective.kweights:
            _, cp = exafs_fft(
                chi, k_grid, s02=s02, de0=de0, kmin=w.kmin, kmax=w.kmax, dk=w.dk, kweight=kw
            )
            _, ct = exafs_fft(
                objective.chi_target, k_grid, kmin=w.kmin, kmax=w.kmax, dk=w.dk, kweight=kw
            )
            by_kw[float(kw)] = float(r_space_rfactor(cp, ct, r_grid, rmin=w.rmin, rmax=w.rmax))
        out["rfactor_eval_by_kw"] = by_kw
    return out


# ---------------------------------------------------------------------------
# Uncertainty quantification and physics diagnostics
# ---------------------------------------------------------------------------


def _noise_sigma2(chi_target, k_grid, w: FFTWindowConfig, objective: _Objective) -> float:
    """Squared complex-|chi(R)| noise level, floored at 1e-4 of the mean in-window signal power."""
    sigma_r = float(
        estimate_r_noise(chi_target, k_grid, kmin=w.kmin, kmax=w.kmax, dk=w.dk, kweight=w.kweight)
    )
    r = np.asarray(objective.r_grid)
    sel = (r >= w.rmin) & (r <= w.rmax)
    sig2 = np.abs(np.asarray(objective.chir_target)[sel]) ** 2
    mean_t2 = float(np.mean(sig2)) if sel.any() else 0.0
    if not np.isfinite(sigma_r):
        sigma_r = 0.0
    return max(sigma_r**2, 1e-4 * mean_t2, 1e-30)


def _signal_power(objective: _Objective) -> float:
    """Mean in-window ``|chi(R)|^2`` of the target (the R-factor's normalisation per point)."""
    w = objective.w
    r = np.asarray(objective.r_grid)
    sel = (r >= w.rmin) & (r <= w.rmax)
    return float(np.mean(np.abs(np.asarray(objective.chir_target)[sel]) ** 2)) if sel.any() else 1.0


def _chi2_from_rfactor(rfactor: float, n_idp: float, sigma2: float, objective: _Objective) -> float:
    """chi^2 = n_idp * R / noise_rel2, ``noise_rel2 = sigma_r^2 / mean in-window |chi(R)|^2``."""
    mean_t2 = _signal_power(objective)
    noise_rel2 = max(sigma2 / max(mean_t2, 1e-300), 1e-4)
    return float(n_idp) * float(rfactor) / noise_rel2


def _fd_jacobian(fn: Callable, p: jnp.ndarray) -> np.ndarray:
    rel = 1e-5 if _dtype() == jnp.float64 else 3e-3
    p_np = np.asarray(p, dtype=np.float64)
    cols = []
    for i in range(len(p_np)):
        h = rel * max(abs(p_np[i]), 1.0)
        up, dn = p_np.copy(), p_np.copy()
        up[i] += h
        dn[i] -= h
        f_up = np.asarray(fn(jnp.asarray(up, dtype=p.dtype)), dtype=np.float64)
        f_dn = np.asarray(fn(jnp.asarray(dn, dtype=p.dtype)), dtype=np.float64)
        cols.append((f_up - f_dn) / (2.0 * h))
    return np.stack(cols, axis=1)


def compute_parameter_uncertainties(
    residual_fn: Callable[[jnp.ndarray], jnp.ndarray],
    p_phys,
    param_names: list[str],
    n_idp: float,
    sigma_r2: float,
    chi2: float | None = None,
    prior_sigma: dict[str, float] | None = None,
    prior_mean: dict[str, float] | None = None,
    prior_scale: float | None = None,
    signal_power: float | None = None,
) -> dict:
    """Gauss-Newton parameter uncertainties from the residual Jacobian.

    ``prior_sigma`` maps parameter names to the sigma of a Gaussian prior; its precision is added to
    the information matrix, so the reported errors are posterior errors. The optimiser charges
    ``prior_scale * z^2`` in R-factor units, which is ``n_idp * signal_power / (2 sigma2) *
    prior_scale * z^2`` in the chi^2 units of the information matrix; passing ``prior_scale`` and
    ``signal_power`` (mean in-window ``|chi(R)|^2`` of the target) weights the prior the same way, so
    the posterior errors match the fit that was actually run. Without them the precision is
    ``1 / sigma^2`` (a unit-chi^2 prior). ``prior_mean`` adds ``priors`` (z-score and shrinkage per
    parameter; shrinkage near 1 means the data did not narrow the prior) to the result.

    ``residual_fn(p_phys)`` returns the concatenated ``[Re, Im]`` R-space residual over the fit
    window. Its ``n_pts`` entries stand for ``n_idp`` independent points, so the information
    matrix is ``(n_idp / n_pts) J^T J / sigma2`` with ``sigma2 = max(sigma_r2 / 2, rss / (n_pts -
    n_par))`` (per real component; the residual term is the usual reduced-chi^2 inflation).
    The covariance is a symmetric positive-definite (eigenvalue-floored) inverse computed in
    a column-normalised basis. Forward-mode ``jacfwd`` is tried first; if the forward model
    only defines reverse rules (``custom_vjp`` eigen-solvers) central differences are used.
    """
    dtype = _dtype()
    p = jnp.asarray(np.asarray(p_phys, dtype=np.float64), dtype=dtype)
    fn = jax.jit(residual_fn)
    r0 = np.asarray(fn(p), dtype=np.float64)
    try:
        J = np.asarray(jax.jacfwd(fn)(p), dtype=np.float64)
    except (TypeError, NotImplementedError):
        J = _fd_jacobian(fn, p)
    n_pts, n_par = J.shape
    rss = float(r0 @ r0)
    scale = float(n_idp) / max(n_pts, 1)
    sigma2 = max(0.5 * sigma_r2, rss / max(n_pts - n_par, 1), 1e-300)

    F = scale * (J.T @ J) / sigma2
    prior_weight = 1.0
    if prior_scale is not None and signal_power is not None:
        prior_weight = float(prior_scale) * float(n_idp) * float(signal_power) / (2.0 * sigma2)
    for name, sg in (prior_sigma or {}).items():
        if name in param_names:
            i = list(param_names).index(name)
            F[i, i] += prior_weight / float(sg) ** 2
    d = np.sqrt(np.clip(np.diag(F), 0.0, None))
    d = np.where(d > 0, d, 1.0)
    Fn = 0.5 * (F + F.T) / np.outer(d, d)
    evals, evecs = np.linalg.eigh(Fn)
    cond_number = float(evals.max() / max(float(evals.min()), 1e-300))
    evals = np.maximum(evals, 1e-10 * max(float(evals.max()), 1.0))
    cov = (evecs / evals) @ evecs.T / np.outer(d, d)
    cov = 0.5 * (cov + cov.T)
    stderr = np.sqrt(np.diag(cov))
    corr = np.clip(cov / np.outer(stderr, stderr), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    if chi2 is None:
        chi2 = scale * rss / (0.5 * sigma_r2)
    ic = information_criteria(chi2, n_par, n_idp)
    prior_report = {}
    for name, sg in (prior_sigma or {}).items():
        if name not in param_names:
            continue
        i = list(param_names).index(name)
        entry = {
            "sigma": float(sg),
            "effective_sigma": float(sg) / math.sqrt(prior_weight),
            "posterior_stderr": float(stderr[i]),
            "shrinkage": float(cov[i, i] * prior_weight / float(sg) ** 2),
        }
        mean = (prior_mean or {}).get(name)
        if mean is not None:
            entry["mean"] = float(mean)
            entry["z"] = float((float(p[i]) - float(mean)) / entry["effective_sigma"])
        prior_report[name] = entry
    return {
        "priors": prior_report,
        "prior_weight": float(prior_weight),
        "param_names": list(param_names),
        "params": [float(v) for v in np.asarray(p)],
        "param_stderr": stderr,
        "cov_matrix": cov,
        "corr_matrix": corr,
        "n_idp": float(n_idp),
        "n_params": int(n_par),
        "n_pts": int(n_pts),
        "sigma_r": math.sqrt(sigma_r2),
        "sigma2_eff": float(sigma2),
        "cond_number": cond_number,
        "rss": rss,
        "chi2": ic["chi2"],
        "chi2_red": ic["chi2_red"],
        "dof": ic["dof"],
        "aic": ic["aic"],
        "bic": ic["bic"],
    }


def check_fit_diagnostics(
    param_names: list[str],
    p_phys,
    corr_matrix=None,
    msrds: dict | None = None,
    rfactor_opt: float | None = None,
    rfactor_eval: float | None = None,
    at_bounds: list[str] | tuple[str, ...] = (),
    corr_threshold: float = 0.90,
    cond_number: float | None = None,
    window_rmax: float | None = None,
    k2_free: bool = False,
    prior_report: dict | None = None,
    shrinkage_threshold: float = 0.8,
) -> list[str]:
    """Human-readable warnings for unphysical or poorly-determined fits.

    ``cond_number`` is the condition number of the normalised information matrix;
    ``window_rmax`` and ``k2_free`` flag a free ``k2`` on a first-shell-only window;
    ``prior_report`` (``uq["priors"]``) flags parameters whose posterior is barely narrower than
    the prior (``shrinkage > shrinkage_threshold``): the value is the prior, not a measurement.
    """
    msgs: list[str] = []
    p = {n: float(v) for n, v in zip(param_names, p_phys)}
    if msrds and 1 in msrds and 2 in msrds and msrds[1] >= msrds[2]:
        msgs.append(
            f"unphysical MSRD ordering: sigma2_1={msrds[1]:.5f} >= sigma2_2={msrds[2]:.5f}"
        )
    if (
        rfactor_opt is not None
        and rfactor_eval is not None
        and rfactor_eval > 1.5 * max(rfactor_opt, 1e-4)
    ):
        msgs.append(
            f"possible CRN overfitting: rfactor_eval={rfactor_eval:.4g} > 1.5 x "
            f"rfactor_opt={rfactor_opt:.4g} (increase n_samples or use whitened_crn)"
        )
    if msrds and 1 in msrds and 2 in msrds and msrds[1] > 0 and msrds[2] > 2.0 * msrds[1]:
        msgs.append(
            f"sigma2_2 / sigma2_1 = {msrds[2] / msrds[1]:.2f} > 2: unusually soft 2nd shell "
            "(typically k2 / k1_perp absorbing misfit on a short window)"
        )
    if k2_free and window_rmax is not None and window_rmax <= 3.2:
        msgs.append(
            f"k2 is free on a first-shell window (rmax={window_rmax:g} A): k1 and k2 are not "
            "separately identifiable; prefer fix_k2_ratio from the extended-window fit"
        )
    if cond_number is not None and cond_number > 1e4:
        msgs.append(f"ill-conditioned information matrix (cond = {cond_number:.1e})")
    if corr_matrix is not None:
        corr = np.asarray(corr_matrix)
        for i in range(len(param_names)):
            for j in range(i + 1, len(param_names)):
                if abs(corr[i, j]) > corr_threshold:
                    msgs.append(
                        f"high parameter correlation: corr({param_names[i]}, {param_names[j]}) "
                        f"= {corr[i, j]:+.3f}"
                    )
    for name, rep in (prior_report or {}).items():
        if rep["shrinkage"] > shrinkage_threshold:
            msgs.append(
                f"{name} is prior-dominated: posterior stderr {rep['posterior_stderr']:.3g} is "
                f"{rep['shrinkage']:.0%} (variance) of the effective prior sigma "
                f"{rep['effective_sigma']:.3g}; the data does not constrain it"
            )
    for name in at_bounds:
        msgs.append(f"parameter {name} is at its optimisation bound")
    if "s02" in p and not 0.6 <= p["s02"] <= 1.1:
        msgs.append(f"S0^2 = {p['s02']:.3f} outside the physical range [0.6, 1.1]")
    if "de0" in p and abs(p["de0"]) > 10.0:
        msgs.append(f"|dE0| = {abs(p['de0']):.2f} eV exceeds 10 eV")
    return msgs


def _bound_hits(names: list[str], u, lo, hi, tol: float = 1e-3) -> list[str]:
    u, lo, hi = np.asarray(u), np.asarray(lo), np.asarray(hi)
    hits = []
    for i, n in enumerate(names):
        if (np.isfinite(lo[i]) and u[i] - lo[i] < tol) or (np.isfinite(hi[i]) and hi[i] - u[i] < tol):
            hits.append(n)
    return hits


def _uq_report(
    residual_fn,
    p_phys,
    names,
    n_idp,
    sigma2,
    chi2,
    u,
    lo,
    hi,
    msrds,
    rfactor_opt,
    rfactor_eval,
    prior_sigma: dict[str, float] | None = None,
    window_rmax: float | None = None,
    k2_free: bool = False,
    prior_mean: dict[str, float] | None = None,
    prior_scale: float | None = None,
    signal_power: float | None = None,
) -> dict:
    uq = compute_parameter_uncertainties(
        residual_fn, p_phys, names, n_idp, sigma2, chi2=chi2, prior_sigma=prior_sigma,
        prior_mean=prior_mean, prior_scale=prior_scale, signal_power=signal_power,
    )
    uq["diagnostics"] = check_fit_diagnostics(
        names, p_phys, uq["corr_matrix"], msrds, rfactor_opt, rfactor_eval,
        at_bounds=_bound_hits(names, u, lo, hi),
        cond_number=uq["cond_number"], window_rmax=window_rmax, k2_free=k2_free,
        prior_report=uq["priors"],
    )
    return uq


# ---------------------------------------------------------------------------
# Stage 1: Einstein smoke test
# ---------------------------------------------------------------------------


def optimize_einstein(
    forward_fn: ForwardFn,
    chi_target,
    k_grid,
    topology: EinsteinTopology,
    init_a: float = 3.70,
    init_sigma: float = 0.12,
    cfg: InverseConfig | None = None,
) -> dict:
    """Fit ``(a, sigma_atom)`` of an uncorrelated Einstein ensemble to ``chi_target`` (unweighted chi(k))."""
    cfg = cfg or InverseConfig()
    w = cfg.window
    dtype = _dtype()
    k_grid = jnp.asarray(k_grid, dtype=dtype)
    chi_target = jnp.asarray(chi_target, dtype=dtype)
    z, mask = topology.atomic_numbers, topology.node_mask

    obj = _Objective(chi_target, k_grid, w, cfg.kweights)

    def loss_fn(u, eps):
        a = u[0] * A_SCALE
        sigma = to_positive(u[1], SIGMA_MIN)
        pos = sample_einstein_clusters(a, sigma, eps, topology)
        chi = k2chi_to_chi(_forward_chunked(forward_fn, pos, z, mask, cfg.grad_chunk_size), k_grid)
        return obj(chi)

    vg = jax.jit(jax.value_and_grad(loss_fn))
    u0 = np.array(
        [init_a / A_SCALE, float(from_positive(init_sigma, SIGMA_MIN))], dtype=np.float64
    )
    eps_bank = _opt_bank(topology, cfg)
    out = _minimize(vg, u0, _EIN_LO, _EIN_HI, cfg, eps_bank)

    u = jnp.asarray(out["u"], dtype=dtype)
    a = u[0] * A_SCALE
    sigma = to_positive(u[1], SIGMA_MIN)
    rfactor_opt = float(vg(u, eps_bank)[0])

    eps_eval = _eval_bank(topology, cfg)
    pos_eval = sample_einstein_clusters(a, sigma, eps_eval, topology)
    ev = _evaluate_fresh(forward_fn, pos_eval, z, mask, k_grid, w, obj, 1.0, 0.0)
    return {
        "a": float(a),
        "sigma_atom": float(sigma),
        "rfactor_opt": rfactor_opt,
        "loss_history": out["loss_history"],
        "optimizer": out["optimizer"],
        **ev,
    }


# ---------------------------------------------------------------------------
# Stage 2: correlated harmonic spring network
# ---------------------------------------------------------------------------


_START_PATTERNS = (  # (sign of da, |da| / A, k1 factor, sign of d(de0))
    (+1.0, 0.10, 0.5, +1.0),
    (-1.0, 0.10, 2.0, -1.0),
    (+1.0, 0.08, 2.0, -1.0),
    (-1.0, 0.12, 0.5, +1.0),
)


class _HarmonicParams:
    """Normalised free variables <-> physical parameters of the harmonic FCC model.

    Free variables (in order): ``a/0.1, log k1``, then ``k2`` (``log k2``, ``log(k2/k1)`` under
    ``enforce_k2_le_k1``, signed ``(k2/k1)/0.2`` under ``allow_negative_k2``, or omitted when
    ``fix_k2_ratio`` is set), then optionally ``log s02, de0/2`` (nuisance), signed
    ``(k1_perp/k1)/0.2`` (``fit_transverse``; omitted when ``fix_k1_perp_ratio`` is set),
    ``anharmonic_g3`` and ``alpha_T / 1e-4``.
    """

    def __init__(
        self,
        cfg: InverseConfig,
        init_a: float,
        init_k1: float,
        init_k2: float,
        fit_nuisance: bool,
        init_s02: float,
        init_de0: float,
        init_k1_perp: float = 0.0,
        init_g3: float = 0.0,
        init_alpha_T: float = 0.0,
        thermal: bool = False,
    ):
        self.enforce = cfg.enforce_k2_le_k1
        self.allow_negative_k2 = cfg.allow_negative_k2
        self.fix_k2_ratio = cfg.fix_k2_ratio
        self.fix_k1_perp_ratio = cfg.fix_k1_perp_ratio
        names = ["a", "k1"]
        lo = [_A_BOUNDS[0] / A_SCALE, _LOGK1_BOUNDS[0]]
        hi = [_A_BOUNDS[1] / A_SCALE, _LOGK1_BOUNDS[1]]
        u0 = [init_a / A_SCALE, math.log(init_k1)]
        if self.fix_k2_ratio is None:
            names.append("k2")
            if self.allow_negative_k2:
                lo.append(_K2_SIGNED_RATIO_BOUNDS[0] / K_RATIO_SCALE)
                hi.append(_K2_SIGNED_RATIO_BOUNDS[1] / K_RATIO_SCALE)
                u0.append((init_k2 / init_k1) / K_RATIO_SCALE)
            elif self.enforce:
                lo.append(_LOGK2_RATIO_BOUNDS[0])
                hi.append(_LOGK2_RATIO_BOUNDS[1])
                u0.append(min(math.log(max(init_k2 / init_k1, 1e-6)), _LOGK2_RATIO_BOUNDS[1]))
            else:
                lo.append(_LOGK2_BOUNDS[0])
                hi.append(_LOGK2_BOUNDS[1])
                u0.append(math.log(max(init_k2, 1e-6)))
        if fit_nuisance:
            names += ["s02", "de0"]
            lo += [_LOGS02_BOUNDS[0], _DE0_BOUNDS[0] / DE0_SCALE]
            hi += [_LOGS02_BOUNDS[1], _DE0_BOUNDS[1] / DE0_SCALE]
            u0 += [math.log(max(init_s02, 1e-6)), init_de0 / DE0_SCALE]
        if cfg.fit_transverse and self.fix_k1_perp_ratio is None:
            names.append("k1_perp")
            lo.append(_K1PERP_RATIO_BOUNDS[0] / K_RATIO_SCALE)
            hi.append(_K1PERP_RATIO_BOUNDS[1] / K_RATIO_SCALE)
            u0.append((init_k1_perp / init_k1) / K_RATIO_SCALE)
        if cfg.fit_anharmonic:
            names.append("anharmonic_g3")
            lo.append(_G3_BOUNDS[0])
            hi.append(_G3_BOUNDS[1])
            u0.append(float(init_g3))
        if thermal:
            names.append("alpha_T")
            lo.append(_ALPHA_BOUNDS[0] / ALPHA_T_SCALE)
            hi.append(_ALPHA_BOUNDS[1] / ALPHA_T_SCALE)
            u0.append(init_alpha_T / ALPHA_T_SCALE)
        self.names = names
        self.lo, self.hi = np.array(lo), np.array(hi)
        self.u0 = np.clip(np.array(u0, dtype=np.float64), self.lo, self.hi)
        self.fixed = {
            "s02": float(init_s02), "de0": float(init_de0), "k1_perp": 0.0,
            "anharmonic_g3": 0.0, "alpha_T": float(init_alpha_T),
        }
        self.fit_s02 = fit_nuisance
        self.fit_g3 = cfg.fit_anharmonic

    def physical(self, u) -> dict:
        raw = {n: u[i] for i, n in enumerate(self.names)}
        p = dict(self.fixed)
        p["a"] = raw["a"] * A_SCALE
        p["k1"] = jnp.exp(raw["k1"])
        if self.fix_k2_ratio is not None:
            p["k2"] = p["k1"] * self.fix_k2_ratio
        elif self.allow_negative_k2:
            p["k2"] = p["k1"] * (raw["k2"] * K_RATIO_SCALE)
        elif self.enforce:
            p["k2"] = p["k1"] * jnp.exp(raw["k2"])
        else:
            p["k2"] = jnp.exp(raw["k2"])
        if "s02" in raw:
            p["s02"], p["de0"] = jnp.exp(raw["s02"]), raw["de0"] * DE0_SCALE
        if self.fix_k1_perp_ratio is not None:
            p["k1_perp"] = p["k1"] * self.fix_k1_perp_ratio
        elif "k1_perp" in raw:
            p["k1_perp"] = p["k1"] * (raw["k1_perp"] * K_RATIO_SCALE)
        if "anharmonic_g3" in raw:
            p["anharmonic_g3"] = raw["anharmonic_g3"]
        if "alpha_T" in raw:
            p["alpha_T"] = raw["alpha_T"] * ALPHA_T_SCALE
        return p

    def vector(self, p: dict) -> jnp.ndarray:
        return jnp.stack([jnp.asarray(p[n]) for n in self.names])

    def from_vector(self, pv) -> dict:
        p = dict(self.fixed)
        p.update({n: pv[i] for i, n in enumerate(self.names)})
        if self.fix_k2_ratio is not None:
            p["k2"] = p["k1"] * self.fix_k2_ratio
        if self.fix_k1_perp_ratio is not None:
            p["k1_perp"] = p["k1"] * self.fix_k1_perp_ratio
        return p

    def stage1_freeze_indices(self) -> tuple[int, ...]:
        """Indices of outer-shell/transverse springs to hold fixed during 1st-shell Stage 1."""
        return tuple(i for i, n in enumerate(self.names) if n in ("k2", "k1_perp"))

    def starts(self, n_starts: int) -> list[np.ndarray]:
        """Deterministic starts: the exact initial guess, then fixed perturbations of it."""
        out = [self.u0.copy()]
        idx = {n: i for i, n in enumerate(self.names)}
        for s in range(1, max(n_starts, 1)):
            sa, da, kf, sd = _START_PATTERNS[(s - 1) % len(_START_PATTERNS)]
            u = self.u0.copy()
            u[idx["a"]] += sa * da / A_SCALE
            u[idx["k1"]] += math.log(kf)
            if self.enforce and "k2" in idx and not self.allow_negative_k2:
                u[idx["k2"]] -= math.log(kf)  # keep k2 itself fixed
            if "de0" in idx:
                u[idx["de0"]] += sd * 3.0 / DE0_SCALE
            out.append(np.clip(u, self.lo, self.hi))
        return out


def _sample_harmonic(p: dict, a, T: float, eps, topology, quantum: bool, mass_amu: float):
    return sample_harmonic_clusters(
        a, p["k1"], p["k2"], eps, topology, temperature_K=T, k1_perp=p["k1_perp"],
        quantum=quantum, mass_amu=mass_amu, anharmonic_g3=p["anharmonic_g3"],
    )


def _active_priors(cfg: InverseConfig, params: _HarmonicParams) -> dict[str, tuple[float, float]]:
    """``(mean, sigma)`` of each Gaussian prior on a parameter that is actually fitted."""
    candidates = (
        ("s02", cfg.s02_prior, params.fit_s02),
        ("anharmonic_g3", cfg.g3_prior, params.fit_g3),
        ("k1", cfg.k1_prior, True),
        ("k2", cfg.k2_prior, params.fix_k2_ratio is None),
    )
    return {name: prior for name, prior, active in candidates if prior is not None and active}


def _prior_sigmas(cfg: InverseConfig, params: _HarmonicParams) -> dict[str, float]:
    """Sigma of each active Gaussian prior, keyed by physical parameter name."""
    return {name: sg for name, (_, sg) in _active_priors(cfg, params).items()}


def _prior_penalty(p: dict, cfg: InverseConfig, params: _HarmonicParams):
    """``prior_scale * sum_i ((x_i - mean_i) / sigma_i)^2`` over the active priors (else 0)."""
    total = 0.0
    for name, (mean, sg) in _active_priors(cfg, params).items():
        total = total + ((p[name] - mean) / sg) ** 2
    return cfg.prior_scale * total


def _stability_term(p: dict, topology: HarmonicFCCTopology, cfg: InverseConfig):
    signed = (
        cfg.fit_transverse
        or cfg.allow_negative_k2
        or cfg.fix_k1_perp_ratio is not None
        or (cfg.fix_k2_ratio is not None and cfg.fix_k2_ratio < 0.0)
    )
    if not signed or cfg.stability_weight <= 0.0:
        return 0.0
    H = build_hessian(topology, p["k1"], p["k2"], p["k1_perp"])
    return cfg.stability_weight * hessian_stability_penalty(H, min_eig=1e-2 * p["k1"])


def optimize_harmonic(
    forward_fn: ForwardFn,
    chi_target,
    k_grid,
    topology: HarmonicFCCTopology,
    init_a: float = 3.71,
    init_k1: float = 4.0,
    init_k2: float = 0.5,
    fit_nuisance: bool = False,
    init_s02: float = 1.0,
    init_de0: float = 0.0,
    cfg: InverseConfig | None = None,
    init_k1_perp: float = 0.0,
    init_anharmonic_g3: float = 0.0,
) -> dict:
    """Fit ``(a, k1, k2)`` (and ``S0^2``, ``dE0`` if ``fit_nuisance``) to ``chi_target`` (unweighted chi(k)).

    Normalised variables: ``(a/0.1, log k1, log k2, log s02, de0/2)``. If ``fit_nuisance`` is False,
    ``init_s02`` / ``init_de0`` are held fixed. ``cfg`` additionally selects whitened/QMC CRN banks,
    multi-k-weight R-factors, two-stage windows (freezing outer-shell springs in Stage 1),
    deterministic multi-start, ``k2 <= 0.60 k1`` (``enforce_k2_le_k1``), signed ``k2`` / ``k1_perp``
    with a smooth dynamical-stability barrier, fixed ``k2 / k1`` and ``k1_perp / k1``
    (``fix_k2_ratio`` / ``fix_k1_perp_ratio``), quantum (Bose-Einstein) covariances, anharmonic
    ``g3``, optional Gaussian priors on ``S0^2`` / ``g3`` / ``k1`` / ``k2`` (``cfg.s02_prior`` etc.) and
    Gauss-Newton uncertainties (``res["uq"]``). ``rfactor_opt`` is the pure R-factor on the
    optimisation bank (without stability or prior terms), comparable to ``rfactor_eval``.
    """
    cfg = cfg or InverseConfig()
    w = cfg.window
    dtype = _dtype()
    k_grid = jnp.asarray(k_grid, dtype=dtype)
    chi_target = jnp.asarray(chi_target, dtype=dtype)
    z, mask = topology.atomic_numbers, topology.node_mask
    T = cfg.temperature_K

    obj = _Objective(chi_target, k_grid, w, cfg.kweights)
    params = _HarmonicParams(
        cfg, init_a, init_k1, init_k2, fit_nuisance, init_s02, init_de0,
        init_k1_perp, init_anharmonic_g3,
    )

    def make_rfactor(rmin, rmax):
        def rfactor_fn(u, eps):
            p = params.physical(u)
            pos = _sample_harmonic(p, p["a"], T, eps, topology, cfg.quantum, cfg.mass_amu)
            chi = k2chi_to_chi(
                _forward_chunked(forward_fn, pos, z, mask, cfg.grad_chunk_size), k_grid
            )
            return obj(chi, p["s02"], p["de0"], rmin, rmax)

        return rfactor_fn

    def make_loss(rmin, rmax):
        rfactor_fn = make_rfactor(rmin, rmax)

        def loss_fn(u, eps):
            p = params.physical(u)
            return (
                rfactor_fn(u, eps)
                + _stability_term(p, topology, cfg)
                + _prior_penalty(p, cfg, params)
            )

        return loss_fn

    eps_bank = _opt_bank(topology, cfg)
    fit = _fit_staged(
        make_loss,
        params.starts(cfg.n_starts),
        params.lo,
        params.hi,
        cfg,
        eps_bank,
        stage1_freeze_idx=params.stage1_freeze_indices(),
    )

    u = jnp.asarray(fit["u"], dtype=dtype)
    p = params.physical(u)
    a, k1, k2, s02, de0 = p["a"], p["k1"], p["k2"], p["s02"], p["de0"]
    rfactor_opt = float(jax.jit(make_rfactor(w.rmin, w.rmax))(u, eps_bank))

    eps_eval = _eval_bank(topology, cfg)
    pos_eval = _sample_harmonic(p, a, T, eps_eval, topology, cfg.quantum, cfg.mass_amu)
    ev = _evaluate_fresh(forward_fn, pos_eval, z, mask, k_grid, w, obj, s02, de0)
    msrds = compute_analytical_msrds(
        topology, k1, k2, temperature_K=T, k1_perp=p["k1_perp"],
        quantum=cfg.quantum, mass_amu=cfg.mass_amu,
    )
    msrds = {int(m): float(v) for m, v in msrds.items()}
    fitted_shell_stats = compute_cluster_shell_cumulants(pos_eval, topology)
    out = {
        "a": float(a),
        "k1": float(k1),
        "k2": float(k2),
        "s02": float(s02),
        "de0": float(de0),
        "temperature_K_assumed": float(T),
        "msrds": msrds,
        "fitted_shell_stats": fitted_shell_stats,
        "rfactor_opt": rfactor_opt,
        "objective_opt": fit["rfactor_opt"],
        "loss_history": fit["loss_history"],
        "optimizer": fit["optimizer"],
        **ev,
    }
    if cfg.fix_k2_ratio is not None:
        out["k2_fixed_ratio"] = float(cfg.fix_k2_ratio)
    if cfg.fix_k1_perp_ratio is not None:
        out["k1_perp_fixed_ratio"] = float(cfg.fix_k1_perp_ratio)
    if cfg.fit_transverse or cfg.fix_k1_perp_ratio is not None:
        out["k1_perp"] = float(p["k1_perp"])
    if cfg.fit_anharmonic:
        out["anharmonic_g3"] = float(p["anharmonic_g3"])
    prior_sigma = _prior_sigmas(cfg, params)
    if prior_sigma:
        out["priors"] = {
            "s02": cfg.s02_prior if "s02" in prior_sigma else None,
            "anharmonic_g3": cfg.g3_prior if "anharmonic_g3" in prior_sigma else None,
            "k1": cfg.k1_prior if "k1" in prior_sigma else None,
            "k2": cfg.k2_prior if "k2" in prior_sigma else None,
            "prior_scale": cfg.prior_scale,
        }
    if cfg.n_starts > 1:
        out["start_rfactors"] = fit["start_rfactors"]
    k2_free = params.fix_k2_ratio is None
    out["diagnostics"] = check_fit_diagnostics(
        params.names, params.vector(p), None, msrds, rfactor_opt, ev["rfactor_eval"],
        at_bounds=_bound_hits(params.names, fit["u"], params.lo, params.hi),
        window_rmax=w.rmax, k2_free=k2_free,
    )

    if cfg.compute_uq:
        resid = obj.residual_fn()

        # Jacobian and residual on the independent evaluation bank so ``rss`` and ``chi2`` (which
        # derives from ``rfactor_eval``) refer to the same, out-of-sample ensemble.
        def residual(pv):
            q = params.from_vector(pv)
            pos = _sample_harmonic(q, q["a"], T, eps_eval, topology, cfg.quantum, cfg.mass_amu)
            chi = k2chi_to_chi(
                _forward_chunked(forward_fn, pos, z, mask, cfg.grad_chunk_size), k_grid
            )
            return resid(chi, q["s02"], q["de0"])

        n_idp = nyquist_nidp(w.kmin, w.kmax, w.rmin, w.rmax)
        sigma2 = _noise_sigma2(chi_target, k_grid, w, obj)
        chi2 = _chi2_from_rfactor(ev["rfactor_eval"], n_idp, sigma2, obj)
        out["uq"] = _uq_report(
            residual, params.vector(p), params.names, n_idp, sigma2, chi2, fit["u"],
            params.lo, params.hi, msrds, rfactor_opt, ev["rfactor_eval"],
            prior_sigma=prior_sigma, window_rmax=w.rmax, k2_free=k2_free,
            prior_mean={n: m for n, (m, _) in _active_priors(cfg, params).items()},
            prior_scale=cfg.prior_scale, signal_power=_signal_power(obj),
        )

        def msrd_pair(pv):
            q = params.from_vector(pv)
            m = compute_analytical_msrds(
                topology, q["k1"], q["k2"], temperature_K=T, k1_perp=q["k1_perp"],
                quantum=cfg.quantum, mass_amu=cfg.mass_amu,
            )
            return jnp.stack([jnp.asarray(m[1]), jnp.asarray(m[2])])

        # Propagate the parameter covariance to the observables that EXAFS does constrain.
        J_obs = _fd_jacobian(msrd_pair, params.vector(p))
        var = np.einsum("ip,pq,iq->i", J_obs, np.asarray(out["uq"]["cov_matrix"]), J_obs)
        se = np.sqrt(np.clip(var, 0.0, None))
        out["uq"]["msrd_stderr"] = {1: float(se[0]), 2: float(se[1])}
        out["uq"]["msrd_rel_stderr"] = {
            1: float(se[0] / max(msrds[1], 1e-300)), 2: float(se[1] / max(msrds[2], 1e-300)),
        }
        out["diagnostics"] = out["uq"]["diagnostics"]
        out["n_idp"], out["bic"], out["aic"] = n_idp, out["uq"]["bic"], out["uq"]["aic"]
    return out


# ---------------------------------------------------------------------------
# Joint temperature series
# ---------------------------------------------------------------------------


def optimize_temperature_series(
    forward_fn: ForwardFn,
    targets_by_T: dict[float, np.ndarray | jnp.ndarray],
    k_grid,
    topology: HarmonicFCCTopology,
    init_a: float = 3.61,
    init_k1: float = 1.8,
    init_k2: float = 0.25,
    init_s02: float = 0.85,
    init_de0: float = 0.0,
    init_alpha_T: float = 1.5e-5,
    t_ref: float = 300.0,
    fit_nuisance: bool = True,
    quantum: bool = True,
    mass_amu: float = 63.546,
    cfg: InverseConfig | None = None,
) -> dict:
    """Jointly fit ``(a0, k1, k2, alpha_T[, s02, de0])`` to spectra at several temperatures.

    ``a(T) = a0 (1 + alpha_T (T - t_ref))``; force constants, ``S0^2`` and ``dE0`` are shared, so
    the temperature dependence of the Debye-Waller factor breaks the ``k``-vs-``T`` degeneracy of
    a single spectrum. The loss is the mean R-factor over temperatures. ``alpha_T`` is optimised
    as ``alpha_T / 1e-4``. The ``quantum`` / ``mass_amu`` arguments (not ``cfg.quantum`` /
    ``cfg.mass_amu``) select the covariance here, and ``cfg`` priors are not applied.
    """
    cfg = cfg or InverseConfig()
    w = cfg.window
    dtype = _dtype()
    k_grid = jnp.asarray(k_grid, dtype=dtype)
    temps = sorted(float(t) for t in targets_by_T)
    lookup = {float(t): v for t, v in targets_by_T.items()}
    chis = {t: jnp.asarray(lookup[t], dtype=dtype) for t in temps}
    objs = {t: _Objective(chis[t], k_grid, w, cfg.kweights) for t in temps}
    z, mask = topology.atomic_numbers, topology.node_mask

    params = _HarmonicParams(
        cfg, init_a, init_k1, init_k2, fit_nuisance, init_s02, init_de0,
        init_alpha_T=init_alpha_T, thermal=True,
    )

    def a_of_T(p, t):
        return p["a"] * (1.0 + p["alpha_T"] * (t - t_ref))

    def make_loss(rmin, rmax):
        def loss_fn(u, eps):
            p = params.physical(u)
            total = 0.0
            for t in temps:
                pos = _sample_harmonic(p, a_of_T(p, t), t, eps, topology, quantum, mass_amu)
                chi = k2chi_to_chi(
                    _forward_chunked(forward_fn, pos, z, mask, cfg.grad_chunk_size), k_grid
                )
                total = total + objs[t](chi, p["s02"], p["de0"], rmin, rmax)
            return total / len(temps) + _stability_term(p, topology, cfg)

        return loss_fn

    eps_bank = _opt_bank(topology, cfg)
    fit = _fit_staged(
        make_loss,
        params.starts(cfg.n_starts),
        params.lo,
        params.hi,
        cfg,
        eps_bank,
        stage1_freeze_idx=params.stage1_freeze_indices(),
    )

    u = jnp.asarray(fit["u"], dtype=dtype)
    p = params.physical(u)
    eps_eval = _eval_bank(topology, cfg)
    rf_by_T, msrds_by_T, a_by_T, evs = {}, {}, {}, {}
    for t in temps:
        a_t = a_of_T(p, t)
        a_by_T[t] = float(a_t)
        pos_eval = _sample_harmonic(p, a_t, t, eps_eval, topology, quantum, mass_amu)
        evs[t] = _evaluate_fresh(
            forward_fn, pos_eval, z, mask, k_grid, w, objs[t], p["s02"], p["de0"]
        )
        rf_by_T[t] = evs[t]["rfactor_eval"]
        ms = compute_analytical_msrds(
            topology, p["k1"], p["k2"], temperature_K=t, k1_perp=p["k1_perp"],
            quantum=quantum, mass_amu=mass_amu,
        )
        msrds_by_T[t] = {int(m): float(v) for m, v in ms.items()}

    out = {
        "a0": float(p["a"]),
        "alpha_T": float(p["alpha_T"]),
        "k1": float(p["k1"]),
        "k2": float(p["k2"]),
        "s02": float(p["s02"]),
        "de0": float(p["de0"]),
        "a_by_T": a_by_T,
        "msrds_by_T": msrds_by_T,
        "rfactor_opt": fit["rfactor_opt"],
        "rfactor_eval": float(np.mean(list(rf_by_T.values()))),
        "rfactor_eval_by_T": rf_by_T,
        "loss_history": fit["loss_history"],
        "optimizer": fit["optimizer"],
        "temperatures": temps,
        "r_grid": evs[temps[0]]["r_grid"],
        "chir_pred_eval_by_T": {t: evs[t]["chir_pred_eval"] for t in temps},
        "chir_target_by_T": {t: evs[t]["chir_target"] for t in temps},
    }
    if cfg.fit_transverse:
        out["k1_perp"] = float(p["k1_perp"])
    if cfg.fit_anharmonic:
        out["anharmonic_g3"] = float(p["anharmonic_g3"])

    if cfg.compute_uq:
        resids = {t: objs[t].residual_fn() for t in temps}

        def residual(pv):
            q = params.from_vector(pv)
            parts = []
            for t in temps:
                pos = _sample_harmonic(q, a_of_T(q, t), t, eps_bank, topology, quantum, mass_amu)
                chi = k2chi_to_chi(
                    _forward_chunked(forward_fn, pos, z, mask, cfg.grad_chunk_size), k_grid
                )
                parts.append(resids[t](chi, q["s02"], q["de0"]))
            return jnp.concatenate(parts)

        n_idp = len(temps) * nyquist_nidp(w.kmin, w.kmax, w.rmin, w.rmax)
        sigma2 = float(np.mean([_noise_sigma2(chis[t], k_grid, w, objs[t]) for t in temps]))
        chi2 = float(
            sum(_chi2_from_rfactor(rf_by_T[t], n_idp / len(temps), sigma2, objs[t]) for t in temps)
        )
        ref = msrds_by_T[temps[0]]
        out["uq"] = _uq_report(
            residual, params.vector(p), params.names, n_idp, sigma2, chi2, fit["u"],
            params.lo, params.hi, ref, fit["rfactor_opt"], out["rfactor_eval"],
        )
        out["n_idp"], out["bic"], out["aic"] = n_idp, out["uq"]["bic"], out["uq"]["aic"]
    return out


# ---------------------------------------------------------------------------
# General ASE crystals / nanoparticles
# ---------------------------------------------------------------------------


def optimize_crystal(
    forward_fn: ForwardFn,
    chi_target,
    k_grid,
    topology: CrystalSpringTopology,
    init_scale: float = 1.0,
    init_k_par=(2.0, 0.4),
    fit_nuisance: bool = False,
    init_s02: float = 1.0,
    init_de0: float = 0.0,
    cfg: InverseConfig | None = None,
) -> dict:
    """Fit a lattice scale and per-shell central spring constants of a general crystal / cluster.

    ``init_k_par`` is a scalar or a sequence; its length (clipped to ``topology.n_shells``) sets
    the number of springs fitted (outer shells carry no springs). Variables: ``scale / 0.05``
    in ``(0.85, 1.15)``, ``log k_par[i]`` in ``(log 0.01, log 25)``, and optionally
    ``log s02, de0/2``. Atomic masses come from the topology. Reports ``bic`` / ``aic`` with
    ``chi2 = n_idp * R / noise_rel2`` (relative noise floored at 1e-4).
    """
    cfg = cfg or InverseConfig()
    w = cfg.window
    dtype = _dtype()
    k_grid = jnp.asarray(k_grid, dtype=dtype)
    chi_target = jnp.asarray(chi_target, dtype=dtype)
    z, mask = topology.atomic_numbers, topology.node_mask
    T = cfg.temperature_K

    k0 = np.atleast_1d(np.asarray(init_k_par, dtype=np.float64))
    n_fit = max(1, min(len(k0), topology.n_shells))
    k0 = k0[:n_fit]

    obj = _Objective(chi_target, k_grid, w, cfg.kweights)

    names = ["scale"] + [f"k_par_{i + 1}" for i in range(n_fit)]
    lo = [_CRYSTAL_SCALE_BOUNDS[0] / CRYSTAL_SCALE_STEP] + [_CRYSTAL_LOGK_BOUNDS[0]] * n_fit
    hi = [_CRYSTAL_SCALE_BOUNDS[1] / CRYSTAL_SCALE_STEP] + [_CRYSTAL_LOGK_BOUNDS[1]] * n_fit
    u0 = [init_scale / CRYSTAL_SCALE_STEP] + [math.log(k) for k in k0]
    if fit_nuisance:
        names += ["s02", "de0"]
        lo += [_LOGS02_BOUNDS[0], _DE0_BOUNDS[0] / DE0_SCALE]
        hi += [_LOGS02_BOUNDS[1], _DE0_BOUNDS[1] / DE0_SCALE]
        u0 += [math.log(max(init_s02, 1e-6)), init_de0 / DE0_SCALE]
    lo, hi = np.array(lo), np.array(hi)
    u0 = np.clip(np.array(u0, dtype=np.float64), lo, hi)

    def physical(u):
        scale = u[0] * CRYSTAL_SCALE_STEP
        k_par = jnp.exp(u[1 : 1 + n_fit])
        if fit_nuisance:
            return scale, k_par, jnp.exp(u[1 + n_fit]), u[2 + n_fit] * DE0_SCALE
        return scale, k_par, float(init_s02), float(init_de0)

    def sample(scale, k_par, eps):
        return sample_crystal_clusters(scale, k_par, eps, topology, temperature_K=T,
                                       quantum=cfg.quantum)

    def make_loss(rmin, rmax):
        def loss_fn(u, eps):
            scale, k_par, s02, de0 = physical(u)
            pos = sample(scale, k_par, eps)
            chi = k2chi_to_chi(
                _forward_chunked(forward_fn, pos, z, mask, cfg.grad_chunk_size), k_grid
            )
            return obj(chi, s02, de0, rmin, rmax)

        return loss_fn

    starts = [u0.copy()]
    for s in range(1, max(cfg.n_starts, 1)):
        sa, _, kf, sd = _START_PATTERNS[(s - 1) % len(_START_PATTERNS)]
        u = u0.copy()
        u[0] += sa * 0.02 / CRYSTAL_SCALE_STEP
        u[1 : 1 + n_fit] += math.log(kf)
        if fit_nuisance:
            u[2 + n_fit] += sd * 3.0 / DE0_SCALE
        starts.append(np.clip(u, lo, hi))

    eps_bank = _opt_bank(topology, cfg)
    freeze_outer = tuple(range(2, 1 + n_fit)) if n_fit > 1 else ()
    fit = _fit_staged(
        make_loss, starts, lo, hi, cfg, eps_bank, stage1_freeze_idx=freeze_outer
    )

    u = jnp.asarray(fit["u"], dtype=dtype)
    scale, k_par, s02, de0 = physical(u)
    eps_eval = _eval_bank(topology, cfg)
    ev = _evaluate_fresh(
        forward_fn, sample(scale, k_par, eps_eval), z, mask, k_grid, w, obj, s02, de0
    )
    msrds = compute_crystal_msrds(topology, k_par, temperature_K=T, quantum=cfg.quantum)
    msrds = {int(m): float(v) for m, v in msrds.items()}

    n_params = len(names)
    n_idp = nyquist_nidp(w.kmin, w.kmax, w.rmin, w.rmax)
    sigma2 = _noise_sigma2(chi_target, k_grid, w, obj)
    chi2 = _chi2_from_rfactor(ev["rfactor_eval"], n_idp, sigma2, obj)
    ic = information_criteria(chi2, n_params, n_idp)

    out = {
        "scale": float(scale),
        "k_par": [float(k) for k in np.asarray(k_par)],
        "s02": float(s02),
        "de0": float(de0),
        "msrds": msrds,
        "rfactor_opt": fit["rfactor_opt"],
        "bic": ic["bic"],
        "aic": ic["aic"],
        "chi2": ic["chi2"],
        "n_params": n_params,
        "n_idp": float(n_idp),
        "loss_history": fit["loss_history"],
        "optimizer": fit["optimizer"],
        **ev,
    }
    if cfg.n_starts > 1:
        out["start_rfactors"] = fit["start_rfactors"]

    if cfg.compute_uq:
        resid = obj.residual_fn()

        def residual(pv):
            s02_, de0_ = (pv[1 + n_fit], pv[2 + n_fit]) if fit_nuisance else (s02, de0)
            pos = sample(pv[0], pv[1 : 1 + n_fit], eps_bank)
            chi = k2chi_to_chi(
                _forward_chunked(forward_fn, pos, z, mask, cfg.grad_chunk_size), k_grid
            )
            return resid(chi, s02_, de0_)

        p_phys = np.concatenate(
            [[float(scale)], np.asarray(k_par)] + ([[float(s02), float(de0)]] if fit_nuisance else [])
        )
        out["uq"] = _uq_report(
            residual, p_phys, names, n_idp, sigma2, chi2, fit["u"], lo, hi, msrds,
            fit["rfactor_opt"], ev["rfactor_eval"],
        )
    return out


def screen_candidate_structures(
    forward_fn: ForwardFn,
    chi_target,
    k_grid,
    candidates: dict[str, CrystalSpringTopology],
    init_scale: float = 1.0,
    init_k_par=(2.0, 0.4),
    fit_nuisance: bool = False,
    init_s02: float = 1.0,
    init_de0: float = 0.0,
    cfg: InverseConfig | None = None,
) -> list[dict]:
    """Fit every candidate structure and rank by BIC (ascending, best first)."""
    k0 = np.atleast_1d(np.asarray(init_k_par, dtype=np.float64))
    results = []
    for name, topo in candidates.items():
        res = optimize_crystal(
            forward_fn, chi_target, k_grid, topo, init_scale=init_scale,
            init_k_par=tuple(k0[: topo.n_shells]), fit_nuisance=fit_nuisance,
            init_s02=init_s02, init_de0=init_de0, cfg=cfg,
        )
        res["name"] = name
        results.append(res)
    return sorted(results, key=lambda r: r["bic"])


# ---------------------------------------------------------------------------
# Differentiable local-structure refinement (RMC with an energy prior)
# ---------------------------------------------------------------------------


def optimize_cluster_rmc(
    forward_fn: ForwardFn,
    chi_target,
    k_grid,
    pos_init,
    atomic_numbers,
    node_mask,
    energy_fn: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
    lambda_phys: float = 1.0,
    cfg: InverseConfig | None = None,
) -> dict:
    """Refine the scatterer positions of one absorber-centred cluster against ``chi_target``.

    Loss = R-factor + ``lambda_phys / (kB T) * energy_fn(pos)``. The absorber (node 0) is held at
    the origin and padded nodes (``~node_mask``) stay exactly zero; ``pos_init`` is translated so
    node 0 sits at the origin.
    """
    cfg = cfg or InverseConfig()
    w = cfg.window
    dtype = _dtype()
    k_grid = jnp.asarray(k_grid, dtype=dtype)
    chi_target = jnp.asarray(chi_target, dtype=dtype)
    z = jnp.asarray(atomic_numbers)
    mask = jnp.asarray(node_mask, dtype=bool)
    pos0 = jnp.asarray(pos_init, dtype=dtype)
    pos0 = (pos0 - pos0[0:1]) * mask[:, None]
    n_free = pos0.shape[0] - 1
    free = mask[1:, None].astype(dtype)

    obj = _Objective(chi_target, k_grid, w, cfg.kweights)
    beta = lambda_phys / (KB_EV_PER_K * cfg.temperature_K)

    def to_pos(u):
        return jnp.concatenate([jnp.zeros((1, 3), dtype), u.reshape(n_free, 3) * free], axis=0)

    def rfactor_of(pos):
        chi = k2chi_to_chi(
            _forward_chunked(forward_fn, pos[None], z, mask, cfg.grad_chunk_size), k_grid
        )
        return obj(chi)

    def loss_fn(u, _eps):
        pos = to_pos(u)
        loss = rfactor_of(pos)
        if energy_fn is not None:
            loss = loss + beta * energy_fn(pos)
        return loss

    vg = jax.jit(jax.value_and_grad(loss_fn))
    u0 = np.asarray(pos0[1:], dtype=np.float64).reshape(-1)
    inf = np.full_like(u0, np.inf)
    out = _minimize(vg, u0, -inf, inf, cfg, jnp.zeros((1,), dtype))

    pos = to_pos(jnp.asarray(out["u"], dtype=dtype))
    return {
        "pos": np.asarray(pos),
        "rfactor": float(rfactor_of(pos)),
        "energy": float(energy_fn(pos)) if energy_fn is not None else 0.0,
        "loss_history": out["loss_history"],
        "optimizer": out["optimizer"],
    }


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------


def _model_forward(model) -> ForwardFn:
    return lambda pb, z, m: ensemble_predict_k2chi(model, pb, z, m)


def run_einstein_smoke(
    checkpoint_path: str | Path,
    a_true: float = 3.61,
    sigma_true: float = 0.075,
    init_a: float = 3.70,
    init_sigma: float = 0.14,
    cfg: InverseConfig | None = None,
) -> dict:
    """Self-consistent plumbing check: recover a known Einstein ``(a, sigma)`` through the trained GNN."""
    cfg = cfg or InverseConfig()
    model, _ = load_model(checkpoint_path)
    fwd = _model_forward(model)
    k_grid = make_k_grid()
    topo = build_einstein_topology()
    eps = make_eps_bank(topo, cfg.n_eval_samples, cfg.eval_seed + 1)
    pos = sample_einstein_clusters(a_true, sigma_true, eps, topo)
    k2chi = _eval_ensemble_in_chunks(fwd, pos, topo.atomic_numbers, topo.node_mask)
    chi_target = k2chi_to_chi(k2chi, k_grid)
    res = optimize_einstein(fwd, chi_target, k_grid, topo, init_a, init_sigma, cfg)
    res["truth"] = {"a": a_true, "sigma_atom": sigma_true}
    return res


def _predict_direct_ensemble(
    model, pos: np.ndarray, atomic_numbers: np.ndarray, node_mask: np.ndarray, chunk_size: int = 64
) -> jnp.ndarray:
    """Mean predicted k^2 chi(k) across individual MD test snapshots with per-snapshot masks."""
    dtype = _dtype()
    n = len(pos)
    pred_fn = jax.jit(jax.vmap(model))
    total = None
    for s in range(0, n, chunk_size):
        sl = slice(s, s + chunk_size)
        part = pred_fn(
            jnp.asarray(pos[sl], dtype=dtype),
            jnp.asarray(atomic_numbers[sl]),
            jnp.asarray(node_mask[sl]),
        )
        part_sum = jnp.sum(part, axis=0)
        total = part_sum if total is None else total + part_sum
    return total / n


def _warn_cutoff_mismatch(model, r_cluster: float) -> None:
    if model.config.r_cut_abs > r_cluster + 1e-9:
        warnings.warn(
            f"checkpoint has r_cut_abs={model.config.r_cut_abs} > r_cluster={r_cluster}; "
            "atoms crossing r_cluster have non-zero cutoff weight (discontinuous boundary).",
            UserWarning,
        )


def _case_a_single_source(
    model,
    fwd: ForwardFn,
    k_grid,
    topo,
    test: dict,
    src: dict,
    sid: int,
    init_a: float,
    init_k1: float,
    init_k2: float,
    cfg: InverseConfig,
    split_mode: str = "random",
    fit_nuisance: bool = False,
) -> dict:
    rows = test["source_id"] == sid
    if not rows.any():
        raise ValueError(f"source {sid} has no rows in the held-out test split")
    chi_target = np.mean(test["chi_k"][rows], axis=0)
    test_frames = np.unique(test["frame_id"][rows])
    if split_mode == "block" and len(test_frames) < 15:
        warnings.warn(
            f"source {sid}: block split has only {len(test_frames)} contiguous test frames; "
            "short MD blocks can be strongly time-correlated.",
            UserWarning,
        )
    site_ids = np.unique(test["site_id"][rows])
    site_to_atom = src.get("site_to_atom")
    if site_to_atom is None or isinstance(site_to_atom, str):  # "identity" / None
        absorbers = [int(s) for s in site_ids]
    else:
        absorbers = sorted({int(site_to_atom[int(s)]) for s in site_ids})

    gt_kwargs = {
        "extxyz_path": src["extxyz"],
        "frame_slice": src["frame_slice"],
        "frame_indices": test_frames,
    }
    gt_abs = compute_md_ground_truth(absorber_indices=absorbers, **gt_kwargs)
    ground_truth = {
        "test_frames": [int(f) for f in test_frames],
        "absorber_indices": absorbers,
        "absorbers_0_9": gt_abs,  # legacy key: ground truth for this source's absorbers
        "absorbers": gt_abs,
        "all_atoms": compute_md_ground_truth(**gt_kwargs),
    }

    dtype = _dtype()
    k_grid_j = jnp.asarray(k_grid, dtype=dtype)
    chi_target_j = jnp.asarray(chi_target, dtype=dtype)
    obj = _Objective(chi_target_j, k_grid_j, cfg.window, cfg.kweights)
    direct_k2chi = _predict_direct_ensemble(
        model, test["pos"][rows], test["atomic_numbers"][rows], test["node_mask"][rows]
    )
    direct_chi = k2chi_to_chi(direct_k2chi, k_grid_j)
    gnn_direct_rf = float(obj(direct_chi))
    _, direct_chir = exafs_fft(direct_chi, k_grid_j, **_fft_kwargs(cfg.window))
    gnn_direct_rf_kw2 = float(
        r_space_rfactor(
            direct_chir, obj.chir_target, obj.r_grid,
            rmin=cfg.window.rmin, rmax=cfg.window.rmax,
        )
    )

    nuis = {"init_s02": 0.9, "init_de0": 1.0} if fit_nuisance else {}
    res = optimize_harmonic(
        fwd, chi_target, k_grid, topo,
        init_a=init_a, init_k1=init_k1, init_k2=init_k2, fit_nuisance=fit_nuisance, cfg=cfg,
        **nuis,
    )
    res["ground_truth"] = ground_truth
    res["source_index"] = int(sid)
    res["gnn_direct_rfactor"] = gnn_direct_rf
    res["gnn_direct_rfactor_kw2"] = gnn_direct_rf_kw2
    fit_stats = res.get("fitted_shell_stats", {})
    errors = {
        "da": res["a"] - gt_abs["a"],
        "sigma2_1_rel_err": (res["msrds"][1] - gt_abs["sigma2_1"]) / gt_abs["sigma2_1"],
        "sigma2_2_rel_err": (res["msrds"][2] - gt_abs["sigma2_2"]) / gt_abs["sigma2_2"],
    }
    if "c3_1" in fit_stats and "c3_1" in gt_abs:
        errors["dc3_1"] = fit_stats["c3_1"] - gt_abs["c3_1"]
    if "c3_2" in fit_stats and "c3_2" in gt_abs:
        errors["dc3_2"] = fit_stats["c3_2"] - gt_abs["c3_2"]
    res["errors"] = errors
    return res


def run_test_case_a(
    checkpoint_path: str | Path,
    n_cells: int = 3,
    init_a: float = 3.71,
    init_k1: float = 4.0,
    init_k2: float = 0.5,
    cfg: InverseConfig | None = None,
    sources=None,
    source_index: int | None = None,
    temperature_K: float | None = None,
    fit_nuisance: bool = False,
) -> dict:
    """Recover (a, k1, k2) from the ensemble-averaged held-out MD spectrum and compare with MD.

    ``fit_nuisance=True`` also fits ``S0^2`` and ``dE0`` (the FEFF target has exactly ``S0^2 = 1``,
    ``dE0 = 0``, starting from 0.9 / 1 eV), mirroring the free nuisance parameters of case B.

    Each source is fitted against the mean spectrum of its own held-out rows, with absorber
    atoms for the MD ground truth inferred from ``site_to_atom`` (or the test-split ``site_id``s
    for identity mapping). A single source (or an explicit ``source_index``) returns the flat
    result; several sources return ``{"per_source": {index: result}, "source_indices": [...]}``.
    The temperature is ``temperature_K`` if given, else the source's, else ``cfg.temperature_K``.
    """
    cfg = cfg or InverseConfig(window=FFTWindowConfig(rmin=1.0, rmax=4.8))
    model, metadata = load_model(checkpoint_path)
    train_cfg = metadata.get("train_config", {})
    if not sources:
        raise ValueError("run_test_case_a requires `sources` (dataset YAML entries)")
    sources = list(sources)
    src_dicts = [
        dataclasses.asdict(s if isinstance(s, DatasetSourceConfig) else DatasetSourceConfig(**s))
        for s in sources
    ]

    r_cluster = float(train_cfg.get("r_cluster", model.config.r_cut_abs))
    max_nodes = int(train_cfg.get("max_nodes", 96))
    _warn_cutoff_mismatch(model, r_cluster)
    dataset = build_cluster_dataset(
        load_dataset_records(src_dicts), r_cluster=r_cluster, max_nodes=max_nodes
    )
    ht_raw = train_cfg.get("holdout_temperatures", "")
    if isinstance(ht_raw, str):
        holdout_temps = [float(x) for x in ht_raw.split(",") if x.strip()] or None
    elif isinstance(ht_raw, (list, tuple)) and ht_raw:
        holdout_temps = [float(x) for x in ht_raw]
    else:
        holdout_temps = None
    split_mode = train_cfg.get("split_mode", "random")
    _, _, test = split_by_frame(
        dataset,
        train_frac=train_cfg.get("train_frac", 0.8),
        val_frac=train_cfg.get("val_frac", 0.1),
        seed=train_cfg.get("split_seed", 42),
        split_mode=split_mode,
        holdout_temperatures=holdout_temps,
    )
    k_grid = make_k_grid()
    fwd = _model_forward(model)
    topo = build_fcc_harmonic_topology(
        n_cells=n_cells, r_cluster_ref=r_cluster, max_nodes=max_nodes
    )

    if source_index is not None:
        if not 0 <= source_index < len(src_dicts):
            raise ValueError(f"source_index {source_index} out of range for {len(src_dicts)} sources")
        sids = [int(source_index)]
    else:
        sids = list(range(len(src_dicts)))

    results = {}
    for sid in sids:
        src = src_dicts[sid]
        t_src = temperature_K if temperature_K is not None else src.get("temperature_K")
        cfg_s = cfg if t_src is None else dataclasses.replace(cfg, temperature_K=float(t_src))
        try:
            results[sid] = _case_a_single_source(
                model, fwd, k_grid, topo, test, src, sid, init_a, init_k1, init_k2, cfg_s,
                split_mode=split_mode, fit_nuisance=fit_nuisance,
            )
        except ValueError as exc:
            if len(sids) == 1:
                raise
            warnings.warn(f"skipping source {sid}: {exc}")
    if len(sids) == 1:
        return results[sids[0]]
    return {"per_source": results, "source_indices": list(results)}


def _carry_over_springs(cfg: InverseConfig, ext: dict) -> dict:
    """``InverseConfig`` overrides fixing ``k2 / k1`` (and ``k1_perp / k1``) to an extended-window fit.

    Both are unidentifiable on the 1st-shell window. A negative ``k2 / k1`` is kept when
    ``allow_negative_k2`` is set (otherwise clipped to 0.01), and ``k1_perp / k1`` is carried over
    whenever it was fitted.
    """
    k1 = max(ext["k1"], 1e-6)
    k2_lo = _K2_SIGNED_RATIO_BOUNDS[0] if cfg.allow_negative_k2 else 0.01
    out = {"fix_k2_ratio": float(np.clip(ext["k2"] / k1, k2_lo, 0.50))}
    if cfg.fit_transverse and cfg.fix_k1_perp_ratio is None and "k1_perp" in ext:
        out["fix_k1_perp_ratio"] = float(np.clip(ext["k1_perp"] / k1, *_K1PERP_RATIO_BOUNDS))
    return out


def _warn_window_vs_data(w: FFTWindowConfig, k_data_max: float) -> None:
    """Warn when the k-window taper reaches beyond the measured k range (zero-padded region)."""
    k_hi = w.kmax + 0.5 * w.dk
    if k_hi > k_data_max + 1e-9:
        warnings.warn(
            f"k-window reaches k={k_hi:g} (kmax + dk/2) but the data end at k={k_data_max:g}: "
            "the tail is zero-padded and weighted most strongly at high k-weight; consider a "
            "smaller kmax or dk",
            UserWarning,
            stacklevel=3,
        )


def load_reference_fits(path: str | Path | None = None) -> dict:
    """Reference MD-ensemble fits of the experimental spectrum.

    Read from the ``analysis_summary.json`` at ``path``; with no path (or an unreadable file)
    the built-in constants (``REFERENCE_FITS_BUILTIN``) are returned instead.
    """
    if path is None:
        return REFERENCE_FITS_BUILTIN
    try:
        path = Path(path)
        with open(path) as fh:
            summary = json.load(fh)
        out = {}
        for fit in ("fit_a", "fit_b"):
            out[fit] = {}
            for win in ("default", "extended"):
                entry = summary[fit][win]
                p = entry["params"]
                row = {
                    "s02": p["s02"]["value"],
                    "de0": (p.get("e0_shift") or p["e0"])["value"],
                    "rfactor": entry["rfactor_r"] if "rfactor_r" in entry else entry["rfactor"],
                }
                if "alpha" in p:
                    row["alpha"] = p["alpha"]["value"]
                out[fit][win] = row
        return out
    except (OSError, KeyError, TypeError, ValueError):
        return REFERENCE_FITS_BUILTIN


def run_test_case_b(
    checkpoint_path: str | Path,
    exp_path: str | Path,
    n_cells: int = 3,
    init_a: float = 3.61,
    init_k1: float = 1.8,
    init_k2: float = 0.2,
    init_s02: float = 0.80,
    init_de0: float = 1.0,
    cfg: InverseConfig | None = None,
    fix_k2_on_default: bool = True,
    reference_path: str | Path | None = None,
) -> dict:
    """Fit the experimental Cu spectrum on the extended [1, 4.8] A and default [1, 3] A windows.

    Because the 2nd coordination shell lies outside [1, 3] A, ``fix_k2_on_default=True`` (the
    default) runs the extended window first and fixes ``k2 / k1`` on the default window to the
    extended-window ratio (clipped to ``[0.01, 0.50]``), avoiding the unidentifiable ``(k1, k2)``
    ridge and bound-hitting ``sigma2_1 >= sigma2_2`` artefacts.
    """
    cfg = cfg or InverseConfig()
    model, metadata = load_model(checkpoint_path)
    train_cfg = metadata.get("train_config", {})
    r_cluster = float(train_cfg.get("r_cluster", model.config.r_cut_abs))
    max_nodes = int(train_cfg.get("max_nodes", 96))
    _warn_cutoff_mismatch(model, r_cluster)
    fwd = _model_forward(model)
    exp_path = Path(exp_path)
    k_grid = make_k_grid()
    k_exp, _ = load_experimental_spectrum(exp_path)
    _warn_window_vs_data(cfg.window, float(k_exp[-1]))
    _, chi_target = load_experimental_spectrum(exp_path, np.asarray(k_grid, dtype=np.float64))
    topo = build_fcc_harmonic_topology(
        n_cells=n_cells, r_cluster_ref=r_cluster, max_nodes=max_nodes
    )

    out: dict = {}
    ext_cfg = dataclasses.replace(
        cfg, window=dataclasses.replace(cfg.window, rmin=1.0, rmax=4.8)
    )
    out["extended"] = optimize_harmonic(
        fwd, chi_target, k_grid, topo,
        init_a=init_a, init_k1=init_k1, init_k2=init_k2,
        fit_nuisance=True, init_s02=init_s02, init_de0=init_de0, cfg=ext_cfg,
    )

    def_overrides: dict = {"window": dataclasses.replace(cfg.window, rmin=1.0, rmax=3.0)}
    if fix_k2_on_default and cfg.fix_k2_ratio is None:
        def_overrides.update(_carry_over_springs(cfg, out["extended"]))
    def_cfg = dataclasses.replace(cfg, **def_overrides)
    out["default"] = optimize_harmonic(
        fwd, chi_target, k_grid, topo,
        init_a=init_a, init_k1=init_k1, init_k2=init_k2,
        fit_nuisance=True, init_s02=init_s02, init_de0=init_de0, cfg=def_cfg,
    )
    out["reference"] = load_reference_fits(reference_path)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.ndarray, jnp.ndarray)):
        return _to_jsonable(np.asarray(obj).tolist())
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, complex):
        return [obj.real, obj.imag]
    return obj


def _brief(res: dict) -> dict:
    heavy = {"chi_pred_eval", "r_grid", "chir_pred_eval", "chir_target", "loss_history",
             "chir_pred_eval_by_T", "chir_target_by_T", "cov_matrix"}
    return {k: (_brief(v) if isinstance(v, dict) else v) for k, v in res.items() if k not in heavy}


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True, help="GNN checkpoint (.eqx)")
    p.add_argument("--case", choices=["einstein", "a", "b", "all"], default="all")
    p.add_argument("--n-cells", type=int, default=3)
    p.add_argument("--optimizer", choices=["adam", "lbfgs"], default="lbfgs")
    p.add_argument("--n-samples", type=int, default=256, help="noise draws in the optimisation bank")
    p.add_argument("--n-eval-samples", type=int, default=1024,
                   help="independent draws for the reported rfactor_eval")
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--lr", type=float, default=2e-2)
    p.add_argument("--resample-each-step", action="store_true")
    p.add_argument("--exp-path", default=None,
                   help="experimental k-chi .dat file (required for case b / all)")
    p.add_argument("--reference-json", default=None,
                   help="analysis_summary.json with reference fits for case B "
                        "(default: built-in constants)")
    p.add_argument("--sources-yaml", default=None,
                   help="dataset YAML (top-level 'datasets' list); required for case a / all")
    p.add_argument("--temperature-K", type=float, default=None)
    p.add_argument("--quantum", action="store_true", help="Bose-Einstein (zero-point) covariance")
    p.add_argument("--whitened-crn", action=argparse.BooleanOptionalAction, default=True,
                   help="antithetic whitened CRN banks (default on; requires an even n-samples)")
    p.add_argument("--qmc", action="store_true", help="scrambled Sobol/LHS whitened CRN banks")
    p.add_argument("--multi-kweight", action="store_true", help="average R-factor over k-weights 1, 2, 3")
    p.add_argument("--two-stage", action="store_true", help="fit 1st-shell window before the full window")
    p.add_argument("--n-starts", type=int, default=1, help="deterministic multi-start count")
    p.add_argument("--enforce-k2-le-k1", action="store_true",
                   help="constrain k2 / k1 <= 0.60 so sigma2_1 < sigma2_2 holds")
    p.add_argument("--allow-negative-k2", action="store_true",
                   help="allow dynamically-stable signed k2 / k1 in [-0.22, 0.60]")
    p.add_argument("--free-k2-on-default", action="store_true",
                   help="keep k2 free on Case B's 1st-shell [1, 3] A window (unidentifiable)")
    p.add_argument("--fix-k2-ratio", type=float, default=None,
                   help="hold k2 / k1 fixed on every window (e.g. the MLIP phonon ratio); "
                        "overrides the case-b carry-over from the extended window")
    p.add_argument("--fix-k1-perp-ratio", type=float, default=None,
                   help="hold k1_perp / k1 fixed (signed; e.g. the MLIP phonon ratio)")
    p.add_argument("--kmin", type=float, default=None, help="FFT window start [1/A] (default 3)")
    p.add_argument("--kmax", type=float, default=None,
                   help="FFT window end [1/A] (default 18; the taper reaches kmax + dk / 2)")
    p.add_argument("--dk", type=float, default=None, help="FFT window taper width [1/A] (default 4)")
    p.add_argument("--compute-uq", action="store_true", help="Gauss-Newton uncertainties and diagnostics")
    p.add_argument("--fit-anharmonic", action="store_true")
    p.add_argument("--fit-transverse", action="store_true")
    p.add_argument("--s02-prior", type=float, nargs=2, metavar=("MEAN", "SIGMA"), default=None,
                   help="Gaussian prior on S0^2 when it is fitted (cases a with "
                        "--case-a-fit-nuisance, and b)")
    p.add_argument("--g3-prior", type=float, nargs=2, metavar=("MEAN", "SIGMA"), default=None,
                   help="Gaussian prior on the anharmonic g3 [1/A] (with --fit-anharmonic)")
    p.add_argument("--k1-prior", type=float, nargs=2, metavar=("MEAN", "SIGMA"), default=None,
                   help="Gaussian prior on the 1st-shell force constant k1 [eV/A^2], e.g. from "
                        "skills/exafs-inverse/scripts/phonon_prior.py")
    p.add_argument("--k2-prior", type=float, nargs=2, metavar=("MEAN", "SIGMA"), default=None,
                   help="Gaussian prior on the 2nd-shell force constant k2 [eV/A^2]; inactive where k2 / k1 is "
                        "fixed (--fix-k2-ratio, or case b's default window without --free-k2-on-default)")
    p.add_argument("--prior-scale", type=float, default=5e-3,
                   help="R-factor cost of a 1-sigma deviation from a prior mean")
    p.add_argument("--case-a-fit-nuisance", action="store_true",
                   help="also fit S0^2 and dE0 in case A (truth: S0^2=1, dE0=0)")
    p.add_argument("--x64", action="store_true", help="enable float64")
    p.add_argument("--output-json", default=None)
    args = p.parse_args(argv)
    if args.case in ("a", "all") and not args.sources_yaml:
        p.error("--sources-yaml is required for --case a / all")
    if args.case in ("b", "all") and not args.exp_path:
        p.error("--exp-path is required for --case b / all")

    if args.x64:
        jax.config.update("jax_enable_x64", True)

    def mk_cfg(rmax: float) -> InverseConfig:
        extra = {} if args.temperature_K is None else {"temperature_K": args.temperature_K}
        win = {k: v for k, v in (("kmin", args.kmin), ("kmax", args.kmax), ("dk", args.dk)) if v is not None}
        return InverseConfig(
            n_samples=args.n_samples,
            n_eval_samples=args.n_eval_samples,
            resample_each_step=args.resample_each_step,
            optimizer=args.optimizer,
            num_steps=args.steps,
            lr=args.lr,
            window=FFTWindowConfig(rmax=rmax, **win),
            whitened_crn=args.whitened_crn,
            qmc=args.qmc,
            kweights=(1.0, 2.0, 3.0) if args.multi_kweight else None,
            compute_uq=args.compute_uq,
            two_stage=args.two_stage,
            n_starts=args.n_starts,
            enforce_k2_le_k1=args.enforce_k2_le_k1,
            allow_negative_k2=args.allow_negative_k2,
            fix_k2_ratio=args.fix_k2_ratio,
            fix_k1_perp_ratio=args.fix_k1_perp_ratio,
            quantum=args.quantum,
            fit_anharmonic=args.fit_anharmonic,
            fit_transverse=args.fit_transverse,
            s02_prior=None if args.s02_prior is None else tuple(args.s02_prior),
            g3_prior=None if args.g3_prior is None else tuple(args.g3_prior),
            k1_prior=None if args.k1_prior is None else tuple(args.k1_prior),
            k2_prior=None if args.k2_prior is None else tuple(args.k2_prior),
            prior_scale=args.prior_scale,
            **extra,
        )

    results: dict = {}
    if args.case in ("einstein", "all"):
        results["einstein"] = run_einstein_smoke(args.checkpoint, cfg=mk_cfg(3.0))
    if args.case in ("a", "all"):
        sources = load_sources_from_yaml(args.sources_yaml)
        results["case_a"] = run_test_case_a(
            args.checkpoint, args.n_cells, cfg=mk_cfg(4.8), sources=sources,
            temperature_K=args.temperature_K, fit_nuisance=args.case_a_fit_nuisance,
        )
    if args.case in ("b", "all"):
        results["case_b"] = run_test_case_b(
            args.checkpoint, args.exp_path, args.n_cells, cfg=mk_cfg(3.0),
            fix_k2_on_default=not args.free_k2_on_default,
            reference_path=args.reference_json,
        )

    summary = {name: _brief(res) for name, res in results.items()}
    print(json.dumps(_to_jsonable(summary), indent=2))
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w") as fh:
            json.dump(_to_jsonable(results), fh, indent=2)
    return results


if __name__ == "__main__":
    main()
