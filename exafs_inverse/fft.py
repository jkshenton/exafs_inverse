"""Differentiable k -> R EXAFS Fourier transform and spectral losses (pure JAX).

Conventions match Larch's ``xftf`` as stored in ``results.h5``: a k = 0 point
with chi(0) = 0 is prepended, the signal is weighted by ``k**kweight`` and a
Hanning window, zero-padded to ``nfft`` and transformed with
``exp(-i k r)`` sign convention, scaled by ``kstep / sqrt(pi)``.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

K2_PER_EV = 0.262468
DEFAULT_NFFT = 2048
DEFAULT_N_R = 326

_EPS_VAL = 1e-12


def make_k_grid(n: int = 400, kstep: float = 0.05) -> jnp.ndarray:
    """k = kstep, 2*kstep, ..., n*kstep."""
    return jnp.arange(1, n + 1) * kstep


def make_r_grid(
    n_r: int = DEFAULT_N_R, nfft: int = DEFAULT_NFFT, kstep: float = 0.05
) -> jnp.ndarray:
    """r_m = m * pi / (kstep * nfft), m = 0 .. n_r - 1."""
    return jnp.arange(n_r) * (math.pi / (kstep * nfft))


def k2chi_to_chi(k2chi: jnp.ndarray, k_grid: jnp.ndarray) -> jnp.ndarray:
    """Divide k^2 chi(k) by k^2 (k_grid must be > 0)."""
    return k2chi / k_grid**2


def chi_to_k2chi(chi: jnp.ndarray, k_grid: jnp.ndarray) -> jnp.ndarray:
    """Multiply chi(k) by k^2."""
    return chi * k_grid**2


def shift_and_scale_chi(
    chi: jnp.ndarray,
    k_grid: jnp.ndarray,
    s02: float | jnp.ndarray = 1.0,
    de0: float | jnp.ndarray = 0.0,
) -> jnp.ndarray:
    """Apply S0^2 scaling and dE0 energy shift to a 1D chi(k).

    chi_shifted(k) = s02 * chi(sqrt(k^2 - K2_PER_EV * de0)), zero where the
    argument is non-positive or outside the grid. Safe under reverse-mode AD.
    """
    val = k_grid**2 - K2_PER_EV * de0
    ok = val > _EPS_VAL
    safe_val = jnp.where(ok, val, 1.0)
    k_prime = jnp.where(ok, jnp.sqrt(safe_val), 0.0)
    interp = jnp.interp(k_prime, k_grid, chi, left=0.0, right=0.0)
    return jnp.where(ok, s02 * interp, 0.0)


def hanning_window(
    k: jnp.ndarray, kmin: float = 3.0, kmax: float = 18.0, dk: float = 4.0
) -> jnp.ndarray:
    """Larch Hanning window with sin^2 / cos^2 ramps of width dk centred on kmin / kmax.

    dk <= 0 gives a boxcar on [kmin, kmax].
    """
    dk_safe = jnp.where(dk > 0, dk, 1.0)
    half = jnp.maximum(dk, 0.0) / 2.0
    lo = kmin - half
    hi = kmax + half
    low_ramp = jnp.sin(0.5 * jnp.pi * (k - lo) / dk_safe) ** 2
    high_ramp = jnp.cos(0.5 * jnp.pi * (k - (kmax - half)) / dk_safe) ** 2
    up = jnp.where(k < lo, 0.0, jnp.where(k < kmin + half, low_ramp, 1.0))
    down = jnp.where(k > hi, 0.0, jnp.where(k > kmax - half, high_ramp, 1.0))
    return up * down


def exafs_fft(
    chi: jnp.ndarray,
    k_grid: jnp.ndarray,
    kmin: float = 3.0,
    kmax: float = 18.0,
    dk: float = 4.0,
    kweight: float = 2.0,
    nfft: int = DEFAULT_NFFT,
    n_r: int = DEFAULT_N_R,
    s02: float | jnp.ndarray = 1.0,
    de0: float | jnp.ndarray = 0.0,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Forward transform chi(k) -> complex chi(R); chi has shape (..., len(k_grid)).

    ``k_grid`` must be uniform and start at ``kstep`` (k = 0 is prepended).
    Returns ``(r_grid, chir)`` with chir of shape (..., n_r).
    """
    chi = jnp.asarray(chi)
    k_grid = jnp.asarray(k_grid)
    kstep = k_grid[0]

    identity = (
        isinstance(s02, (int, float))
        and isinstance(de0, (int, float))
        and s02 == 1.0
        and de0 == 0.0
    )
    if not identity:
        n = chi.shape[-1]
        flat = chi.reshape(-1, n)
        shift = jax.vmap(lambda c: shift_and_scale_chi(c, k_grid, s02, de0))
        chi = shift(flat).reshape(chi.shape)

    zero = jnp.zeros(chi.shape[:-1] + (1,), dtype=chi.dtype)
    chi_full = jnp.concatenate([zero, chi], axis=-1)
    k_full = jnp.concatenate([jnp.zeros(1, dtype=k_grid.dtype), k_grid])

    x = chi_full * (k_full**kweight) * hanning_window(k_full, kmin, kmax, dk)
    chir = jnp.fft.rfft(x, n=nfft, axis=-1)[..., :n_r] * (kstep / math.sqrt(math.pi))
    r_grid = jnp.arange(n_r) * (math.pi / (kstep * nfft))
    return r_grid, chir


def _abs2(z: jnp.ndarray) -> jnp.ndarray:
    return z.real**2 + z.imag**2


def r_space_rfactor(
    chir_pred: jnp.ndarray,
    chir_true: jnp.ndarray,
    r_grid: jnp.ndarray,
    rmin: float = 1.0,
    rmax: float = 3.0,
    eps: float = 1e-12,
) -> jnp.ndarray:
    """Complex R-factor sum|pred - true|^2 / (sum|true|^2 + eps) over [rmin, rmax].

    Reduces over the last axis (batched inputs give one value per batch element).
    """
    mask = (r_grid >= rmin) & (r_grid <= rmax)
    num = jnp.sum(jnp.where(mask, _abs2(chir_pred - chir_true), 0.0), axis=-1)
    den = jnp.sum(jnp.where(mask, _abs2(chir_true), 0.0), axis=-1)
    return num / (den + eps)


def r_space_mse(
    chir_pred: jnp.ndarray,
    chir_true: jnp.ndarray,
    r_grid: jnp.ndarray,
    rmin: float = 1.0,
    rmax: float = 6.0,
) -> jnp.ndarray:
    """Mean over masked R bins of (dRe)^2 + (dIm)^2; reduces over the last axis."""
    mask = (r_grid >= rmin) & (r_grid <= rmax)
    sq = jnp.where(mask, _abs2(chir_pred - chir_true), 0.0)
    return jnp.sum(sq, axis=-1) / jnp.maximum(jnp.sum(mask), 1)


def k_space_mse(
    k2chi_pred: jnp.ndarray,
    k2chi_true: jnp.ndarray,
    k_grid: jnp.ndarray,
    kmin: float = 3.0,
    kmax: float = 18.0,
) -> jnp.ndarray:
    """Mean squared error of k^2 chi(k) over [kmin, kmax]; reduces over the last axis."""
    mask = (k_grid >= kmin) & (k_grid <= kmax)
    sq = jnp.where(mask, (k2chi_pred - k2chi_true) ** 2, 0.0)
    return jnp.sum(sq, axis=-1) / jnp.maximum(jnp.sum(mask), 1)


def multi_kweight_rfactor(
    chi_pred: jnp.ndarray,
    chi_true: jnp.ndarray,
    k_grid: jnp.ndarray,
    kweights: tuple[float, ...] = (1.0, 2.0, 3.0),
    kmin: float = 3.0,
    kmax: float = 18.0,
    dk: float = 4.0,
    rmin: float = 1.0,
    rmax: float = 3.0,
    s02: float | jnp.ndarray = 1.0,
    de0: float | jnp.ndarray = 0.0,
    nfft: int = DEFAULT_NFFT,
    n_r: int = DEFAULT_N_R,
) -> jnp.ndarray:
    """Complex R-factor averaged over kweights; s02/de0 apply to chi_pred only."""
    rfactors = []
    for w in kweights:
        kw = {"kmin": kmin, "kmax": kmax, "dk": dk, "kweight": w, "nfft": nfft, "n_r": n_r}
        r_grid, chir_pred = exafs_fft(chi_pred, k_grid, s02=s02, de0=de0, **kw)
        _, chir_true = exafs_fft(chi_true, k_grid, **kw)
        rfactors.append(r_space_rfactor(chir_pred, chir_true, r_grid, rmin=rmin, rmax=rmax))
    return jnp.mean(jnp.stack(rfactors, axis=0), axis=0)


def combined_exafs_loss(
    k2chi_pred: jnp.ndarray,
    k2chi_true: jnp.ndarray,
    k_grid: jnp.ndarray,
    lambda_r: float = 1.0,
    kmin: float = 3.0,
    kmax: float = 18.0,
    dk: float = 4.0,
    kweight: float = 2.0,
    rmin: float = 1.0,
    rmax: float = 6.0,
    normalize_by_energy: bool = False,
    kmin_mse: float | None = None,
    eps: float = 1e-8,
) -> jnp.ndarray:
    """MSE_k + lambda_r * MSE_R, averaged over any leading batch axes (scalar)."""
    km_lo = kmin if kmin_mse is None else kmin_mse
    mse_k = k_space_mse(k2chi_pred, k2chi_true, k_grid, km_lo, kmax)
    kw = {"kmin": kmin, "kmax": kmax, "dk": dk, "kweight": kweight}
    r_grid, chir_pred = exafs_fft(k2chi_to_chi(k2chi_pred, k_grid), k_grid, **kw)
    _, chir_true = exafs_fft(k2chi_to_chi(k2chi_true, k_grid), k_grid, **kw)
    mse_r = r_space_mse(chir_pred, chir_true, r_grid, rmin, rmax)
    if normalize_by_energy:
        norm_k = k_space_mse(jnp.zeros_like(k2chi_true), k2chi_true, k_grid, km_lo, kmax)
        norm_r = r_space_mse(jnp.zeros_like(chir_true), chir_true, r_grid, rmin, rmax)
        mse_k = mse_k / (norm_k + eps)
        mse_r = mse_r / (norm_r + eps)
    return jnp.mean(mse_k + lambda_r * mse_r)


def nyquist_nidp(kmin: float, kmax: float, rmin: float, rmax: float) -> float:
    """Number of independent data points, 2 * dk * dR / pi + 1."""
    return 2.0 * (kmax - kmin) * (rmax - rmin) / math.pi + 1.0


def estimate_r_noise(
    chi: jnp.ndarray,
    k_grid: jnp.ndarray,
    kmin: float = 3.0,
    kmax: float = 18.0,
    dk: float = 4.0,
    kweight: float = 2.0,
    rmin_noise: float = 15.0,
    rmax_noise: float = 25.0,
    nfft: int = DEFAULT_NFFT,
) -> jnp.ndarray:
    """RMS of |chi(R)| over a high-R window, used as the noise level."""
    r_grid, chir = exafs_fft(
        chi, k_grid, kmin=kmin, kmax=kmax, dk=dk, kweight=kweight,
        nfft=nfft, n_r=nfft // 2 + 1,
    )
    mask = (r_grid >= rmin_noise) & (r_grid <= rmax_noise)
    mag2 = jnp.where(mask, _abs2(chir), 0.0)
    return jnp.sqrt(jnp.sum(mag2, axis=-1) / jnp.maximum(jnp.sum(mask), 1))


def information_criteria(chi2: float, n_params: int, n_idp: float) -> dict[str, float]:
    dof = max(float(n_idp) - float(n_params), 1e-9)
    return {
        "chi2": float(chi2),
        "chi2_red": float(chi2) / dof,
        "dof": dof,
        "n_idp": float(n_idp),
        "n_params": int(n_params),
        "aic": float(chi2) + 2.0 * float(n_params),
        "bic": float(chi2) + float(n_params) * math.log(max(float(n_idp), 1.0)),
    }
