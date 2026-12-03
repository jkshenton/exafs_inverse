"""Tests for exafs_inverse.fft."""

from __future__ import annotations

import contextlib
import os

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exafs_inverse.fft import (
    K2_PER_EV,
    chi_to_k2chi,
    combined_exafs_loss,
    exafs_fft,
    hanning_window,
    k2chi_to_chi,
    k_space_mse,
    make_k_grid,
    make_r_grid,
    r_space_mse,
    r_space_rfactor,
    shift_and_scale_chi,
)

RESULTS_H5 = os.path.join(
    os.environ.get("EXAFS_TEST_DATA_DIR", "/nonexistent"), "pipeline_output", "results.h5"
)

needs_h5 = pytest.mark.skipif(not os.path.exists(RESULTS_H5), reason="results.h5 not found")


def _x64():
    if hasattr(jax, "enable_x64"):
        return jax.enable_x64(True)
    from jax.experimental import enable_x64

    return enable_x64()


@pytest.fixture
def x64():
    with _x64():
        yield


@pytest.fixture(scope="module")
def ref():
    with h5py.File(RESULTS_H5, "r") as f:
        g = f["aggregates/overall_average"]
        return {
            key: np.asarray(g[key][()], dtype=np.float64)
            for key in ("k", "chi", "r", "chir_re", "chir_im", "chir_mag")
        }


def _synthetic_chi(k):
    k = jnp.asarray(k)
    chi = jnp.zeros_like(k)
    for R, amp, phi in [(2.55, 1.0, 0.3), (3.6, 0.4, -0.5), (4.4, 0.3, 1.1)]:
        chi = chi + amp * jnp.sin(2 * k * R + phi) / (k * R**2) * jnp.exp(-0.01 * k**2)
    return chi


# --------------------------------------------------------------------------- grids


def test_grids():
    k = make_k_grid()
    assert k.shape == (400,)
    np.testing.assert_allclose(float(k[0]), 0.05, rtol=1e-6)
    np.testing.assert_allclose(float(k[-1]), 20.0, rtol=1e-6)
    r = make_r_grid()
    assert r.shape == (326,)
    np.testing.assert_allclose(float(r[1]), np.pi / (0.05 * 2048), rtol=1e-6)


def test_k2chi_roundtrip():
    k = make_k_grid()
    chi = _synthetic_chi(k)
    np.testing.assert_allclose(
        np.asarray(k2chi_to_chi(chi_to_k2chi(chi, k), k)), np.asarray(chi), rtol=1e-5, atol=1e-7
    )


# --------------------------------------------------------------------------- window


def test_hanning_window_shape():
    k = jnp.linspace(0.0, 20.0, 2001)
    w = np.asarray(hanning_window(k, 3.0, 18.0, 4.0))
    kk = np.asarray(k)
    assert np.all(w[kk < 1.0 - 1e-6] == 0.0)
    assert np.all(w[(kk > 5.0) & (kk < 16.0)] == 1.0)
    np.testing.assert_allclose(w[np.argmin(abs(kk - 3.0))], 0.5, atol=1e-5)
    np.testing.assert_allclose(w[np.argmin(abs(kk - 18.0))], 0.5, atol=1e-5)
    np.testing.assert_allclose(w[np.argmin(abs(kk - 1.0))], 0.0, atol=1e-5)
    np.testing.assert_allclose(w[np.argmin(abs(kk - 20.0))], 0.0, atol=1e-5)
    assert np.all((w >= 0) & (w <= 1))


def test_hanning_window_boxcar():
    k = jnp.linspace(0.0, 20.0, 401)
    w = np.asarray(hanning_window(k, 3.0, 12.0, 0.0))
    assert np.all(np.isfinite(w))
    kk = np.asarray(k)
    interior = (kk > 3.001) & (kk < 11.999)
    assert np.all(w[interior] == 1.0)
    assert np.all(w[kk < 2.999] == 0.0)
    assert np.all(w[kk > 12.001] == 0.0)
    g = jax.grad(lambda kmin: jnp.sum(hanning_window(k, kmin, 12.0, 0.0)))(3.0)
    assert np.isfinite(float(g))


# --------------------------------------------------------------------------- results.h5 agreement


@needs_h5
def test_matches_results_h5_float32(ref):
    k = jnp.asarray(ref["k"], dtype=jnp.float32)
    chi = jnp.asarray(ref["chi"], dtype=jnp.float32)
    r_grid, chir = exafs_fft(chi, k)
    assert chir.shape == (326,)
    assert chir.dtype == jnp.complex64

    np.testing.assert_allclose(np.asarray(r_grid), ref["r"], atol=1e-5)
    np.testing.assert_allclose(np.asarray(make_r_grid()), ref["r"], atol=1e-5)

    mag = np.abs(np.asarray(chir))
    assert int(np.argmax(mag)) == 73
    np.testing.assert_allclose(ref["r"][np.argmax(mag)], 2.24, atol=0.01)
    assert np.corrcoef(mag, ref["chir_mag"])[0, 1] > 0.9999

    # sign and magnitude of both real and imaginary parts, float32 accuracy
    tol = 1e-4 * ref["chir_mag"].max()
    assert np.max(np.abs(np.asarray(chir.real) - ref["chir_re"])) < tol
    assert np.max(np.abs(np.asarray(chir.imag) - ref["chir_im"])) < tol
    np.testing.assert_allclose(float(chir.real[73]), ref["chir_re"][73], atol=tol)
    np.testing.assert_allclose(float(chir.imag[73]), ref["chir_im"][73], atol=tol)


@needs_h5
def test_matches_results_h5_float64(ref, x64):
    k = jnp.asarray(ref["k"])
    chi = jnp.asarray(ref["chi"])
    assert chi.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(make_k_grid()), ref["k"], atol=1e-12)
    r_grid, chir = exafs_fft(chi, k)
    np.testing.assert_allclose(np.asarray(r_grid), ref["r"], atol=1e-9)
    np.testing.assert_allclose(np.asarray(make_r_grid()), ref["r"], atol=1e-9)
    np.testing.assert_allclose(np.asarray(chir.real), ref["chir_re"], atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(np.asarray(chir.imag), ref["chir_im"], atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(np.abs(np.asarray(chir)), ref["chir_mag"], atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(float(chir.real[73]), -4.586939, atol=1e-5)
    np.testing.assert_allclose(float(chir.imag[73]), -2.577226, atol=1e-5)


# --------------------------------------------------------------------------- shift / scale


def test_identity_shift_scale(x64):
    k = make_k_grid()
    chi = _synthetic_chi(k)
    out = shift_and_scale_chi(chi, k, 1.0, 0.0)
    np.testing.assert_allclose(np.asarray(out), np.asarray(chi), atol=1e-12)
    # traced s02/de0 (non-shortcut path) must agree with the defaults
    _, a = exafs_fft(chi, k)
    _, b = exafs_fft(chi, k, s02=jnp.asarray(1.0), de0=jnp.asarray(0.0))
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-10)


def test_s02_scales_linearly(x64):
    k = make_k_grid()
    chi = _synthetic_chi(k)
    _, a = exafs_fft(chi, k)
    _, b = exafs_fft(chi, k, s02=0.7)
    np.testing.assert_allclose(np.asarray(b), 0.7 * np.asarray(a), atol=1e-10)


def test_de0_shift_semantics(x64):
    k = make_k_grid()
    chi = _synthetic_chi(k)
    de0 = 3.0
    out = np.asarray(shift_and_scale_chi(chi, k, 1.0, de0))
    kk = np.asarray(k)
    kp = np.sqrt(np.maximum(kk**2 - K2_PER_EV * de0, 0.0))
    expected = np.interp(kp, kk, np.asarray(chi), left=0.0, right=0.0)
    expected[kk**2 - K2_PER_EV * de0 <= 1e-12] = 0.0
    np.testing.assert_allclose(out, expected, atol=1e-12)


# --------------------------------------------------------------------------- gradients


def _setup_rfactor():
    k = make_k_grid()
    chi_true = _synthetic_chi(k)
    r_grid, chir_true = exafs_fft(chi_true, k, s02=0.8, de0=2.0)
    chi_pred = chi_true * (1.0 + 0.1 * jnp.cos(0.7 * k))
    return k, chi_pred, r_grid, chir_true


def _rfactor(chi, k, r_grid, chir_true, s02, de0):
    _, chir = exafs_fft(chi, k, s02=s02, de0=de0)
    return r_space_rfactor(chir, chir_true, r_grid, 1.0, 3.0)


@pytest.mark.parametrize("de0", [1.0, 3.5, -4.0, 10.0, -10.0])
def test_grad_de0_vs_finite_difference(x64, de0):
    k, chi, r_grid, chir_true = _setup_rfactor()

    def f(d):
        return _rfactor(chi, k, r_grid, chir_true, 0.9, d)

    g = float(jax.grad(f)(de0))
    eps = 1e-5
    fd = (float(f(de0 + eps)) - float(f(de0 - eps))) / (2 * eps)
    assert np.isfinite(g)
    np.testing.assert_allclose(g, fd, rtol=1e-3, atol=1e-7)


@pytest.mark.parametrize("s02", [0.5, 0.9, 1.3])
def test_grad_s02_vs_finite_difference(x64, s02):
    k, chi, r_grid, chir_true = _setup_rfactor()

    def f(s):
        return _rfactor(chi, k, r_grid, chir_true, s, 1.5)

    g = float(jax.grad(f)(s02))
    eps = 1e-6
    fd = (float(f(s02 + eps)) - float(f(s02 - eps))) / (2 * eps)
    np.testing.assert_allclose(g, fd, rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize("s02,de0", [(1.0, 0.0), (0.9, 1.0), (0.9, -3.0)])
def test_grad_chi_vs_finite_difference(x64, s02, de0):
    k, chi, r_grid, chir_true = _setup_rfactor()

    def f(c):
        return _rfactor(c, k, r_grid, chir_true, s02, de0)

    g = jax.grad(f)(chi)
    assert g.shape == chi.shape
    assert bool(jnp.all(jnp.isfinite(g)))
    v = jax.random.normal(jax.random.PRNGKey(0), chi.shape, dtype=chi.dtype)
    eps = 1e-6
    fd = (float(f(chi + eps * v)) - float(f(chi - eps * v))) / (2 * eps)
    np.testing.assert_allclose(float(jnp.vdot(g, v)), fd, rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_no_nan_grads_when_k2_minus_de0_hits_zero(dtype):
    ctx = _x64() if dtype == jnp.float64 else contextlib.nullcontext()
    with ctx:
        k = make_k_grid().astype(dtype)
        chi = _synthetic_chi(k).astype(dtype)
        chir_true = exafs_fft(chi, k, s02=0.8, de0=1.0)[1]
        r_grid = make_r_grid().astype(dtype)

        def f(c, s, d):
            _, chir = exafs_fft(c, k, s02=s, de0=d)
            return r_space_rfactor(chir, chir_true, r_grid, 1.0, 3.0)

        de0s = [
            float(k[0] ** 2 / K2_PER_EV),
            float(k[10] ** 2 / K2_PER_EV),
            float(k[-1] ** 2 / K2_PER_EV),
            0.0,
            1e3,
            -1e3,
        ]
        s = jnp.asarray(0.9, dtype)
        for de0 in de0s:
            d = jnp.asarray(de0, dtype)
            gc, gs, gd = jax.grad(f, argnums=(0, 1, 2))(chi, s, d)
            assert bool(jnp.all(jnp.isfinite(gc))), de0
            assert np.isfinite(float(gs)), de0
            assert np.isfinite(float(gd)), de0
            assert np.isfinite(float(f(chi, s, d))), de0
            gshift = jax.grad(lambda dd: jnp.sum(shift_and_scale_chi(chi, k, 1.0, dd)))(d)
            assert np.isfinite(float(gshift)), de0


# --------------------------------------------------------------------------- batching / jit


def test_batched_exafs_fft_matches_loop_and_jit():
    k = make_k_grid()
    base = _synthetic_chi(k)
    chi = jnp.stack([base, 0.5 * base, base * jnp.cos(0.3 * k)])
    r_grid, chir = exafs_fft(chi, k)
    assert r_grid.shape == (326,)
    assert chir.shape == (3, 326)
    for i in range(3):
        _, ci = exafs_fft(chi[i], k)
        np.testing.assert_allclose(np.asarray(chir[i]), np.asarray(ci), atol=1e-4, rtol=1e-3)

    _, chir_s = exafs_fft(chi, k, s02=0.9, de0=2.0)
    assert chir_s.shape == (3, 326)
    for i in range(3):
        _, ci = exafs_fft(chi[i], k, s02=0.9, de0=2.0)
        np.testing.assert_allclose(np.asarray(chir_s[i]), np.asarray(ci), atol=1e-4, rtol=1e-3)

    _, chir2 = exafs_fft(chi.reshape(3, 1, 400), k)
    assert chir2.shape == (3, 1, 326)

    jitted = jax.jit(lambda c, s, d: exafs_fft(c, k, s02=s, de0=d)[1])
    np.testing.assert_allclose(
        np.asarray(jitted(chi, 0.9, 2.0)), np.asarray(chir_s), atol=1e-4, rtol=1e-3
    )

    vm = jax.vmap(lambda c: exafs_fft(c, k)[1])(chi)
    np.testing.assert_allclose(np.asarray(vm), np.asarray(chir), atol=1e-4, rtol=1e-3)


def test_combined_loss_shapes_and_jit():
    k = make_k_grid()
    base = _synthetic_chi(k)
    k2_true = chi_to_k2chi(base, k)
    k2_pred = chi_to_k2chi(base * 1.1, k)

    single = combined_exafs_loss(k2_pred, k2_true, k)
    assert single.shape == ()
    assert float(single) > 0.0
    assert float(combined_exafs_loss(k2_true, k2_true, k)) == pytest.approx(0.0, abs=1e-8)

    batch_pred = jnp.stack([k2_pred, k2_true * 0.9, k2_true * 1.2])
    batch_true = jnp.stack([k2_true] * 3)
    batched = combined_exafs_loss(batch_pred, batch_true, k)
    assert batched.shape == ()
    per = [float(combined_exafs_loss(batch_pred[i], batch_true[i], k)) for i in range(3)]
    np.testing.assert_allclose(float(batched), np.mean(per), rtol=1e-3)

    def loss(p, t):
        return combined_exafs_loss(p, t, k, lambda_r=2.0, rmax=5.0)

    np.testing.assert_allclose(
        float(jax.jit(loss)(batch_pred, batch_true)),
        float(loss(batch_pred, batch_true)),
        rtol=1e-4,
    )

    g = jax.jit(jax.grad(lambda p: combined_exafs_loss(p, batch_true, k)))(batch_pred)
    assert g.shape == batch_pred.shape
    assert bool(jnp.all(jnp.isfinite(g)))


def test_mse_and_rfactor_values():
    k = make_k_grid()
    chi = _synthetic_chi(k)
    r_grid, a = exafs_fft(chi, k)
    _, b = exafs_fft(1.2 * chi, k)

    assert float(r_space_rfactor(a, a, r_grid)) == pytest.approx(0.0, abs=1e-12)
    # b - a = 0.2 a, so R = 0.2^2
    np.testing.assert_allclose(float(r_space_rfactor(b, a, r_grid, 1.0, 3.0)), 0.04, rtol=1e-3)

    r = np.asarray(r_grid)
    m = (r >= 1.0) & (r <= 6.0)
    d = np.asarray(b) - np.asarray(a)
    expected = np.mean(d.real[m] ** 2 + d.imag[m] ** 2)
    np.testing.assert_allclose(float(r_space_mse(b, a, r_grid, 1.0, 6.0)), expected, rtol=1e-3)

    kk = np.asarray(k)
    km = (kk >= 3.0) & (kk <= 18.0)
    p, t = chi_to_k2chi(1.2 * chi, k), chi_to_k2chi(chi, k)
    expected_k = np.mean((np.asarray(p) - np.asarray(t))[km] ** 2)
    np.testing.assert_allclose(float(k_space_mse(p, t, k)), expected_k, rtol=1e-3)


# --------------------------------------------------------------------------- multi-kweight R-factor


def test_multi_kweight_rfactor_value_and_grad(x64):
    from exafs_inverse.fft import multi_kweight_rfactor

    kweights = (1.0, 2.0, 3.0)
    k = make_k_grid()
    chi_true = _synthetic_chi(k)
    chi_pred = chi_true * (1.0 + 0.1 * jnp.cos(0.7 * k))

    assert float(multi_kweight_rfactor(chi_true, chi_true, k)) == pytest.approx(0.0, abs=1e-10)

    kw = {"kmin": 3.0, "kmax": 18.0, "dk": 4.0, "rmin": 1.0, "rmax": 3.0, "s02": 0.9, "de0": 1.5}
    expected = []
    for w in kweights:
        r_grid, t = exafs_fft(chi_true, k, kmin=3.0, kmax=18.0, dk=4.0, kweight=w)
        _, p = exafs_fft(chi_pred, k, kmin=3.0, kmax=18.0, dk=4.0, kweight=w, s02=0.9, de0=1.5)
        expected.append(float(r_space_rfactor(p, t, r_grid, 1.0, 3.0)))
    got = float(multi_kweight_rfactor(chi_pred, chi_true, k, kweights=kweights, **kw))
    np.testing.assert_allclose(got, np.mean(expected), rtol=1e-10)

    def f(c, s, d):
        return multi_kweight_rfactor(c, chi_true, k, kweights=kweights, **{**kw, "s02": s, "de0": d})

    s0, d0 = 0.9, 1.5
    gc, gs, gd = jax.grad(f, argnums=(0, 1, 2))(chi_pred, s0, d0)
    assert bool(jnp.all(jnp.isfinite(gc)))
    assert np.isfinite(float(gs)) and np.isfinite(float(gd))

    v = jax.random.normal(jax.random.PRNGKey(1), chi_pred.shape, dtype=chi_pred.dtype)
    eps = 1e-6
    fd_c = (float(f(chi_pred + eps * v, s0, d0)) - float(f(chi_pred - eps * v, s0, d0))) / (2 * eps)
    np.testing.assert_allclose(float(jnp.vdot(gc, v)), fd_c, rtol=1e-4, atol=1e-8)

    fd_s = (float(f(chi_pred, s0 + eps, d0)) - float(f(chi_pred, s0 - eps, d0))) / (2 * eps)
    np.testing.assert_allclose(float(gs), fd_s, rtol=1e-4, atol=1e-8)

    eps_d = 1e-5
    fd_d = (float(f(chi_pred, s0, d0 + eps_d)) - float(f(chi_pred, s0, d0 - eps_d))) / (2 * eps_d)
    np.testing.assert_allclose(float(gd), fd_d, rtol=1e-3, atol=1e-7)


# --------------------------------------------------------------------------- normalised / kmin-MSE loss


def test_combined_exafs_loss_normalize_by_energy_and_kmin_mse(x64):
    k = make_k_grid()
    base = _synthetic_chi(k)
    k2_true = chi_to_k2chi(base, k)
    k2_pred = chi_to_k2chi(base * 1.1, k)

    l_norm = float(combined_exafs_loss(k2_pred, k2_true, k, normalize_by_energy=True, kmin_mse=1.0))
    l_norm_scaled = float(
        combined_exafs_loss(
            0.25 * k2_pred, 0.25 * k2_true, k, normalize_by_energy=True, kmin_mse=1.0
        )
    )
    np.testing.assert_allclose(l_norm_scaled, l_norm, rtol=1e-4)

    l_raw = float(combined_exafs_loss(k2_pred, k2_true, k, normalize_by_energy=False, kmin_mse=1.0))
    l_raw_scaled = float(
        combined_exafs_loss(
            0.25 * k2_pred, 0.25 * k2_true, k, normalize_by_energy=False, kmin_mse=1.0
        )
    )
    np.testing.assert_allclose(l_raw_scaled, l_raw / 16.0, rtol=1e-4)

    kk = np.asarray(k)
    band = (kk > 1.05) & (kk < 2.95)

    g1 = jax.grad(
        lambda p: combined_exafs_loss(p, k2_true, k, lambda_r=0.0, kmin_mse=1.0)
    )(k2_pred)
    g1 = np.asarray(g1)
    assert np.all(np.isfinite(g1))
    assert np.max(np.abs(g1[band])) > 0.0

    g3 = jax.grad(
        lambda p: combined_exafs_loss(p, k2_true, k, lambda_r=0.0, kmin_mse=3.0)
    )(k2_pred)
    np.testing.assert_allclose(np.asarray(g3)[band], 0.0, atol=1e-30)


# --------------------------------------------------------------------------- noise / information criteria


def test_estimate_r_noise_nidp_and_ic(x64):
    from exafs_inverse.fft import estimate_r_noise, information_criteria, nyquist_nidp

    assert nyquist_nidp(kmin=3.0, kmax=18.0, rmin=1.0, rmax=3.0) == pytest.approx(
        2.0 * 15.0 * 2.0 / np.pi + 1.0
    )

    k = make_k_grid()
    chi_clean = _synthetic_chi(k)
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 0.005, size=chi_clean.shape)
    chi_noisy = chi_clean + jnp.asarray(noise)

    est_clean = float(estimate_r_noise(chi_clean, k))
    est_noisy = float(estimate_r_noise(chi_noisy, k))
    assert np.isfinite(est_clean) and np.isfinite(est_noisy)
    assert est_clean >= 0.0
    assert est_noisy > 0.0
    assert est_noisy > 10.0 * est_clean

    ic = information_criteria(chi2=10.0, n_params=5, n_idp=20.0)
    assert {"aic", "bic", "chi2_red"} <= set(ic)
    assert ic["bic"] > ic["aic"]
    assert ic["chi2_red"] == pytest.approx(10.0 / 15.0)
