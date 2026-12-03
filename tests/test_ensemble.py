import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exafs_inverse.ensemble import (
    KB_EV_PER_K,
    SHELL_COUNTS,
    SHELL_DISTANCES_UNIT,
    build_einstein_topology,
    build_fcc_harmonic_topology,
    build_hessian,
    compute_analytical_msrds,
    compute_sqrt_covariance,
    from_positive,
    sample_einstein_clusters,
    sample_harmonic_clusters,
    symmetric_pinv_sqrt,
    to_positive,
)

A_CU = 3.6115
K1, K2 = 1.8, 0.2
A_REF_FIXED = 3.5


@pytest.fixture(scope="module", autouse=True)
def x64():
    with jax.enable_x64(True):
        yield


@pytest.fixture(scope="module")
def topo(x64):
    return build_fcc_harmonic_topology(n_cells=3)


def test_positive_transforms_roundtrip():
    raw = jnp.array([-3.0, -0.5, 0.0, 2.0, 10.0])
    val = to_positive(raw)
    assert bool(jnp.all(val > 1e-4))
    np.testing.assert_allclose(from_positive(val), raw, atol=1e-9)
    np.testing.assert_allclose(to_positive(from_positive(0.0123)), 0.0123, rtol=1e-12)


def test_topology_structure(topo):
    assert topo.n_atoms == 108
    assert topo.H1_unit.shape == (324, 324)
    for m, (idx, u_hat) in topo.shell_pairs.items():
        assert len(idx) == SHELL_COUNTS[m]
        np.testing.assert_allclose(np.linalg.norm(u_hat, axis=1), 1.0, atol=1e-12)
        assert len(set(np.asarray(idx).tolist())) == len(idx)
    mask = np.asarray(topo.node_mask)
    offsets = np.asarray(topo.cluster_unit_offsets)
    n_valid = int(mask.sum())
    assert mask[:n_valid].all() and not mask[n_valid:].any()
    assert int(topo.cluster_atom_indices[0]) == 0
    np.testing.assert_allclose(offsets[0], 0.0)
    assert np.all(offsets[n_valid:] == 0.0)
    assert np.all(np.asarray(topo.atomic_numbers)[:n_valid] == 29)
    assert np.all(np.asarray(topo.atomic_numbers)[n_valid:] == 0)
    dist = np.linalg.norm(offsets[:n_valid], axis=1)
    assert np.all(np.diff(dist) >= -1e-9)
    assert n_valid <= topo.max_nodes
    for m, target in SHELL_DISTANCES_UNIT.items():
        assert np.sum(np.abs(dist - target) < 1e-6) == SHELL_COUNTS[m]


def test_hessian_symmetry_trace_and_zero_modes(topo):
    n = topo.n_atoms
    H1, H2 = np.asarray(topo.H1_unit), np.asarray(topo.H2_unit)
    np.testing.assert_allclose(H1, H1.T, atol=1e-14)
    np.testing.assert_allclose(H2, H2.T, atol=1e-14)
    np.testing.assert_allclose(np.trace(H1), 12 * n, rtol=1e-12)
    np.testing.assert_allclose(np.trace(H2), 6 * n, rtol=1e-12)

    H = np.asarray(build_hessian(topo, jnp.asarray(K1), jnp.asarray(K2)))
    np.testing.assert_array_equal(H, H.T)
    trans = np.tile(np.eye(3), (n, 1))
    np.testing.assert_allclose(H @ trans, 0.0, atol=1e-12)

    w = np.linalg.eigvalsh(H)
    assert np.all(np.abs(w[:3]) < 1e-7)
    assert np.all(w[3:] > 1e-3)


def test_sqrt_covariance_squares_to_pinv(topo):
    k1, k2 = jnp.asarray(K1), jnp.asarray(K2)
    H = np.asarray(build_hessian(topo, k1, k2))
    S = np.asarray(compute_sqrt_covariance(topo, k1, k2, 300.0))
    np.testing.assert_allclose(S, S.T, atol=1e-12)
    expected = KB_EV_PER_K * 300.0 * np.linalg.pinv(H, rcond=1e-9, hermitian=True)
    np.testing.assert_allclose(S @ S.T, expected, atol=1e-12, rtol=1e-8)


def test_analytical_msrd_correlated_motion(topo):
    msrd = compute_analytical_msrds(topo, jnp.asarray(K1), jnp.asarray(K2))
    s = {m: float(v) for m, v in msrd.items()}
    assert all(v > 0 for v in s.values())
    assert s[1] < s[2]
    assert 1e-3 < s[1] < 2e-2


def test_msrd_inverse_stiffness_homogeneity(topo):
    # sigma^2 ~ 1/k under k1, k2 -> c k1, c k2, so k1 d/dk1 + k2 d/dk2 = -sigma^2
    for m in (1, 2, 3, 4):
        f = lambda p, m=m: compute_analytical_msrds(topo, p[0], p[1])[m]
        p = jnp.array([K1, K2])
        g = jax.grad(f)(p)
        assert bool(jnp.all(jnp.isfinite(g)))
        np.testing.assert_allclose(p @ g, -f(p), rtol=1e-6)


def test_analytical_msrd_matches_monte_carlo(topo):
    n_s = 4000
    a, k1, k2 = jnp.asarray(A_CU), jnp.asarray(K1), jnp.asarray(K2)
    eps = jax.random.normal(jax.random.PRNGKey(0), (n_s, topo.n_atoms, 3))
    pos = np.asarray(sample_harmonic_clusters(a, k1, k2, eps, topo))
    assert pos.shape == (n_s, topo.max_nodes, 3)
    np.testing.assert_allclose(pos[:, 0], 0.0, atol=1e-12)
    assert np.all(pos[:, ~np.asarray(topo.node_mask)] == 0.0)

    msrd = compute_analytical_msrds(topo, k1, k2)
    offsets = np.asarray(topo.cluster_unit_offsets)
    dist = np.linalg.norm(offsets, axis=1)
    tol = {1: 0.08, 2: 0.08, 3: 0.10, 4: 0.10}
    for m, target in SHELL_DISTANCES_UNIT.items():
        sel = np.nonzero(np.abs(dist - target) < 1e-6)[0]
        u = offsets[sel] / dist[sel, None]
        delta = pos[:, sel, :] - A_CU * offsets[sel][None]
        proj = np.einsum("snd,nd->sn", delta, u)
        empirical = np.mean(proj**2)
        np.testing.assert_allclose(empirical, float(msrd[m]), rtol=tol[m])


def _fd_grad(f, p, rel=1e-6):
    p = np.asarray(p, dtype=float)
    g = np.zeros_like(p)
    for i in range(len(p)):
        h = rel * abs(p[i])
        up, dn = p.copy(), p.copy()
        up[i] += h
        dn[i] -= h
        g[i] = (float(f(jnp.asarray(up))) - float(f(jnp.asarray(dn)))) / (2 * h)
    return g


def test_grad_sample_harmonic_clusters_matches_finite_difference(topo):
    n_s = 6
    key_e, key_w = jax.random.split(jax.random.PRNGKey(1))
    eps = jax.random.normal(key_e, (n_s, topo.n_atoms, 3))
    W = jax.random.normal(key_w, (n_s, topo.max_nodes, 3))

    def loss(p):
        pos = sample_harmonic_clusters(p[0], p[1], p[2], eps, topo)
        ref = A_REF_FIXED * topo.cluster_unit_offsets[None] * topo.node_mask[None, :, None]
        return jnp.sum(W * (pos - ref) ** 2)

    p0 = jnp.array([A_CU, K1, K2])
    g = np.asarray(jax.grad(loss)(p0))
    assert np.all(np.isfinite(g)) and np.all(np.abs(g) > 0)
    np.testing.assert_allclose(g, _fd_grad(loss, p0), rtol=1e-4)


def test_grad_analytical_msrds_matches_finite_difference(topo):
    def loss(p):
        msrd = compute_analytical_msrds(topo, p[0], p[1])
        return sum(m * msrd[m] for m in (1, 2, 3, 4))

    p0 = jnp.array([K1, K2])
    g = np.asarray(jax.grad(loss)(p0))
    assert np.all(np.isfinite(g)) and np.all(np.abs(g) > 0)
    np.testing.assert_allclose(g, _fd_grad(loss, p0), rtol=1e-5)


def test_symmetric_pinv_sqrt_grad_degenerate_matrix():
    # exactly degenerate spectrum (3-fold) plus a zero mode with a fixed null vector
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    A = rng.normal(size=(6, 6))
    A = A + A.T
    ev = np.array([0.0, 2.0, 2.0, 2.0, 5.0, 5.0])
    H0 = (Q * ev) @ Q.T
    # perturbation direction that keeps Q[:, 0] in the null space
    P = np.eye(6) - np.outer(Q[:, 0], Q[:, 0])
    D = P @ A @ P
    W = rng.normal(size=(6, 6))

    def loss(t):
        return jnp.sum(W * symmetric_pinv_sqrt(H0 + t * D, 1e-8))

    g = float(jax.grad(loss)(0.0))
    h = 1e-6
    fd = (float(loss(h)) - float(loss(-h))) / (2 * h)
    assert np.isfinite(g)
    np.testing.assert_allclose(g, fd, rtol=1e-6)


def test_einstein_topology_and_sampler():
    top = build_einstein_topology()
    n_valid = top.n_valid
    assert 60 < n_valid <= 96
    base = np.asarray(top.base_unit_coords)
    mask = np.asarray(top.node_mask)
    np.testing.assert_allclose(base[0], 0.0)
    assert mask[:n_valid].all() and not mask[n_valid:].any()
    assert np.all(np.asarray(top.atomic_numbers)[:n_valid] == 29)
    assert np.all(np.asarray(top.atomic_numbers)[n_valid:] == 0)
    d = np.linalg.norm(base[1:13], axis=1)
    np.testing.assert_allclose(d, 1 / np.sqrt(2), atol=1e-9)

    n_s = 5
    key_e, key_w = jax.random.split(jax.random.PRNGKey(2))
    eps = jax.random.normal(key_e, (n_s, 96, 3))
    W = jax.random.normal(key_w, (n_s, 96, 3))
    a, sigma = jnp.asarray(A_CU), jnp.asarray(0.05)
    pos = np.asarray(sample_einstein_clusters(a, sigma, eps, top))
    assert pos.shape == (n_s, 96, 3)
    np.testing.assert_allclose(pos[:, 0], 0.0, atol=1e-14)
    assert np.all(pos[:, n_valid:] == 0.0)
    assert np.abs(pos[:, 1:n_valid]).max() > 0

    def loss(p):
        out = sample_einstein_clusters(p[0], p[1], eps, top)
        return jnp.sum(W * (out - 3.5 * top.base_unit_coords[None]) ** 2)

    p0 = jnp.array([A_CU, 0.05])
    g = np.asarray(jax.grad(loss)(p0))
    assert np.all(np.isfinite(g)) and np.all(np.abs(g) > 0)
    np.testing.assert_allclose(g, _fd_grad(loss, p0), rtol=1e-5)


# ---------------------------------------------------------------------------
# Quantum (zero-point) covariance
# ---------------------------------------------------------------------------

M_CU = 63.546
_HBAR_EV_S = 6.582119569e-16
_AMU_KG = 1.66053906660e-27
_EV_J = 1.602176634e-19


def _reference_covariance(H, temperature_K, mass_amu, quantum):
    """Mode-sum covariance (A^2) of a uniform-mass harmonic crystal; Hessian H in eV/A^2."""
    w, V = np.linalg.eigh(H)
    keep = w > 1e-8
    lam, Vk = w[keep], V[:, keep]
    kT = KB_EV_PER_K * temperature_K
    if not quantum:
        var = kT / lam
    else:
        omega = np.sqrt(lam * _EV_J / 1e-20 / (mass_amu * _AMU_KG))  # rad/s
        x = _HBAR_EV_S * omega / (2.0 * kT)
        var = 1e20 * (_HBAR_EV_S * _EV_J / (2.0 * mass_amu * _AMU_KG * omega)) / np.tanh(x)
    return (Vk * var) @ Vk.T


def test_quantum_covariance_limits_and_grad(topo):
    k1, k2 = jnp.asarray(K1), jnp.asarray(K2)
    kw_q = {"quantum": True, "mass_amu": M_CU}

    def s1(T, quantum):
        kw = kw_q if quantum else {}
        return float(compute_analytical_msrds(topo, k1, k2, temperature_K=T, **kw)[1])

    # low T: zero-point motion dominates the classical equipartition value
    s_q, s_c = s1(10.0, True), s1(10.0, False)
    assert s_q > s_c
    assert 0.001 < s_q < 0.01
    assert s_q > 5 * s_c

    # high T: quantum -> classical
    np.testing.assert_allclose(s1(2000.0, True), s1(2000.0, False), rtol=0.02)

    # quantum statistics always increase the variance, monotonically in T
    temps = [10.0, 50.0, 100.0, 300.0]
    qs = [s1(T, True) for T in temps]
    assert all(a < b for a, b in itertools.pairwise(qs))
    assert all(s1(T, True) > s1(T, False) for T in temps)

    # all shells and a heavier isotope: ZPM is smaller for a heavier atom
    msrd_q = compute_analytical_msrds(topo, k1, k2, temperature_K=10.0, **kw_q)
    assert all(float(v) > 0 for v in msrd_q.values())
    heavy = compute_analytical_msrds(topo, k1, k2, temperature_K=10.0, quantum=True, mass_amu=4 * M_CU)
    assert float(heavy[1]) < float(msrd_q[1])

    # differentiable and consistent with central finite differences
    def loss(p):
        return compute_analytical_msrds(topo, p[0], p[1], temperature_K=50.0, **kw_q)[1]

    p0 = jnp.array([K1, K2])
    g = np.asarray(jax.grad(loss)(p0))
    assert np.all(np.isfinite(g)) and np.all(np.abs(g) > 0)
    np.testing.assert_allclose(g, _fd_grad(loss, p0), rtol=1e-4)


@pytest.mark.parametrize("T", [10.0, 300.0])
def test_quantum_covariance_matches_mode_sum_reference(topo, T):
    k1, k2 = jnp.asarray(K1), jnp.asarray(K2)
    H = np.asarray(build_hessian(topo, k1, k2))
    S = np.asarray(compute_sqrt_covariance(topo, k1, k2, temperature_K=T, quantum=True, mass_amu=M_CU))
    ref = _reference_covariance(H, T, M_CU, quantum=True)
    np.testing.assert_allclose(S @ S.T, ref, rtol=1e-6, atol=1e-12)
    # classical default is unchanged
    S_c = np.asarray(compute_sqrt_covariance(topo, k1, k2, temperature_K=T, quantum=False))
    np.testing.assert_allclose(S_c @ S_c.T, _reference_covariance(H, T, M_CU, False), rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(S_c, np.asarray(compute_sqrt_covariance(topo, k1, k2, T)), atol=1e-14)


# ---------------------------------------------------------------------------
# Transverse springs and anharmonic bond-length warp
# ---------------------------------------------------------------------------


def _perp_hessian_unit(topo, shell):
    """Unit-stiffness transverse (I - u u^T) Hessian of every bond in ``shell`` of the supercell."""
    pos = np.asarray(topo.unit_positions)
    box = float(topo.n_cells)
    rel = pos[None, :, :] - pos[:, None, :]
    rel = rel - box * np.round(rel / box)
    dist = np.linalg.norm(rel, axis=-1)
    ii, jj = np.nonzero(np.triu(np.abs(dist - SHELL_DISTANCES_UNIT[shell]) < 1e-6, k=1))
    n = len(pos)
    H = np.zeros((3 * n, 3 * n))
    for i, j in zip(ii, jj):
        u = rel[i, j] / dist[i, j]
        B = np.eye(3) - np.outer(u, u)
        H[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] += B
        H[3 * j : 3 * j + 3, 3 * j : 3 * j + 3] += B
        H[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] -= B
        H[3 * j : 3 * j + 3, 3 * i : 3 * i + 3] -= B
    return H


def test_transverse_springs_and_anharmonic_warp(topo):
    from exafs_inverse.ensemble import make_whitened_eps_bank

    n = topo.n_atoms
    k1, k2 = jnp.asarray(K1), jnp.asarray(K2)
    kp1, kp2 = 0.2, 0.05

    # --- Hessian with transverse springs ---------------------------------------------------
    H = np.asarray(build_hessian(topo, k1, k2, k1_perp=kp1, k2_perp=kp2))
    np.testing.assert_allclose(H, H.T, atol=1e-13)
    ref = (
        K1 * np.asarray(topo.H1_unit)
        + K2 * np.asarray(topo.H2_unit)
        + kp1 * _perp_hessian_unit(topo, 1)
        + kp2 * _perp_hessian_unit(topo, 2)
    )
    np.testing.assert_allclose(H, ref, atol=1e-12)
    trans = np.tile(np.eye(3), (n, 1))
    np.testing.assert_allclose(H @ trans, 0.0, atol=1e-11)
    w = np.linalg.eigvalsh(H)
    assert np.all(np.abs(w[:3]) < 1e-7)  # exactly the 3 translations
    assert np.all(w[3:] > 1e-3)
    np.testing.assert_allclose(
        np.asarray(build_hessian(topo, k1, k2, k1_perp=0.0, k2_perp=0.0)),
        np.asarray(build_hessian(topo, k1, k2)),
        atol=1e-14,
    )

    # --- stiffer lattice -> smaller MSRDs, differentiable in the perpendicular constants ----
    soft = compute_analytical_msrds(topo, k1, k2)
    stiff = compute_analytical_msrds(topo, k1, k2, k1_perp=kp1, k2_perp=kp2)
    for m in (1, 2, 3, 4):
        assert float(stiff[m]) < float(soft[m])
    gp = jax.grad(lambda q: compute_analytical_msrds(topo, k1, k2, k1_perp=q[0], k2_perp=q[1])[1])(
        jnp.array([kp1, kp2])
    )
    assert bool(jnp.all(jnp.isfinite(gp))) and bool(jnp.all(gp < 0))

    # --- anharmonic warp: positive skew of first-shell bond lengths, mean preserved ---------
    offsets = np.asarray(topo.cluster_unit_offsets)
    assert np.allclose(np.linalg.norm(offsets[1:13], axis=1), SHELL_DISTANCES_UNIT[1])
    eps = make_whitened_eps_bank(n_samples=1024, n_atoms=n, seed=0)

    def first_shell(g3):
        pos = sample_harmonic_clusters(
            jnp.asarray(A_CU), k1, k2, eps, topo, temperature_K=300.0,
            k1_perp=0.1, anharmonic_g3=g3,
        )
        r = np.linalg.norm(np.asarray(pos)[:, 1:13], axis=-1)  # (samples, 12 bonds)
        dev = r - r.mean(axis=0)
        return r.mean(), np.mean(dev**3, axis=0).mean(), np.mean(dev**2, axis=0).mean()

    r0, c3_0, var_0 = first_shell(0.0)
    r1, c3_g, var_g = first_shell(0.5)
    assert abs(c3_0) < 1e-5
    assert c3_g > 5e-5
    assert c3_g > 10 * abs(c3_0)
    assert abs(r1 - r0) < 2e-3  # <r1> nearly unchanged by the warp
    np.testing.assert_allclose(var_g, var_0, rtol=0.1)  # width is not rescaled either
    assert abs(r0 - A_CU * SHELL_DISTANCES_UNIT[1]) < 0.03

    # --- gradients w.r.t. (a, k1, k2, k1_perp, g3) vs finite differences ---------------------
    n_s = 6
    key_e, key_w = jax.random.split(jax.random.PRNGKey(3))
    eps_g = jax.random.normal(key_e, (n_s, n, 3))
    W = jax.random.normal(key_w, (n_s, topo.max_nodes, 3))

    def loss(p):
        pos = sample_harmonic_clusters(
            p[0], p[1], p[2], eps_g, topo, temperature_K=300.0,
            k1_perp=p[3], anharmonic_g3=p[4],
        )
        refpos = A_REF_FIXED * topo.cluster_unit_offsets[None] * topo.node_mask[None, :, None]
        return jnp.sum(W * (pos - refpos) ** 2)

    p0 = jnp.array([A_CU, K1, K2, 0.1, 0.5])
    g = np.asarray(jax.grad(loss)(p0))
    assert np.all(np.isfinite(g)) and np.all(np.abs(g) > 0)
    np.testing.assert_allclose(g, _fd_grad(loss, p0), rtol=1e-3)


# ---------------------------------------------------------------------------
# Whitened antithetic common-random-number bank
# ---------------------------------------------------------------------------


def test_make_whitened_eps_bank(topo):
    from exafs_inverse.ensemble import make_whitened_eps_bank

    eps = make_whitened_eps_bank(n_samples=64, n_atoms=topo.n_atoms, seed=0)
    assert eps.shape == (64, topo.n_atoms, 3)
    e = np.asarray(eps)
    assert np.all(np.isfinite(e))
    np.testing.assert_allclose(e.mean(axis=0), 0.0, atol=1e-6)
    np.testing.assert_allclose(e.var(axis=0), 1.0, atol=1e-4)

    # antithetic: every draw is paired with its negative
    A = e.reshape(64, -1)
    ia = np.lexsort(A.T[::-1])
    ib = np.lexsort((-A).T[::-1])
    np.testing.assert_allclose(A[ia], -A[ib], atol=1e-12)

    # deterministic in the seed, different across seeds
    again = make_whitened_eps_bank(n_samples=64, n_atoms=topo.n_atoms, seed=0)
    other = make_whitened_eps_bank(n_samples=64, n_atoms=topo.n_atoms, seed=1)
    np.testing.assert_array_equal(e, np.asarray(again))
    assert np.abs(e - np.asarray(other)).max() > 0.1

    # it is a usable CRN bank: Monte-Carlo MSRD is close to the analytical one with few samples
    pos = np.asarray(sample_harmonic_clusters(jnp.asarray(A_CU), jnp.asarray(K1), jnp.asarray(K2), eps, topo))
    offsets = np.asarray(topo.cluster_unit_offsets)
    u = offsets[1:13] / np.linalg.norm(offsets[1:13], axis=1, keepdims=True)
    proj = np.einsum("snd,nd->sn", pos[:, 1:13] - A_CU * offsets[1:13][None], u)
    exact = float(compute_analytical_msrds(topo, jnp.asarray(K1), jnp.asarray(K2))[1])
    np.testing.assert_allclose(np.mean(proj**2), exact, rtol=0.25)


# ---------------------------------------------------------------------------
# General crystals (BCC, multi-element rocksalt, finite nanoparticle)
#
# Assumed API (planned in ensemble.py):
#   build_crystal_topology(atoms, n_cells=3, absorber_index=0, periodic=True) -> topology with
#       .n_atoms (supercell atoms), .max_nodes, .node_mask, .atomic_numbers (padded cluster,
#       node 0 = absorber, nodes ordered by reference distance), same as HarmonicFCCTopology.
#       Neighbour shells are groups of bond lengths within ~10 % of each other.
#   build_crystal_hessian(topo, k_par) -> (3 n_atoms, 3 n_atoms) central-spring Hessian;
#       ``k_par`` is a scalar (shell 1) or per-shell sequence / {shell: k} dict.
#   sample_crystal_clusters(scale, k_par, eps, topo, temperature_K=300.0, quantum=False,
#       mass_amu=None) -> (n_samples, max_nodes, 3); positions = scale * reference + dr.
#   compute_crystal_msrds(topo, k_par, temperature_K=300.0, quantum=False, mass_amu=None)
#       -> {shell: sigma^2}; ``mass_amu=None`` uses the masses of the ASE atoms.
# ---------------------------------------------------------------------------


def _eigs(H):
    return np.linalg.eigvalsh(np.asarray(H))


def test_general_crystal_topology_bcc_rocksalt_and_nanoparticle():
    from ase.build import bulk
    from ase.cluster import Icosahedron

    from exafs_inverse.ensemble import (
        build_crystal_hessian,
        build_crystal_topology,
        compute_crystal_msrds,
        make_whitened_eps_bank,
        sample_crystal_clusters,
    )

    # ---------------- BCC Fe ----------------
    bcc = bulk("Fe", "bcc", a=2.87, cubic=True)
    t_bcc = build_crystal_topology(bcc, n_cells=3, absorber_index=0, periodic=True)
    assert t_bcc.n_atoms == 2 * 27
    mask = np.asarray(t_bcc.node_mask)
    n_valid = int(mask.sum())
    assert mask[0] and mask[:n_valid].all() and not mask[n_valid:].any()
    z = np.asarray(t_bcc.atomic_numbers)
    assert np.all(z[:n_valid] == 26) and np.all(z[n_valid:] == 0)

    k_bcc = jnp.array([2.0, 1.0])  # NN-only central springs are unstable in BCC: need shell 2
    H = np.asarray(build_crystal_hessian(t_bcc, k_bcc))
    assert H.shape == (3 * t_bcc.n_atoms,) * 2
    np.testing.assert_allclose(H, H.T, atol=1e-12)
    np.testing.assert_allclose(H @ np.tile(np.eye(3), (t_bcc.n_atoms, 1)), 0.0, atol=1e-11)
    w = _eigs(H)
    assert np.all(np.abs(w[:3]) < 1e-7) and np.all(w[3:] > 1e-3)

    eps = make_whitened_eps_bank(n_samples=2048, n_atoms=t_bcc.n_atoms, seed=0)
    pos = np.asarray(sample_crystal_clusters(1.0, k_bcc, eps, t_bcc, temperature_K=300.0))
    assert pos.shape == (2048, t_bcc.max_nodes, 3)
    assert np.all(np.isfinite(pos))
    np.testing.assert_allclose(pos[:, 0], 0.0, atol=1e-12)
    assert np.all(pos[:, ~mask] == 0.0)
    r1 = np.linalg.norm(pos[:, 1:9], axis=-1)  # 8 nearest neighbours at sqrt(3) a / 2
    assert abs(r1.mean() - np.sqrt(3.0) * 2.87 / 2.0) < 0.03
    msrd = compute_crystal_msrds(t_bcc, k_bcc, temperature_K=300.0)
    assert {1, 2} <= set(msrd)
    assert 1e-3 < float(msrd[1]) < 3e-2 and 1e-3 < float(msrd[2]) < 3e-2
    np.testing.assert_allclose(np.mean((r1 - r1.mean(0)) ** 2), float(msrd[1]), rtol=0.1)
    pos_s = np.asarray(sample_crystal_clusters(1.02, k_bcc, eps, t_bcc, temperature_K=300.0))
    r1_s = np.linalg.norm(pos_s[:, 1:9], axis=-1)
    np.testing.assert_allclose(r1_s.mean() - r1.mean(), 0.02 * np.sqrt(3.0) * 2.87 / 2.0, atol=5e-3)

    # ---------------- rocksalt NaCl: two elements, two masses ----------------
    nacl = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    t_nacl = build_crystal_topology(nacl, n_cells=2, absorber_index=0)
    assert t_nacl.n_atoms == 8 * 8
    mask = np.asarray(t_nacl.node_mask)
    n_valid = int(mask.sum())
    z = np.asarray(t_nacl.atomic_numbers)
    assert z[0] == 11
    assert set(z[:n_valid].tolist()) == {11, 17}
    assert np.all(z[1:7] == 17)  # 6 Cl nearest neighbours of the Na absorber
    assert np.all(z[7:19] == 11)  # 12 Na second neighbours
    assert np.all(z[n_valid:] == 0)

    k_nacl = jnp.array([1.0, 0.3])
    assert _eigs(build_crystal_hessian(t_nacl, k_nacl))[:3].max() < 1e-7
    assert _eigs(build_crystal_hessian(t_nacl, k_nacl))[3] > 1e-3
    cls = compute_crystal_msrds(t_nacl, k_nacl, temperature_K=10.0, quantum=False)
    cls_u = compute_crystal_msrds(t_nacl, k_nacl, temperature_K=10.0, quantum=False, mass_amu=29.2)
    qnt = compute_crystal_msrds(t_nacl, k_nacl, temperature_K=10.0, quantum=True)
    qnt_u = compute_crystal_msrds(t_nacl, k_nacl, temperature_K=10.0, quantum=True, mass_amu=29.2)
    for m in (1, 2):
        # classical statistics are mass independent, quantum zero-point motion is not
        np.testing.assert_allclose(float(cls[m]), float(cls_u[m]), rtol=1e-8)
        assert float(qnt[m]) > 2 * float(cls[m])
    rel = max(abs(float(qnt[m]) - float(qnt_u[m])) / float(qnt_u[m]) for m in (1, 2))
    assert rel > 5e-3  # Na (22.99) and Cl (35.45) are treated with their own masses

    # ---------------- finite, non-periodic Cu icosahedron ----------------
    ico = Icosahedron("Cu", noshells=2)
    t_np = build_crystal_topology(ico, periodic=False)
    assert t_np.n_atoms == 13 and int(np.asarray(t_np.node_mask).sum()) == 13
    k_np = jnp.asarray(1.8)  # shell 1 groups the 12 radial (2.553 A) and 30 edge (2.684 A) bonds
    w = _eigs(build_crystal_hessian(t_np, k_np))
    assert w.shape == (39,)
    assert np.sum(np.abs(w) < 1e-7) == 6  # 3 translations + 3 rotations
    assert w[6] > 1e-2

    eps_np = make_whitened_eps_bank(n_samples=64, n_atoms=13, seed=0)
    pos_np = np.asarray(sample_crystal_clusters(1.0, k_np, eps_np, t_np, temperature_K=300.0))
    assert np.all(np.isfinite(pos_np))
    np.testing.assert_allclose(pos_np[:, 0], 0.0, atol=1e-12)
    msrd_np = compute_crystal_msrds(t_np, k_np, temperature_K=300.0)
    assert np.isfinite(float(msrd_np[1])) and 1e-3 < float(msrd_np[1]) < 3e-2

    key_e, key_w = jax.random.split(jax.random.PRNGKey(5))
    eps_g = jax.random.normal(key_e, (6, 13, 3))
    W = jax.random.normal(key_w, (6, t_np.max_nodes, 3))

    def loss(p):
        pos = sample_crystal_clusters(p[0], p[1], eps_g, t_np, temperature_K=300.0)
        return jnp.sum(W * pos**2)

    p0 = jnp.array([1.0, 1.8])
    g = np.asarray(jax.grad(loss)(p0))
    assert np.all(np.isfinite(g)) and np.all(np.abs(g) > 0)
    np.testing.assert_allclose(g, _fd_grad(loss, p0), rtol=1e-4)

    gm = jax.grad(lambda k: compute_crystal_msrds(t_np, k, temperature_K=300.0)[1])(k_np)
    assert bool(jnp.isfinite(gm)) and float(gm) < 0.0


# ---------------------------------------------------------------------------
# Reciprocal-space MSRDs and phonon DOS
# ---------------------------------------------------------------------------


def test_reciprocal_msrds_and_dos(topo):
    from ase.build import bulk

    from exafs_inverse.ensemble import compute_reciprocal_msrds_and_dos

    cu = bulk("Cu", "fcc", a=A_CU)
    k_par = {1: K1, 2: K2}
    res = compute_reciprocal_msrds_and_dos(
        cu, k_par, q_mesh=(6, 6, 6), temperature_K=300.0, quantum=False
    )
    assert "msrds" in res and "frequencies_mev" in res
    msrds = {int(m): float(v) for m, v in res["msrds"].items()}
    assert {1, 2} <= set(msrds)
    assert msrds[1] < msrds[2]

    # agrees with the real-space 3x3x3 supercell harmonic model
    sc = compute_analytical_msrds(topo, jnp.asarray(K1), jnp.asarray(K2), temperature_K=300.0)
    for m in (1, 2):
        np.testing.assert_allclose(msrds[m], float(sc[m]), rtol=0.1)

    freq = np.asarray(res["frequencies_mev"])
    assert freq.size > 0 and np.all(np.isfinite(freq))
    assert np.all(freq >= 0.0)
    assert 10.0 < freq.max() < 33.0  # Cu-like acoustic band edge ~31 meV for these springs

    # zero-point motion enlarges the MSRDs and matches the supercell quantum result
    resq = compute_reciprocal_msrds_and_dos(
        cu, k_par, q_mesh=(6, 6, 6), temperature_K=300.0, quantum=True
    )
    scq = compute_analytical_msrds(
        topo, jnp.asarray(K1), jnp.asarray(K2), temperature_K=300.0, quantum=True, mass_amu=M_CU
    )
    for m in (1, 2):
        assert float(resq["msrds"][m]) > msrds[m]
        np.testing.assert_allclose(float(resq["msrds"][m]), float(scq[m]), rtol=0.1)

    # differentiable w.r.t. the spring constants (classical: sigma^2 ~ 1/k => homogeneous of degree -1)
    def s1(p):
        out = compute_reciprocal_msrds_and_dos(
            cu, {1: p[0], 2: p[1]}, q_mesh=(6, 6, 6), temperature_K=300.0, quantum=False
        )
        return out["msrds"][1]

    p0 = jnp.array([K1, K2])
    g = jax.grad(s1)(p0)
    assert bool(jnp.all(jnp.isfinite(g))) and bool(jnp.all(g < 0))
    np.testing.assert_allclose(p0 @ g, -s1(p0), rtol=1e-6)


# ---------------------------------------------------------------------------
# Importance reweighting of a stored ensemble
# ---------------------------------------------------------------------------


def test_reweighted_ensemble_k2chi():
    from exafs_inverse.ensemble import reweighted_ensemble_k2chi

    S, n_k, T = 48, 400, 300.0
    kT = KB_EV_PER_K * T
    rng = np.random.default_rng(0)
    k2chi = jnp.asarray(rng.normal(size=(S, n_k)))
    log_q = jnp.asarray(rng.normal(scale=0.3, size=S))
    energies = jnp.asarray(rng.normal(scale=0.5 * kT, size=S))

    mean, ess = reweighted_ensemble_k2chi(k2chi, energies, log_q, temperature_K=T)
    assert mean.shape == (n_k,)
    assert 0.0 < float(ess) <= S

    # independent reference: w_s ~ exp(-E_s / kT - log q_s)
    logw = -np.asarray(energies) / kT - np.asarray(log_q)
    w = np.exp(logw - logw.max())
    w /= w.sum()
    np.testing.assert_allclose(mean, w @ np.asarray(k2chi), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(float(ess), 1.0 / np.sum(w**2), rtol=1e-10)
    assert float(ess) < S  # non-uniform weights lose effective samples

    # uniform weights: plain mean, ESS == S
    flat_E = jnp.full((S,), 0.123)
    flat_q = jnp.full((S,), -1.5)
    mean_u, ess_u = reweighted_ensemble_k2chi(k2chi, flat_E, flat_q, temperature_K=T)
    np.testing.assert_allclose(mean_u, np.mean(np.asarray(k2chi), axis=0), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(float(ess_u), S, rtol=1e-12)

    # invariance to constant offsets of E and log q (stable log-sum-exp normalisation)
    mean_s, ess_s = reweighted_ensemble_k2chi(k2chi, energies + 1.0e3, log_q - 7.0, temperature_K=T)
    assert bool(jnp.all(jnp.isfinite(mean_s)))
    np.testing.assert_allclose(mean_s, mean, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(float(ess_s), float(ess), rtol=1e-8)

    # differentiable w.r.t. the target energies
    c = jnp.asarray(rng.normal(size=n_k))
    g = jax.grad(lambda e: jnp.sum(reweighted_ensemble_k2chi(k2chi, e, log_q, temperature_K=T)[0] * c))(energies)
    assert g.shape == (S,)
    assert bool(jnp.all(jnp.isfinite(g))) and float(jnp.max(jnp.abs(g))) > 0.0
    # weights are normalised, so a uniform energy shift has zero effect
    np.testing.assert_allclose(float(jnp.sum(g)), 0.0, atol=1e-8 * float(jnp.max(jnp.abs(g))) * S)

    def loss(e):
        return jnp.sum(reweighted_ensemble_k2chi(k2chi, e, log_q, temperature_K=T)[0] * c)

    h = 1e-7
    for s in (0, 7):
        up, dn = energies.at[s].add(h), energies.at[s].add(-h)
        np.testing.assert_allclose(float(g[s]), float(loss(up) - loss(dn)) / (2 * h), rtol=1e-5)


def test_qmc_bank_stability_penalty_and_cluster_cumulants(topo):
    from exafs_inverse.ensemble import (
        compute_cluster_shell_cumulants,
        hessian_stability_penalty,
        make_whitened_eps_bank,
    )

    # QMC bank works for both power-of-two (Sobol) and non-power-of-two (LHS) half-sizes
    for n_s in (64, 48):
        eps = make_whitened_eps_bank(n_samples=n_s, n_atoms=topo.n_atoms, seed=0, qmc=True)
        assert eps.shape == (n_s, topo.n_atoms, 3)
        e = np.asarray(eps)
        assert np.all(np.isfinite(e))
        np.testing.assert_allclose(e.mean(axis=0), 0.0, atol=1e-6)
        np.testing.assert_allclose(e.var(axis=0), 1.0, atol=1e-4)
        np.testing.assert_allclose(e[: n_s // 2], -e[n_s // 2 :], atol=1e-12)
        np.testing.assert_array_equal(
            e, np.asarray(make_whitened_eps_bank(n_s, topo.n_atoms, seed=0, qmc=True))
        )

    # Stability penalty is zero in the dynamically stable negative-k1_perp regime, positive when
    # unstable, and has finite non-NaN gradients on the degenerate FCC Hessian.
    H_stable = build_hessian(topo, jnp.asarray(1.5), jnp.asarray(0.1), k1_perp=jnp.asarray(-0.12))
    assert float(hessian_stability_penalty(H_stable, min_eig=1e-2)) == 0.0
    H_unstable = build_hessian(topo, jnp.asarray(1.5), jnp.asarray(0.0), k1_perp=jnp.asarray(-0.35))
    assert float(hessian_stability_penalty(H_unstable, min_eig=1e-2)) > 0.0

    def pen_fn(p):
        H = build_hessian(topo, p[0], p[1], k1_perp=p[2])
        return hessian_stability_penalty(H, min_eig=1e-2 * p[0])

    g_stable = np.asarray(jax.grad(pen_fn)(jnp.array([1.5, 0.1, -0.10])))
    g_unstable = np.asarray(jax.grad(pen_fn)(jnp.array([1.5, 0.0, -0.35])))
    assert np.all(np.isfinite(g_stable)) and np.all(g_stable == 0.0)
    assert np.all(np.isfinite(g_unstable)) and g_unstable[2] < 0.0

    # Cluster shell cumulants capture harmonic variance and anharmonic skewness
    eps_q = make_whitened_eps_bank(512, topo.n_atoms, seed=0, qmc=True)
    pos = sample_harmonic_clusters(
        jnp.asarray(A_CU), jnp.asarray(K1), jnp.asarray(K2), eps_q, topo,
        temperature_K=300.0, anharmonic_g3=0.6,
    )
    stats = compute_cluster_shell_cumulants(pos, topo)
    exact = compute_analytical_msrds(topo, jnp.asarray(K1), jnp.asarray(K2), temperature_K=300.0)
    np.testing.assert_allclose(stats["sigma2_1"], float(exact[1]), rtol=0.15)
    np.testing.assert_allclose(stats["sigma2_2"], float(exact[2]), rtol=0.20)
    assert stats["c3_1"] > 5e-5 and stats["skew_1"] > 0.05
