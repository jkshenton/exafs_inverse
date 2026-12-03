import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exafs_inverse.model import (
    EXAFSGNN,
    GNNConfig,
    cosine_cutoff,
    gaussian_rbf,
    load_model,
    save_model,
)

MAX_NODES = 96
A_CU = 3.61

_fwd = eqx.filter_jit(lambda m, p, z, mk: m(p, z, mk))
_grad = eqx.filter_jit(
    lambda m, p, z, mk, w: jax.grad(lambda pp: jnp.sum(m(pp, z, mk) * w))(p)
)


def _fcc_cluster(seed=0, noise=0.03, r_max=6.0):
    """Perturbed FCC Cu cluster around an absorber at the origin, padded to MAX_NODES."""
    rng = np.random.default_rng(seed)
    basis = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    rng_i = np.arange(-4, 5)
    cells = np.stack(np.meshgrid(rng_i, rng_i, rng_i, indexing="ij"), -1).reshape(-1, 3)
    pts = (cells[:, None, :] + basis[None]).reshape(-1, 3) * A_CU
    d = np.linalg.norm(pts, axis=1)
    pts = pts[(d < r_max) & (d > 1e-6)]
    pts = pts[np.argsort(np.linalg.norm(pts, axis=1))]
    pts = pts + rng.normal(scale=noise, size=pts.shape)
    pos = np.zeros((MAX_NODES, 3), np.float32)
    n = 1 + len(pts)
    assert n <= MAX_NODES
    pos[1:n] = pts
    z = np.zeros(MAX_NODES, np.int32)
    z[:n] = 29
    mask = np.zeros(MAX_NODES, bool)
    mask[:n] = True
    return jnp.asarray(pos), jnp.asarray(z), jnp.asarray(mask), n


@pytest.fixture(scope="module")
def small_model():
    cfg = GNNConfig(emb_dim=8, hidden_dim=24, num_layers=2, num_rbf=16, out_dim=40)
    return EXAFSGNN(cfg, key=jax.random.PRNGKey(0))


@pytest.fixture(scope="module")
def cluster():
    return _fcc_cluster()


def _assert_close(a, b, tol=1e-5):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=tol)


def test_cutoff_and_rbf():
    r = jnp.array([0.0, 3.0, 6.0, 7.0])
    f = cosine_cutoff(r, 6.0)
    np.testing.assert_allclose(f, [1.0, 0.5, 0.0, 0.0], atol=1e-6)
    assert float(jax.grad(lambda x: cosine_cutoff(x, 6.0))(7.0)) == 0.0
    assert abs(float(jax.grad(lambda x: cosine_cutoff(x, 6.0))(6.0))) < 1e-6
    centers = jnp.linspace(1.5, 6.0, 8)
    assert gaussian_rbf(r, centers, 1.0, 6.0).shape == (4, 8)
    assert jnp.all(gaussian_rbf(r, centers, 1.0, 6.0)[2:] == 0.0)


def test_forward_shape_default_config_and_vmap():
    model = EXAFSGNN(GNNConfig(), key=jax.random.PRNGKey(1))
    pos, z, mask, _ = _fcc_cluster()
    out = _fwd(model, pos, z, mask)
    assert out.shape == (400,)
    assert jnp.all(jnp.isfinite(out))

    B = 3
    pos_b = jnp.stack([_fcc_cluster(seed=s)[0] for s in range(B)])
    z_b = jnp.tile(z, (B, 1))
    mask_b = jnp.tile(mask, (B, 1))
    out_b = jax.jit(jax.vmap(lambda p, zz, m: model(p, zz, m)))(pos_b, z_b, mask_b)
    assert out_b.shape == (B, 400)
    _assert_close(out_b[0], out)


def test_translation_invariance(small_model, cluster):
    pos, z, mask, _ = cluster
    t = jnp.array([1.7, -3.2, 0.9], jnp.float32)
    _assert_close(_fwd(small_model, pos + t, z, mask), _fwd(small_model, pos, z, mask))


def test_rotation_invariance(small_model, cluster):
    pos, z, mask, _ = cluster
    q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    R = jnp.asarray(q, jnp.float32)
    assert np.allclose(np.asarray(R @ R.T), np.eye(3), atol=1e-5)
    _assert_close(_fwd(small_model, pos @ R.T, z, mask), _fwd(small_model, pos, z, mask))


def test_neighbor_permutation_invariance(small_model, cluster):
    pos, z, mask, n = cluster
    perm = np.arange(MAX_NODES)
    perm[1:n] = 1 + np.random.default_rng(4).permutation(n - 1)
    assert not np.array_equal(perm, np.arange(MAX_NODES))
    out_p = _fwd(small_model, pos[perm], z[perm], mask[perm])
    _assert_close(out_p, _fwd(small_model, pos, z, mask))


def test_padding_invariance(small_model, cluster):
    pos, z, mask, n = cluster
    pos_junk = pos.at[n:].set(jnp.asarray(30.0 * np.random.default_rng(5).normal(size=(MAX_NODES - n, 3)), jnp.float32))
    z_junk = z.at[n:].set(17)
    w = jnp.asarray(np.random.default_rng(6).normal(size=40), jnp.float32) / 40**0.5

    _assert_close(_fwd(small_model, pos_junk, z_junk, mask), _fwd(small_model, pos, z, mask), 1e-6)

    g = _grad(small_model, pos, z, mask, w)
    g_junk = _grad(small_model, pos_junk, z_junk, mask, w)
    _assert_close(g_junk[:n], g[:n], 1e-6)
    assert np.all(np.asarray(g_junk[n:]) == 0.0)


def test_smooth_cutoff_continuity(small_model):
    # Absorber plus nearby scatterers; one scatterer sweeps radially through r_cut_abs = 6 A.
    # All other atoms stay > r_cut_ss from it, so beyond 6 A it is fully decoupled.
    rc = small_model.config.r_cut_abs
    others = np.array([[0, 0, 0], [1.5, 1.0, 0.5], [-2.0, 0.5, 1.0], [0.5, -2.0, -1.0], [-1.0, 1.0, -2.0]], np.float32)
    n = len(others) + 1
    z = jnp.full((n,), 29, jnp.int32)
    mask = jnp.ones((n,), bool)

    def out_at(r):
        pos = jnp.asarray(np.vstack([others, [[r, 0.0, 0.0]]]), jnp.float32)
        return _fwd(small_model, pos, z, mask)

    outside = out_at(rc + 0.5)
    _assert_close(out_at(rc), outside, 1e-6)
    _assert_close(out_at(rc + 2.0), outside, 1e-6)

    # No jump across the cutoff: change over +-h shrinks faster than linearly in h (C^1).
    def jump(h):
        return float(jnp.max(jnp.abs(out_at(rc - h) - out_at(rc))))

    j1, j2 = jump(2e-1), jump(1e-1)
    assert j1 < 0.1
    assert j2 < j1 / 3.0  # ~quadratic decay (ideal: 4x)

    # Sensitivity w.r.t. the sweeping atom's position vanishes at the cutoff but not inside.
    w = jnp.ones(40, jnp.float32) / 40
    def gnorm(r):
        pos = jnp.asarray(np.vstack([others, [[r, 0.0, 0.0]]]), jnp.float32)
        return float(jnp.linalg.norm(_grad(small_model, pos, z, mask, w)[-1]))

    assert gnorm(rc) < 1e-4
    assert gnorm(4.5) > 10 * gnorm(rc)


def test_dense_cluster_boundary_smoothness(small_model, cluster):
    # Extra scatterer near the boundary sits within r_cut_ss of interior atoms of the dense FCC
    # cluster; it must still decouple completely (output, gradient) once r_0j >= r_cut_abs.
    pos, z, mask, n = cluster
    rc = small_model.config.r_cut_abs
    rcs = small_model.config.r_cut_ss
    p = np.asarray(pos)
    radii = np.linalg.norm(p[1:n], axis=1)
    k = 1 + int(np.argmax(radii))
    u_k = p[k] / np.linalg.norm(p[k])
    t = np.cross(u_k, [0.0, 0.0, 1.0])
    t /= np.linalg.norm(t)
    u = u_k + 0.3 * t
    u /= np.linalg.norm(u)

    idx = n  # first padded slot
    z_on = z.at[idx].set(29)
    mask_on = mask.at[idx].set(True)
    w = jnp.asarray(np.random.default_rng(9).normal(size=40), jnp.float32) / 40**0.5

    def pos_at(r):
        return pos.at[idx].set(jnp.asarray(r * u, jnp.float32))

    out_base = _fwd(small_model, pos, z, mask)
    for r in (rc, rc + 0.5):
        d = np.linalg.norm(p[1:n] - r * u, axis=1).min()
        assert d < rcs - 1.4  # < 2.6 A: well inside r_cut_ss of an interior atom
        out_on = _fwd(small_model, pos_at(r), z_on, mask_on)
        out_off = _fwd(small_model, pos_at(r), z_on, mask)
        _assert_close(out_on, out_off, 1e-6)
        _assert_close(out_on, out_base, 1e-6)

    g = _grad(small_model, pos_at(rc), z_on, mask_on, w)
    assert float(jnp.linalg.norm(g[idx])) < 1e-6

    # Moving inward: change is quadratic (C^1) in the penetration depth.
    ref = _fwd(small_model, pos_at(rc), z_on, mask_on)
    d1 = float(jnp.linalg.norm(_fwd(small_model, pos_at(rc - 0.1), z_on, mask_on) - ref))
    d2 = float(jnp.linalg.norm(_fwd(small_model, pos_at(rc - 0.2), z_on, mask_on) - ref))
    assert 0.0 < d1 < d2
    assert 2.5 < d2 / d1 < 6.0  # quadratic ~4x; linear would be ~2x


def test_gradient_wrt_pos(small_model, cluster):
    pos, z, mask, n = cluster
    w = jnp.asarray(np.random.default_rng(7).normal(size=40), jnp.float32) / 40**0.5
    g = _grad(small_model, pos, z, mask, w)
    assert g.shape == pos.shape
    assert jnp.all(jnp.isfinite(g))
    norms = np.linalg.norm(np.asarray(g), axis=1)
    assert np.all(norms[:n] > 0.0)
    assert np.all(norms[n:] == 0.0)
    # translation invariance => net force vanishes
    scale = norms[:n].sum()
    assert np.linalg.norm(np.asarray(g[:n]).sum(axis=0)) < 1e-3 * scale

    # directional finite difference (float32: loose tolerance)
    v = np.zeros((MAX_NODES, 3), np.float32)
    v[:n] = np.random.default_rng(8).normal(size=(n, 3))
    v = jnp.asarray(v / np.linalg.norm(v))
    eps = 1e-2
    loss = lambda p: jnp.sum(_fwd(small_model, p, z, mask) * w)
    fd = (loss(pos + eps * v) - loss(pos - eps * v)) / (2 * eps)
    an = jnp.sum(g * v)
    assert abs(float(fd - an)) < 0.05 * abs(float(an)) + 1e-3


def test_save_load_roundtrip(tmp_path, cluster):
    cfg = GNNConfig(emb_dim=8, hidden_dim=16, num_layers=3, num_rbf=8, out_dim=20, use_pooling=False)
    model = EXAFSGNN(cfg, key=jax.random.PRNGKey(11))
    path = tmp_path / "sub" / "ckpt.eqx"
    save_model(path, model, {"epoch": 7, "note": "hi"})
    assert path.exists() and path.with_suffix(".json").exists()

    loaded, meta = load_model(path)
    assert loaded.config == cfg
    assert GNNConfig.from_dict(cfg.to_dict()) == cfg
    assert meta == {"epoch": 7, "note": "hi"}
    pos, z, mask, _ = cluster
    np.testing.assert_array_equal(_fwd(loaded, pos, z, mask), _fwd(model, pos, z, mask))


# ---------------------------------------------------------------------------
# float32 checkpoints under x64, flat-top C^2 switching, three-body angles
# ---------------------------------------------------------------------------

REPO_CKPT = Path(__file__).resolve().parent.parent / "checkpoints" / "cu_gnn_5T.eqx"


def _to64(x):
    return jnp.asarray(np.asarray(x), dtype=jnp.float64)


def _inexact_dtypes(model):
    leaves = jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array))
    return {leaf.dtype for leaf in leaves}


def _strip_dtype_key(path):
    jpath = path.with_suffix(".json")
    blob = json.loads(jpath.read_text())
    blob.pop("dtype", None)
    blob.get("config", {}).pop("dtype", None)
    blob.get("metadata", {}).pop("dtype", None)
    jpath.write_text(json.dumps(blob))


@pytest.mark.parametrize("legacy_json", [False, True], ids=["new_json", "legacy_json_no_dtype"])
def test_load_float32_checkpoint_under_x64(tmp_path, cluster, legacy_json):
    pos, z, mask, _ = cluster
    cfg = GNNConfig(emb_dim=8, hidden_dim=16, num_layers=2, num_rbf=8, out_dim=20)
    path = tmp_path / "m32.eqx"
    with jax.enable_x64(False):
        model32 = EXAFSGNN(cfg, key=jax.random.PRNGKey(3))
        assert _inexact_dtypes(model32) == {jnp.dtype("float32")}
        save_model(path, model32, {"epoch": 3})
        out32 = np.asarray(model32(pos, z, mask))
    if legacy_json:
        _strip_dtype_key(path)

    with jax.enable_x64(True):
        loaded, meta = load_model(path)
        assert meta.get("epoch") == 3
        assert loaded.config == cfg
        assert _inexact_dtypes(loaded) == {jnp.dtype("float64")}
        out64 = loaded(_to64(pos), z, mask)
        assert out64.dtype == jnp.float64
        np.testing.assert_allclose(np.asarray(out64), out32, atol=1e-4)


@pytest.mark.skipif(not REPO_CKPT.exists(), reason="cu_gnn_5T checkpoint not present")
def test_load_repo_legacy_checkpoint_under_x64(cluster):
    pos, z, mask, _ = cluster
    with jax.enable_x64(False):
        model32, _ = load_model(REPO_CKPT)
        out32 = np.asarray(model32(pos, z, mask))
    with jax.enable_x64(True):
        model64, _ = load_model(REPO_CKPT)
        assert _inexact_dtypes(model64) == {jnp.dtype("float64")}
        out64 = np.asarray(model64(_to64(pos), z, mask))
    assert np.all(np.isfinite(out64))
    np.testing.assert_allclose(out64, out32, rtol=1e-3, atol=1e-3)


def test_smooth_switch_cutoff_flat_top_and_c2():
    from exafs_inverse.model import smooth_switch_cutoff

    r_on, r_cut = 5.5, 6.5
    with jax.enable_x64(True):
        f = lambda r: smooth_switch_cutoff(r, r_on, r_cut)
        flat = jnp.array([0.0, 2.5, 5.11, 5.5], dtype=jnp.float64)
        assert np.all(np.asarray(f(flat)) == 1.0)
        assert np.all(np.asarray(f(jnp.array([6.5, 6.6, 8.0, 50.0]))) == 0.0)

        mid = jnp.linspace(5.5 + 1e-3, 6.5 - 1e-3, 50)
        vals = np.asarray(f(mid))
        assert np.all((vals > 0.0) & (vals < 1.0))
        assert np.all(np.diff(vals) < 0.0)  # monotone switch-off
        np.testing.assert_allclose(float(f(6.0)), 0.5, atol=1e-12)  # symmetric smoothstep

        g1 = jax.grad(f)
        g2 = jax.grad(jax.grad(f))
        for r in (r_on, r_cut):
            assert abs(float(g1(r))) < 1e-12
            assert abs(float(g2(r))) < 1e-12
        assert float(g1(6.0)) < -0.5  # genuinely switches in between

        grid = jnp.concatenate([jnp.linspace(0.0, 8.0, 161), jnp.array([r_on, r_cut])])
        d1 = jax.vmap(g1)(grid)
        d2 = jax.vmap(g2)(grid)
        assert bool(jnp.all(jnp.isfinite(d1))) and bool(jnp.all(jnp.isfinite(d2)))
        outside = (grid <= r_on) | (grid >= r_cut)
        assert np.all(np.abs(np.asarray(d1)[np.asarray(outside)]) < 1e-12)
        assert np.all(np.abs(np.asarray(d2)[np.asarray(outside)]) < 1e-12)

        # C^2 at the cutoff: the first derivative 1 - h away is O(h^2), not O(h)
        h1, h2 = abs(float(g1(r_cut - 0.1))), abs(float(g1(r_cut - 0.05)))
        assert h2 > 0.0 and h1 / h2 > 3.0


def _flat_top_angle_config():
    return GNNConfig(
        emb_dim=8, hidden_dim=24, num_layers=2, num_rbf=12,
        r_on_abs=5.0, r_cut_abs=6.0, r_on_ss=3.0, r_cut_ss=4.0,
        use_angles=True, num_angle_basis=6, out_dim=40,
    )


def test_gnn_flat_top_and_angles_invariance_and_smoothness(cluster):
    pos32, z, mask, n = cluster
    with jax.enable_x64(True):
        cfg = _flat_top_angle_config()
        model = EXAFSGNN(cfg, key=jax.random.PRNGKey(0))
        assert cfg.use_angles and cfg.r_on_abs < cfg.r_cut_abs and cfg.r_on_ss < cfg.r_cut_ss
        fwd = eqx.filter_jit(lambda p, zz, mk: model(p, zz, mk))
        grad_w = lambda p, zz, mk, w: jax.grad(lambda pp: jnp.sum(model(pp, zz, mk) * w))(p)
        grad = eqx.filter_jit(grad_w)

        pos = _to64(pos32)
        w = jnp.asarray(np.random.default_rng(6).normal(size=40) / 40**0.5)
        out = fwd(pos, z, mask)
        assert out.shape == (40,)
        assert bool(jnp.all(jnp.isfinite(out)))

        # E(3): translation, rotation (incl. possible reflection), neighbour permutation
        t = jnp.array([1.7, -3.2, 0.9])
        np.testing.assert_allclose(fwd(pos + t, z, mask), out, atol=1e-9)
        q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
        np.testing.assert_allclose(fwd(pos @ jnp.asarray(q).T, z, mask), out, atol=1e-9)
        perm = np.arange(MAX_NODES)
        perm[1:n] = 1 + np.random.default_rng(4).permutation(n - 1)
        np.testing.assert_allclose(fwd(pos[perm], z[perm], mask[perm]), out, atol=1e-9)

        # padding: junk in padded slots changes nothing and receives exactly zero gradient
        junk = np.random.default_rng(5).normal(scale=30.0, size=(MAX_NODES - n, 3))
        pos_junk = pos.at[n:].set(jnp.asarray(junk))
        z_junk = z.at[n:].set(17)
        np.testing.assert_allclose(fwd(pos_junk, z_junk, mask), out, atol=1e-10)
        g = grad(pos, z, mask, w)
        g_junk = grad(pos_junk, z_junk, mask, w)
        np.testing.assert_allclose(g_junk[:n], g[:n], atol=1e-10)
        assert np.all(np.asarray(g_junk[n:]) == 0.0)

        # gradient: finite, non-zero, matches directional finite differences, no net force
        assert bool(jnp.all(jnp.isfinite(g)))
        norms = np.linalg.norm(np.asarray(g), axis=1)
        assert np.all(norms[:n] > 0.0)
        assert np.linalg.norm(np.asarray(g[:n]).sum(axis=0)) < 1e-8 * norms[:n].sum()
        v = np.zeros((MAX_NODES, 3))
        v[:n] = np.random.default_rng(8).normal(size=(n, 3))
        v = jnp.asarray(v / np.linalg.norm(v))
        loss = lambda p: jnp.sum(fwd(p, z, mask) * w)
        eps = 1e-5
        fd = (loss(pos + eps * v) - loss(pos - eps * v)) / (2 * eps)
        np.testing.assert_allclose(float(jnp.sum(g * v)), float(fd), rtol=1e-5)

        # boundary decoupling: one scatterer sweeps radially through r_cut_abs
        rc = cfg.r_cut_abs
        others = np.array(
            [[0, 0, 0], [1.5, 1.0, 0.5], [-2.0, 0.5, 1.0], [0.5, -2.0, -1.0], [-1.0, 1.0, -2.0]]
        )
        zs = jnp.full((len(others) + 1,), 29, jnp.int32)
        ms = jnp.ones((len(others) + 1,), bool)

        def sweep(r):
            return jnp.asarray(np.vstack([others, [[r, 0.0, 0.0]]]))

        outside = fwd(sweep(rc + 0.5), zs, ms)
        np.testing.assert_allclose(fwd(sweep(rc), zs, ms), outside, atol=1e-10)
        np.testing.assert_allclose(fwd(sweep(rc + 2.0), zs, ms), outside, atol=1e-10)

        def jump(h):
            return float(jnp.max(jnp.abs(fwd(sweep(rc - h), zs, ms) - fwd(sweep(rc), zs, ms))))

        j1, j2 = jump(0.2), jump(0.1)
        assert j2 > 0.0
        assert j2 < j1 / 5.0  # C^2 switch: ~cubic decay (quadratic would give ~4x)

        def gnorm(r):
            return float(jnp.linalg.norm(grad(sweep(r), zs, ms, w)[-1]))

        assert gnorm(rc) < 1e-10
        assert gnorm(4.5) > 1e-5  # inside the flat top the atom is fully coupled


def test_gnnconfig_legacy_defaults_for_new_fields():
    cfg = GNNConfig.from_dict({"hidden_dim": 64})
    assert cfg.hidden_dim == 64
    assert cfg.r_on_abs == 0.0
    assert cfg.r_on_ss == 0.0
    assert cfg.use_angles is False
    new = GNNConfig(r_on_abs=5.0, r_on_ss=3.0, use_angles=True, num_angle_basis=6)
    assert GNNConfig.from_dict(new.to_dict()) == new


def test_gnn_rejects_invalid_cutoff_ordering():
    with pytest.raises(ValueError, match="r_on_abs"):
        EXAFSGNN(GNNConfig(r_on_abs=6.0, r_cut_abs=6.0), key=jax.random.PRNGKey(0))
    with pytest.raises(ValueError, match="r_on_ss"):
        EXAFSGNN(GNNConfig(r_on_ss=4.5, r_cut_ss=4.0), key=jax.random.PRNGKey(0))
