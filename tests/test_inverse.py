import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exafs_inverse.ensemble import (
    build_einstein_topology,
    build_fcc_harmonic_topology,
    compute_analytical_msrds,
    ensemble_predict_k2chi,
    sample_einstein_clusters,
    sample_harmonic_clusters,
)
from exafs_inverse.fft import k2chi_to_chi, make_k_grid, shift_and_scale_chi
from exafs_inverse.inverse import (
    FFTWindowConfig,
    InverseConfig,
    make_eps_bank,
    optimize_einstein,
    optimize_harmonic,
)
from exafs_inverse.model import EXAFSGNN, GNNConfig

A_TRUE, K1_TRUE, K2_TRUE = 3.61, 1.8, 0.25
K_DAMP = 6.0


@pytest.fixture(scope="module", autouse=True)
def x64():
    with jax.enable_x64(True):
        yield


@pytest.fixture(scope="module")
def k_grid(x64):
    return make_k_grid()


@pytest.fixture(scope="module")
def einstein_topo(x64):
    return build_einstein_topology()


@pytest.fixture(scope="module")
def harmonic_topo(x64):
    return build_fcc_harmonic_topology(n_cells=3)


def _synthetic_exafs_k2chi(pos, atomic_numbers, node_mask, k_grid, lam=6.0, phi0=-0.5):
    """Single-scattering EXAFS-like k^2 chi(k) of one cluster; absorber is node 0 at the origin."""
    n = pos.shape[0]
    valid = node_mask.astype(bool) & (jnp.arange(n) > 0)
    r = jnp.sqrt(jnp.sum(pos**2, axis=-1) + 1e-12)
    r = jnp.where(valid, r, 1.0)
    fcut = 0.5 * (1.0 + jnp.cos(jnp.pi * jnp.clip(r / 6.0, 0.0, 1.0)))
    w = valid.astype(r.dtype) * fcut * jnp.exp(-2.0 * r / lam) / r**2
    phase = 2.0 * k_grid[:, None] * r[None, :] + phi0
    chi = jnp.exp(-((k_grid / K_DAMP) ** 2)) * jnp.sum(w[None, :] * jnp.sin(phase), axis=-1)
    return k_grid**2 * chi


def _make_forward(k_grid):
    def single(p, z, m):
        return _synthetic_exafs_k2chi(p, z, m, k_grid)

    def forward(pos_batch, z, m):
        return jnp.mean(jax.vmap(single, in_axes=(0, None, None))(pos_batch, z, m), axis=0)

    return forward


def _chi_from(forward, pos, topo, k_grid, s02=1.0, de0=0.0):
    k2chi = forward(pos, topo.atomic_numbers, topo.node_mask)
    return shift_and_scale_chi(k2chi_to_chi(k2chi, k_grid), k_grid, s02, de0)


def _harmonic_target(forward, topo, k_grid, cfg, s02=1.0, de0=0.0):
    eps = make_eps_bank(topo, cfg.n_samples, cfg.seed)
    pos = sample_harmonic_clusters(A_TRUE, K1_TRUE, K2_TRUE, eps, topo, cfg.temperature_K)
    return _chi_from(forward, pos, topo, k_grid, s02, de0)


def test_synthetic_model_is_finite_and_differentiable(k_grid, einstein_topo):
    eps = make_eps_bank(einstein_topo, 2, 0)
    pos = sample_einstein_clusters(3.61, 0.075, eps, einstein_topo)
    z, m = einstein_topo.atomic_numbers, einstein_topo.node_mask
    out = _synthetic_exafs_k2chi(pos[0], z, m, k_grid)
    assert out.shape == (400,) and bool(jnp.all(jnp.isfinite(out)))
    g = jax.grad(lambda p: jnp.sum(_synthetic_exafs_k2chi(p, z, m, k_grid) ** 2))(pos[0])
    assert bool(jnp.all(jnp.isfinite(g))) and float(jnp.max(jnp.abs(g))) > 0


def test_einstein_smoke_recovery(k_grid, einstein_topo):
    fwd = _make_forward(k_grid)
    a_true, sigma_true = 3.61, 0.075
    cfg = InverseConfig(
        n_samples=64, n_eval_samples=512, optimizer="adam", num_steps=100, lr=5e-2,
        window=FFTWindowConfig(rmax=3.0),
    )
    eps = make_eps_bank(einstein_topo, cfg.n_samples, cfg.seed)
    pos = sample_einstein_clusters(a_true, sigma_true, eps, einstein_topo)
    chi_target = _chi_from(fwd, pos, einstein_topo, k_grid)

    res = optimize_einstein(fwd, chi_target, k_grid, einstein_topo, 3.70, 0.14, cfg)

    assert res["loss_history"][0] > 10 * res["rfactor_opt"]
    assert res["rfactor_opt"] < 0.01
    assert res["rfactor_eval"] < 0.02
    assert abs(res["a"] - a_true) < 0.015
    assert abs(res["sigma_atom"] - sigma_true) < 0.015
    assert res["chir_pred_eval"].shape == res["chir_target"].shape == res["r_grid"].shape


@pytest.mark.parametrize("optimizer, num_steps, lr", [("lbfgs", 60, 2e-2), ("adam", 100, 5e-2)])
def test_harmonic_recovery(k_grid, harmonic_topo, optimizer, num_steps, lr):
    fwd = _make_forward(k_grid)
    cfg = InverseConfig(
        n_samples=32, n_eval_samples=128, optimizer=optimizer, num_steps=num_steps, lr=lr,
        window=FFTWindowConfig(rmax=4.8),
    )
    chi_target = _harmonic_target(fwd, harmonic_topo, k_grid, cfg)

    res = optimize_harmonic(
        fwd, chi_target, k_grid, harmonic_topo,
        init_a=3.71, init_k1=4.0, init_k2=0.6, cfg=cfg,
    )

    true_s1 = float(compute_analytical_msrds(harmonic_topo, K1_TRUE, K2_TRUE)[1])
    assert res["loss_history"][0] > 10 * res["rfactor_opt"]
    assert res["rfactor_opt"] < 0.01
    assert res["rfactor_eval"] < 0.1
    assert abs(res["a"] - A_TRUE) < 0.01
    assert abs(res["msrds"][1] - true_s1) / true_s1 < 0.15
    assert set(res["msrds"]) == {1, 2, 3, 4}
    assert res["s02"] == 1.0 and res["de0"] == 0.0


def test_harmonic_nuisance_recovery(k_grid, harmonic_topo):
    fwd = _make_forward(k_grid)
    s02_true, de0_true = 0.80, 2.0
    cfg = InverseConfig(
        n_samples=32, n_eval_samples=128, optimizer="lbfgs", num_steps=80,
        window=FFTWindowConfig(rmax=4.8),
    )
    chi_target = _harmonic_target(fwd, harmonic_topo, k_grid, cfg, s02_true, de0_true)

    res = optimize_harmonic(
        fwd, chi_target, k_grid, harmonic_topo,
        init_a=3.66, init_k1=3.0, init_k2=0.5,
        fit_nuisance=True, init_s02=1.0, init_de0=0.0, cfg=cfg,
    )

    assert res["rfactor_opt"] < 0.02
    assert abs(res["s02"] - s02_true) < 0.05
    assert abs(res["de0"] - de0_true) < 0.7
    assert abs(res["a"] - A_TRUE) < 0.015


def test_resample_each_step_and_gnn_plumbing(k_grid, einstein_topo, harmonic_topo):
    # resample_each_step forces Adam even if L-BFGS is requested
    fwd = _make_forward(k_grid)
    cfg = InverseConfig(
        n_samples=8, n_eval_samples=16, resample_each_step=True, optimizer="lbfgs",
        num_steps=5, lr=5e-2,
    )
    eps = make_eps_bank(einstein_topo, 8, 123)
    pos = sample_einstein_clusters(3.61, 0.075, eps, einstein_topo)
    chi_target = _chi_from(fwd, pos, einstein_topo, k_grid)
    with pytest.warns(UserWarning):
        res = optimize_einstein(fwd, chi_target, k_grid, einstein_topo, 3.70, 0.14, cfg)
    assert res["optimizer"] == "adam"
    assert len(res["loss_history"]) == 5
    assert np.all(np.isfinite(res["loss_history"])) and np.isfinite(res["rfactor_eval"])

    # real (tiny) GNN through ensemble -> FFT -> R-factor
    model = EXAFSGNN(
        GNNConfig(emb_dim=8, hidden_dim=16, num_layers=2, num_rbf=8), key=jax.random.PRNGKey(0)
    )
    model = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float64) if eqx.is_inexact_array(x) else x, model
    )

    def gnn_fwd(pb, z, m):
        return ensemble_predict_k2chi(model, pb, z, m)

    gcfg = InverseConfig(
        n_samples=4, n_eval_samples=8, optimizer="adam", num_steps=3, lr=5e-2,
        window=FFTWindowConfig(rmax=4.8),
    )

    eps = make_eps_bank(einstein_topo, 4, gcfg.seed)
    pos = sample_einstein_clusters(3.61, 0.075, eps, einstein_topo)
    chi_target = _chi_from(gnn_fwd, pos, einstein_topo, k_grid)
    res = optimize_einstein(gnn_fwd, chi_target, k_grid, einstein_topo, 3.70, 0.12, gcfg)
    hist = np.asarray(res["loss_history"])
    assert np.all(np.isfinite(hist)) and np.isfinite(res["rfactor_eval"])
    assert hist[1:].min() < hist[0]

    eps = make_eps_bank(harmonic_topo, 4, gcfg.seed)
    pos = sample_harmonic_clusters(A_TRUE, K1_TRUE, K2_TRUE, eps, harmonic_topo)
    chi_target = _chi_from(gnn_fwd, pos, harmonic_topo, k_grid)
    res = optimize_harmonic(
        gnn_fwd, chi_target, k_grid, harmonic_topo, init_a=3.66, init_k1=3.0, init_k2=0.5, cfg=gcfg
    )
    hist = np.asarray(res["loss_history"])
    assert np.all(np.isfinite(hist)) and np.isfinite(res["rfactor_eval"])
    assert hist[1:].min() < hist[0]
    assert all(np.isfinite(v) for v in res["msrds"].values())


# ---------------------------------------------------------------------------
# New inverse-design features
#
# Assumed API (planned in inverse.py / ensemble.py):
#   InverseConfig gains: whitened_crn (CRN banks from make_whitened_eps_bank: optimisation bank
#       = (n_samples, cfg.seed), evaluation bank = (n_eval_samples, cfg.eval_seed)),
#       kweights (tuple of k-weights summed in the loss), compute_uq, two_stage, n_starts,
#       enforce_k2_le_k1 (k2 = k1 * sigmoid(.)-style constraint).
#   optimize_harmonic(...)["uq"] when cfg.compute_uq.
#   optimize_temperature_series(fwd, {T: chi}, k_grid, topo, init_a, init_k1, init_k2, init_s02,
#       init_de0, init_alpha_T, quantum, mass_amu, cfg) with a(T) = a0 (1 + alpha_T (T - 300)).
#   optimize_crystal(fwd, chi, k_grid, topo, init_scale, init_k_par, cfg)
#       -> {"scale", "k_par", "msrds", "rfactor_opt", "rfactor_eval", "bic", ...}
#   screen_candidate_structures(fwd, chi, k_grid, {name: topo}, init_scale, init_k_par, cfg)
#       -> list of result dicts ({"name", "bic", "rfactor_eval", ...}) sorted by BIC ascending.
#   optimize_cluster_rmc(fwd, chi, k_grid, pos_init (N, 3), atomic_numbers, node_mask,
#       energy_fn=None, cfg=...) -> {"pos": (N, 3), "loss_history": [...], ...}; the absorber
#       (node 0) and padded nodes stay fixed; loss = R-factor + energy_fn(pos) / (kB T).
# ---------------------------------------------------------------------------

M_CU = 63.546


def _whitened_harmonic_target(fwd, topo, k_grid, cfg, s02=1.0, de0=0.0):
    from exafs_inverse.ensemble import make_whitened_eps_bank

    eps = make_whitened_eps_bank(cfg.n_samples, topo.n_atoms, cfg.seed)
    pos = sample_harmonic_clusters(A_TRUE, K1_TRUE, K2_TRUE, eps, topo, cfg.temperature_K)
    return _chi_from(fwd, pos, topo, k_grid, s02, de0)


def test_whitened_crn_reduces_opt_eval_gap(k_grid, harmonic_topo):
    fwd = _make_forward(k_grid)
    cfg = InverseConfig(
        n_samples=32, n_eval_samples=256, optimizer="lbfgs", num_steps=100,
        whitened_crn=True, enforce_k2_le_k1=True,
        window=FFTWindowConfig(rmax=4.8),
    )
    chi_target = _whitened_harmonic_target(fwd, harmonic_topo, k_grid, cfg)

    res = optimize_harmonic(
        fwd, chi_target, k_grid, harmonic_topo,
        init_a=3.71, init_k1=4.0, init_k2=0.6, cfg=cfg,
    )

    assert res["msrds"][1] < res["msrds"][2]
    assert res["k2"] <= res["k1"] + 1e-6
    assert res["rfactor_eval"] < 0.03
    assert res["rfactor_eval"] - res["rfactor_opt"] < 0.03  # small optimisation/evaluation gap
    assert abs(res["a"] - A_TRUE) < 0.01


def test_multi_kweight_and_uq_diagnostics(k_grid, harmonic_topo):
    fwd = _make_forward(k_grid)
    s02_true, de0_true = 0.80, 2.0
    cfg = InverseConfig(
        n_samples=32, n_eval_samples=64, optimizer="lbfgs", num_steps=80,
        kweights=(1.0, 2.0, 3.0), compute_uq=True,
        window=FFTWindowConfig(rmax=4.8),
    )
    chi_target = _harmonic_target(fwd, harmonic_topo, k_grid, cfg, s02_true, de0_true)

    res = optimize_harmonic(
        fwd, chi_target, k_grid, harmonic_topo,
        init_a=3.66, init_k1=3.0, init_k2=0.5,
        fit_nuisance=True, init_s02=1.0, init_de0=0.0, cfg=cfg,
    )

    assert abs(res["a"] - A_TRUE) < 0.02
    assert abs(res["s02"] - s02_true) < 0.08

    uq = res["uq"]
    for key in ("param_names", "param_stderr", "corr_matrix", "n_idp", "aic", "bic", "diagnostics"):
        assert key in uq, key

    names = list(uq["param_names"])
    assert {"a", "k1", "k2", "s02", "de0"} <= set(names)
    n_par = len(names)
    assert n_par == 5

    stderr = np.asarray(uq["param_stderr"], dtype=float)
    assert stderr.shape == (n_par,)
    assert np.all(np.isfinite(stderr)) and np.all(stderr > 0)

    corr = np.asarray(uq["corr_matrix"], dtype=float)
    assert corr.shape == (n_par, n_par)
    np.testing.assert_allclose(corr, corr.T, atol=1e-8)
    np.testing.assert_allclose(np.diag(corr), 1.0, atol=1e-6)
    assert np.all(np.abs(corr) <= 1.0 + 1e-6)

    assert float(uq["n_idp"]) > n_par  # Stern: 2 dk dR / pi independent points
    assert np.isfinite(float(uq["aic"])) and np.isfinite(float(uq["bic"]))
    assert isinstance(uq["diagnostics"], list)
    assert all(isinstance(msg, str) for msg in uq["diagnostics"])


def test_two_stage_and_multistart_escapes_bad_init(k_grid, harmonic_topo):
    fwd = _make_forward(k_grid)
    cfg = InverseConfig(
        n_samples=32, n_eval_samples=256, optimizer="lbfgs", num_steps=100,
        two_stage=True, n_starts=3, whitened_crn=True,
        window=FFTWindowConfig(rmin=1.0, rmax=4.8),
    )
    chi_target = _whitened_harmonic_target(fwd, harmonic_topo, k_grid, cfg)

    res = optimize_harmonic(
        fwd, chi_target, k_grid, harmonic_topo,
        init_a=3.85, init_k1=6.0, init_k2=1.0, cfg=cfg,
    )

    assert abs(res["a"] - A_TRUE) < 0.02
    assert res["rfactor_eval"] < 0.05
    # no runaway to the (log k) box bounds [0.1, 20] / [0.01, 10]
    assert 0.2 < res["k1"] < 15.0
    assert 0.02 < res["k2"] < 8.0
    assert np.all(np.isfinite(res["loss_history"]))


def test_optimize_temperature_series_breaks_k_T_degeneracy(k_grid, harmonic_topo):
    from exafs_inverse.ensemble import make_whitened_eps_bank
    from exafs_inverse.inverse import optimize_temperature_series

    fwd = _make_forward(k_grid)
    k1, k2, s02, de0 = 1.8, 0.25, 0.82, 1.5
    a0, alpha_T = 3.61, 2e-5
    temps = (100.0, 300.0, 500.0)
    cfg = InverseConfig(
        n_samples=32, n_eval_samples=64, optimizer="lbfgs", num_steps=150,
        whitened_crn=True, window=FFTWindowConfig(rmax=4.8),
    )
    eps = make_whitened_eps_bank(cfg.n_samples, harmonic_topo.n_atoms, cfg.seed)
    targets_by_T = {}
    for T in temps:
        a_T = a0 * (1.0 + alpha_T * (T - 300.0))
        pos = sample_harmonic_clusters(
            a_T, k1, k2, eps, harmonic_topo, temperature_K=T, quantum=True, mass_amu=M_CU
        )
        targets_by_T[T] = _chi_from(fwd, pos, harmonic_topo, k_grid, s02, de0)

    res = optimize_temperature_series(
        fwd, targets_by_T, k_grid, harmonic_topo,
        init_a=3.66, init_k1=3.0, init_k2=0.5, init_s02=1.0, init_de0=0.0, init_alpha_T=0.0,
        quantum=True, mass_amu=M_CU, cfg=cfg,
    )

    assert abs(res["s02"] - s02) < 0.05
    assert abs(res["k1"] - k1) / k1 < 0.15
    assert abs(res["a0"] - a0) < 0.015
    assert abs(res["de0"] - de0) < 0.7
    assert abs(res["alpha_T"] - alpha_T) < 1.5e-5


def test_optimize_crystal_and_screen_candidate_structures(k_grid):
    from ase.build import bulk

    from exafs_inverse.ensemble import (
        build_crystal_topology,
        make_whitened_eps_bank,
        sample_crystal_clusters,
    )
    from exafs_inverse.inverse import optimize_crystal, screen_candidate_structures

    fwd = _make_forward(k_grid)
    topo_fcc = build_crystal_topology(bulk("Fe", "fcc", a=3.60, cubic=True), n_cells=3)
    topo_bcc = build_crystal_topology(bulk("Fe", "bcc", a=2.87, cubic=True), n_cells=3)
    for topo in (topo_fcc, topo_bcc):
        n_valid = int(np.asarray(topo.node_mask).sum())
        assert np.all(np.asarray(topo.atomic_numbers)[:n_valid] == 26)

    cfg = InverseConfig(
        n_samples=32, n_eval_samples=128, optimizer="lbfgs", num_steps=80,
        whitened_crn=True, window=FFTWindowConfig(rmax=4.8),
    )
    eps = make_whitened_eps_bank(cfg.n_samples, topo_fcc.n_atoms, cfg.seed)
    pos = sample_crystal_clusters(
        1.0, jnp.array([1.8, 0.25]), eps, topo_fcc, temperature_K=cfg.temperature_K
    )
    chi_target = _chi_from(fwd, pos, topo_fcc, k_grid)

    # single-structure fit recovers the lattice scale of the generating (FCC Fe) structure
    res = optimize_crystal(
        fwd, chi_target, k_grid, topo_fcc, init_scale=1.01, init_k_par=(3.0, 0.6), cfg=cfg
    )
    assert abs(res["scale"] - 1.0) < 0.005
    assert res["rfactor_eval"] < 0.05
    assert len(res["k_par"]) == 2 and np.all(np.asarray(res["k_par"]) > 0)
    assert np.isfinite(res["bic"])

    # structure screening: the true FCC candidate beats BCC (same element) on BIC and R-factor
    ranked = screen_candidate_structures(
        fwd, chi_target, k_grid, {"fcc": topo_fcc, "bcc": topo_bcc},
        init_scale=1.0, init_k_par=(3.0, 0.6), cfg=cfg,
    )
    names = [r["name"] for r in ranked]
    assert names[0] == "fcc" and set(names) == {"fcc", "bcc"}
    by_name = {r["name"]: r for r in ranked}
    assert by_name["fcc"]["bic"] < by_name["bcc"]["bic"]
    assert by_name["fcc"]["rfactor_eval"] < by_name["bcc"]["rfactor_eval"]
    assert [r["bic"] for r in ranked] == sorted(r["bic"] for r in ranked)


def test_optimize_cluster_rmc_with_energy_prior(k_grid, einstein_topo):
    from exafs_inverse.fft import exafs_fft, r_space_rfactor
    from exafs_inverse.inverse import optimize_cluster_rmc

    fwd = _make_forward(k_grid)
    topo = einstein_topo
    z, mask = topo.atomic_numbers, topo.node_mask
    window = FFTWindowConfig(rmax=4.8)

    pos_true = A_TRUE * topo.base_unit_coords * mask[:, None]  # ideal FCC cluster
    chi_target = _chi_from(fwd, pos_true[None], topo, k_grid)

    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(12, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    pos0 = pos_true.at[1:13].add(0.05 * jnp.asarray(dirs))  # 0.05 A kick of the 12 NN atoms

    k_spring = 2.0  # eV / A^2

    def energy_fn(pos):
        return 0.5 * k_spring * jnp.sum(((pos - pos_true) * mask[:, None]) ** 2)

    def rfactor(pos):
        chi = _chi_from(fwd, pos[None], topo, k_grid)
        r, chir = exafs_fft(chi, k_grid, kmin=window.kmin, kmax=window.kmax, dk=window.dk,
                            kweight=window.kweight)
        _, chir_t = exafs_fft(chi_target, k_grid, kmin=window.kmin, kmax=window.kmax,
                              dk=window.dk, kweight=window.kweight)
        return float(r_space_rfactor(chir, chir_t, r, window.rmin, window.rmax))

    def shell1_rms(pos):
        d = np.asarray(pos)[1:13] - np.asarray(pos_true)[1:13]
        return float(np.sqrt(np.mean(np.sum(d**2, axis=1))))

    cfg = InverseConfig(optimizer="adam", num_steps=200, lr=5e-3, window=window)
    res = optimize_cluster_rmc(
        fwd, chi_target, k_grid, pos0, z, mask, energy_fn=energy_fn, cfg=cfg
    )

    pos = np.asarray(res["pos"])
    assert pos.shape == pos0.shape and np.all(np.isfinite(pos))
    hist = np.asarray(res["loss_history"])
    assert np.all(np.isfinite(hist)) and hist[-1] < hist[0]

    assert rfactor(pos0) > 1e-3  # the kick is visible in the spectrum
    assert rfactor(jnp.asarray(pos)) < 0.5 * rfactor(pos0)
    assert shell1_rms(pos) < 0.5 * shell1_rms(pos0)
    e0, e1 = float(energy_fn(pos0)), float(energy_fn(jnp.asarray(pos)))
    assert np.isfinite(e1) and e1 < e0  # energy prior stays bounded (and relaxes)

    np.testing.assert_allclose(pos[0], 0.0, atol=1e-12)  # absorber fixed at the origin
    assert np.all(pos[~np.asarray(mask)] == 0.0)  # padding untouched


def test_multi_kweight_uq_normalization_and_kw_breakdown(k_grid, harmonic_topo):
    from exafs_inverse.inverse import _Objective, compute_parameter_uncertainties

    fwd = _make_forward(k_grid)
    cfg = InverseConfig(
        n_samples=32, n_eval_samples=64, optimizer="lbfgs", num_steps=60,
        whitened_crn=True, kweights=(1.0, 2.0, 3.0), compute_uq=True,
        window=FFTWindowConfig(rmax=4.8),
    )
    chi_target = _whitened_harmonic_target(fwd, harmonic_topo, k_grid, cfg)

    # Duplicating kweight=2 three times must leave Gauss-Newton uncertainties identical to single kw=2
    w = cfg.window
    obj1 = _Objective(chi_target, k_grid, w, kweights=None)
    obj3 = _Objective(chi_target, k_grid, w, kweights=(2.0, 2.0, 2.0))
    eps = make_eps_bank(harmonic_topo, cfg.n_samples, cfg.seed, whitened=True)
    z, mask = harmonic_topo.atomic_numbers, harmonic_topo.node_mask

    def make_res(obj):
        rfn = obj.residual_fn()

        def r(pv):
            pos = sample_harmonic_clusters(pv[0], pv[1], pv[2], eps, harmonic_topo, cfg.temperature_K)
            chi = k2chi_to_chi(fwd(pos, z, mask), k_grid)
            return rfn(chi, 1.0, 0.0)

        return r

    p0 = jnp.array([A_TRUE + 0.005, K1_TRUE, K2_TRUE])
    uq1 = compute_parameter_uncertainties(make_res(obj1), p0, ["a", "k1", "k2"], 30.0, 1e-2)
    uq3 = compute_parameter_uncertainties(make_res(obj3), p0, ["a", "k1", "k2"], 30.0, 1e-2)
    np.testing.assert_allclose(uq3["param_stderr"], uq1["param_stderr"], rtol=1e-6)
    np.testing.assert_allclose(uq3["corr_matrix"], uq1["corr_matrix"], atol=1e-6)

    # Multi-k-weight fit reports both primary kw2 R-factor and per-k-weight breakdown
    res = optimize_harmonic(
        fwd, chi_target, k_grid, harmonic_topo, init_a=3.66, init_k1=3.0, init_k2=0.5, cfg=cfg
    )
    assert "rfactor_eval_kw2" in res and np.isfinite(res["rfactor_eval_kw2"])
    assert set(res["rfactor_eval_by_kw"]) == {1.0, 2.0, 3.0}
    np.testing.assert_allclose(
        res["rfactor_eval"], np.mean(list(res["rfactor_eval_by_kw"].values())), rtol=1e-6
    )
    np.testing.assert_allclose(res["rfactor_eval_kw2"], res["rfactor_eval_by_kw"][2.0], rtol=1e-6)


def test_enforce_k2_ratio_and_fix_k2_ratio_prevent_unphysical_msrd(k_grid, harmonic_topo):
    fwd = _make_forward(k_grid)
    # Even on a 1st-shell-only [1, 3] A window, enforce_k2_le_k1 caps k2/k1 <= 0.60 -> s1 < s2
    cfg_enf = InverseConfig(
        n_samples=32, n_eval_samples=64, optimizer="lbfgs", num_steps=60,
        whitened_crn=True, enforce_k2_le_k1=True, window=FFTWindowConfig(rmin=1.0, rmax=3.0),
    )
    chi_target = _whitened_harmonic_target(fwd, harmonic_topo, k_grid, cfg_enf)
    res_enf = optimize_harmonic(
        fwd, chi_target, k_grid, harmonic_topo, init_a=3.65, init_k1=1.5, init_k2=1.4, cfg=cfg_enf
    )
    assert res_enf["k2"] <= 0.60 * res_enf["k1"] + 1e-6
    assert res_enf["msrds"][1] < res_enf["msrds"][2]

    # Fixing k2 / k1 removes unidentifiable k2 from the free parameters and UQ
    cfg_fix = InverseConfig(
        n_samples=32, n_eval_samples=64, optimizer="lbfgs", num_steps=60,
        whitened_crn=True, fix_k2_ratio=0.15, compute_uq=True,
        window=FFTWindowConfig(rmin=1.0, rmax=3.0),
    )
    res_fix = optimize_harmonic(
        fwd, chi_target, k_grid, harmonic_topo, init_a=3.65, init_k1=2.5, init_k2=0.5,
        fit_nuisance=True, init_s02=0.95, init_de0=0.0, cfg=cfg_fix,
    )
    assert res_fix["k2_fixed_ratio"] == pytest.approx(0.15)
    assert res_fix["k2"] == pytest.approx(0.15 * res_fix["k1"], rel=1e-6)
    assert res_fix["uq"]["param_names"] == ["a", "k1", "s02", "de0"]
    assert res_fix["msrds"][1] < res_fix["msrds"][2]
    assert res_fix["temperature_K_assumed"] == pytest.approx(300.0)


def test_signed_transverse_breaks_central_spring_msrd_ratio_ceiling(k_grid, harmonic_topo):
    # True target has k1_perp < 0 (Cauchy violation), giving sigma2_2 / sigma2_1 ~ 1.56 (> 1.37)
    fwd = _make_forward(k_grid)
    k1_true, k2_true, kp_true = 1.6, 0.08, -0.14
    true_ms = compute_analytical_msrds(harmonic_topo, k1_true, k2_true, k1_perp=kp_true)
    true_ratio = float(true_ms[2]) / float(true_ms[1])
    assert true_ratio > 1.45

    cfg = InverseConfig(
        n_samples=32, n_eval_samples=128, optimizer="lbfgs", num_steps=100,
        whitened_crn=True, enforce_k2_le_k1=True, fit_transverse=True, two_stage=True,
        window=FFTWindowConfig(rmin=1.0, rmax=4.8),
    )
    eps = make_eps_bank(harmonic_topo, cfg.n_samples, cfg.seed, whitened=True)
    pos = sample_harmonic_clusters(
        A_TRUE, k1_true, k2_true, eps, harmonic_topo, k1_perp=kp_true
    )
    chi_target = _chi_from(fwd, pos, harmonic_topo, k_grid)

    res = optimize_harmonic(
        fwd, chi_target, k_grid, harmonic_topo,
        init_a=3.66, init_k1=2.5, init_k2=0.3, init_k1_perp=0.0, cfg=cfg,
    )
    assert res["k1_perp"] < 0.0
    assert res["msrds"][2] / res["msrds"][1] > 1.39
    assert abs(res["a"] - A_TRUE) < 0.01
    assert res["rfactor_opt"] < 0.01
    assert "c3_1" in res["fitted_shell_stats"]
