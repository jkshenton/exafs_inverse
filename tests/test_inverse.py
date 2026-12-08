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


# ---------------------------------------------------------------------------
# Priors, diagnostics and config guards
# ---------------------------------------------------------------------------


def test_inverse_config_guards_and_warnings():
    with pytest.warns(UserWarning, match="enforce_k2_le_k1 has no effect"):
        InverseConfig(allow_negative_k2=True, enforce_k2_le_k1=True)
    with pytest.warns(UserWarning, match="strongly degenerate"):
        InverseConfig(allow_negative_k2=True, fit_transverse=True)
    with pytest.warns(UserWarning, match="qmc with n_samples=128"):
        InverseConfig(qmc=True, n_samples=128)
    with pytest.raises(ValueError, match="sigma must be positive"):
        InverseConfig(s02_prior=(0.9, 0.0))
    cfg = InverseConfig(s02_prior=[0.9, 0.1], g3_prior=[0, 0.3])
    assert cfg.s02_prior == (0.9, 0.1) and cfg.g3_prior == (0.0, 0.3)
    assert cfg.n_samples == 256 and cfg.n_eval_samples == 1024 and cfg.whitened_crn


def test_prior_penalty_only_for_fitted_parameters():
    from exafs_inverse.inverse import _HarmonicParams, _prior_penalty, _prior_sigmas

    cfg = InverseConfig(
        s02_prior=(0.8, 0.1), g3_prior=(0.0, 0.25), prior_scale=0.01, fit_anharmonic=True
    )
    p = {"s02": 0.9, "anharmonic_g3": 0.5}
    free = _HarmonicParams(cfg, 3.6, 2.0, 0.3, True, 0.9, 0.0)
    expected = 0.01 * (((0.9 - 0.8) / 0.1) ** 2 + (0.5 / 0.25) ** 2)
    assert float(_prior_penalty(p, cfg, free)) == pytest.approx(expected)
    assert _prior_sigmas(cfg, free) == {"s02": 0.1, "anharmonic_g3": 0.25}

    fixed = _HarmonicParams(cfg, 3.6, 2.0, 0.3, False, 0.9, 0.0)  # S0^2 not fitted
    assert float(_prior_penalty(p, cfg, fixed)) == pytest.approx(0.01 * (0.5 / 0.25) ** 2)
    assert _prior_sigmas(cfg, fixed) == {"anharmonic_g3": 0.25}

    plain = InverseConfig()
    assert float(_prior_penalty(p, plain, free)) == 0.0


def test_force_constant_priors_follow_free_parameters():
    from exafs_inverse.inverse import _HarmonicParams, _prior_penalty, _prior_sigmas

    cfg = InverseConfig(k1_prior=(1.8, 0.4), k2_prior=[0.08, 0.04], prior_scale=0.01)
    assert cfg.k1_prior == (1.8, 0.4) and cfg.k2_prior == (0.08, 0.04)
    p = {"k1": 2.2, "k2": 0.0}
    free = _HarmonicParams(cfg, 3.6, 2.0, 0.3, False, 0.9, 0.0)
    expected = 0.01 * (((2.2 - 1.8) / 0.4) ** 2 + ((0.0 - 0.08) / 0.04) ** 2)
    assert float(_prior_penalty(p, cfg, free)) == pytest.approx(expected)
    assert _prior_sigmas(cfg, free) == {"k1": 0.4, "k2": 0.04}

    ratio = InverseConfig(k1_prior=(1.8, 0.4), k2_prior=(0.08, 0.04), prior_scale=0.01, fix_k2_ratio=0.1)
    fixed = _HarmonicParams(ratio, 3.6, 2.0, 0.3, False, 0.9, 0.0)  # k2 tied to k1
    assert _prior_sigmas(ratio, fixed) == {"k1": 0.4}
    with pytest.raises(ValueError, match="sigma must be positive"):
        InverseConfig(k1_prior=(1.8, 0.0))


def test_k1_prior_pulls_fit(k_grid, harmonic_topo):
    fwd = _make_forward(k_grid)
    kw = dict(
        n_samples=32, n_eval_samples=128, optimizer="lbfgs", num_steps=80,
        window=FFTWindowConfig(rmax=4.8),
    )
    cfg0 = InverseConfig(**kw)
    chi_target = _harmonic_target(fwd, harmonic_topo, k_grid, cfg0, 1.0, 1.0)
    fit_kw = dict(init_a=3.66, init_k1=3.0, init_k2=0.5, fit_nuisance=False, init_s02=1.0)
    free = optimize_harmonic(fwd, chi_target, k_grid, harmonic_topo, cfg=cfg0, **fit_kw)
    target_k1 = 0.5 * free["k1"]
    prior_cfg = InverseConfig(
        k1_prior=(target_k1, 0.05 * target_k1), prior_scale=0.05, compute_uq=True, **kw
    )
    pulled = optimize_harmonic(fwd, chi_target, k_grid, harmonic_topo, cfg=prior_cfg, **fit_kw)
    assert pulled["k1"] < free["k1"]
    rep = pulled["uq"]["priors"]["k1"]
    assert rep["mean"] == pytest.approx(target_k1) and 0.0 < rep["shrinkage"] <= 1.0
    assert pulled["uq"]["prior_weight"] > 0.0
    assert pulled["priors"]["k1"] == prior_cfg.k1_prior and pulled["priors"]["k2"] is None
    assert "priors" not in free


def test_s02_prior_pulls_fit_and_rfactor_opt_excludes_penalty(k_grid, harmonic_topo):
    fwd = _make_forward(k_grid)
    kw = dict(
        n_samples=32, n_eval_samples=128, optimizer="lbfgs", num_steps=80,
        window=FFTWindowConfig(rmax=4.8),
    )
    cfg0 = InverseConfig(**kw)
    chi_target = _harmonic_target(fwd, harmonic_topo, k_grid, cfg0, 0.80, 1.0)
    fit_kw = dict(init_a=3.66, init_k1=3.0, init_k2=0.5, fit_nuisance=True, init_s02=0.9)
    free = optimize_harmonic(fwd, chi_target, k_grid, harmonic_topo, cfg=cfg0, **fit_kw)
    prior_cfg = InverseConfig(s02_prior=(1.0, 0.02), prior_scale=0.05, **kw)
    pulled = optimize_harmonic(fwd, chi_target, k_grid, harmonic_topo, cfg=prior_cfg, **fit_kw)

    assert abs(free["s02"] - 0.80) < 0.06
    assert pulled["s02"] > free["s02"] + 0.05  # moves toward the prior mean 1.0
    assert pulled["priors"]["s02"] == (1.0, 0.02)
    assert "priors" not in free
    # objective_opt carries the penalty, rfactor_opt is the plain R-factor
    penalty = 0.05 * ((pulled["s02"] - 1.0) / 0.02) ** 2
    assert penalty > 0.0
    assert pulled["objective_opt"] - pulled["rfactor_opt"] == pytest.approx(penalty, abs=1e-7)
    assert free["objective_opt"] == pytest.approx(free["rfactor_opt"], rel=1e-6)
    assert "diagnostics" in free  # light diagnostics are computed without compute_uq


def test_uq_prior_sigma_tightens_collinear_parameter():
    from exafs_inverse.inverse import compute_parameter_uncertainties

    x = jnp.linspace(0.0, 1.0, 40)

    def resid(p):  # p[0], p[1] almost collinear
        return p[0] * x + p[1] * (x + 0.01 * x**2) - 1.0

    p0 = np.array([0.5, 0.5])
    base = compute_parameter_uncertainties(resid, p0, ["a", "b"], 20.0, 1e-2)
    pri = compute_parameter_uncertainties(
        resid, p0, ["a", "b"], 20.0, 1e-2, prior_sigma={"b": 0.1}
    )
    assert pri["param_stderr"][1] < base["param_stderr"][1]
    assert base["cond_number"] > 1e3 and np.isfinite(pri["cond_number"])


def test_uq_prior_weight_matches_optimiser_and_reports_shrinkage():
    from exafs_inverse.inverse import check_fit_diagnostics, compute_parameter_uncertainties

    x = jnp.linspace(0.0, 1.0, 40)

    def resid(p):
        return p[0] * x + p[1] * x**2 - 1.0

    p0 = np.array([0.5, 0.5])
    kw = dict(prior_sigma={"b": 0.1}, prior_mean={"b": 0.45})
    unit = compute_parameter_uncertainties(resid, p0, ["a", "b"], 20.0, 1e-2, **kw)
    assert unit["prior_weight"] == 1.0
    scaled = compute_parameter_uncertainties(
        resid, p0, ["a", "b"], 20.0, 1e-2, prior_scale=5e-3, signal_power=1.0, **kw
    )
    sigma2 = scaled["sigma2_eff"]
    assert scaled["prior_weight"] == pytest.approx(5e-3 * 20.0 * 1.0 / (2.0 * sigma2))
    rep = scaled["priors"]["b"]
    assert rep["effective_sigma"] == pytest.approx(0.1 / np.sqrt(scaled["prior_weight"]))
    assert rep["z"] == pytest.approx((0.5 - 0.45) / rep["effective_sigma"])
    assert 0.0 < rep["shrinkage"] <= 1.0
    stiff = compute_parameter_uncertainties(
        resid, p0, ["a", "b"], 20.0, 1e-2, prior_scale=5.0, signal_power=1.0, **kw
    )
    assert stiff["priors"]["b"]["shrinkage"] > rep["shrinkage"]  # stronger prior: data learns less
    assert stiff["param_stderr"][1] < scaled["param_stderr"][1]

    flagged = check_fit_diagnostics(["a", "b"], p0, prior_report={"b": {**rep, "shrinkage": 0.95}})
    assert any("b is prior-dominated" in m for m in flagged)
    assert not any("prior-dominated" in m for m in check_fit_diagnostics(
        ["a", "b"], p0, prior_report={"b": {**rep, "shrinkage": 0.3}}
    ))


def test_cli_forwards_fixed_ratios_and_window(monkeypatch):
    from exafs_inverse import inverse

    seen = {}

    def fake_case_b(checkpoint, exp_path, n_cells, cfg, **kw):
        seen["cfg"] = cfg
        return {"default": {}}

    monkeypatch.setattr(inverse, "run_test_case_b", fake_case_b)
    inverse.main([
        "--checkpoint", "x.eqx", "--case", "b", "--exp-path", "y.dat",
        "--fix-k2-ratio", "0.045", "--fix-k1-perp-ratio", "-0.04",
        "--kmin", "3.5", "--kmax", "17", "--dk", "3",
        "--k1-prior", "1.8", "0.36", "--k2-prior", "0.08", "0.016", "--prior-scale", "0.001",
    ])
    cfg = seen["cfg"]
    assert (cfg.fix_k2_ratio, cfg.fix_k1_perp_ratio) == (0.045, -0.04)
    assert (cfg.window.kmin, cfg.window.kmax, cfg.window.dk) == (3.5, 17.0, 3.0)
    assert cfg.k1_prior == (1.8, 0.36) and cfg.k2_prior == (0.08, 0.016) and cfg.prior_scale == 0.001
    assert cfg.window.rmax == 3.0

    inverse.main(["--checkpoint", "x.eqx", "--case", "b", "--exp-path", "y.dat"])
    assert seen["cfg"].fix_k2_ratio is None and seen["cfg"].window.kmax == 18.0


def test_fit_diagnostics_new_warnings():
    from exafs_inverse.inverse import check_fit_diagnostics

    msgs = check_fit_diagnostics(
        ["a", "k1", "k2"], [3.6, 2.0, 0.3], msrds={1: 0.008, 2: 0.019},
        cond_number=1e6, window_rmax=3.0, k2_free=True, rfactor_opt=0.001, rfactor_eval=0.004,
    )
    text = "\n".join(msgs)
    assert "sigma2_2 / sigma2_1" in text
    assert "k2 is free on a first-shell window" in text
    assert "ill-conditioned" in text
    assert "possible CRN overfitting" in text and "increase n_samples" in text
    ok = check_fit_diagnostics(
        ["a", "k1", "k2"], [3.6, 2.0, 0.3], msrds={1: 0.008, 2: 0.011},
        cond_number=10.0, window_rmax=4.8, k2_free=True,
    )
    assert ok == []
    # k2 free on a 1st-shell window is only flagged for rmax <= 3.2
    assert not any("first-shell" in m for m in check_fit_diagnostics(
        ["k2"], [0.3], window_rmax=4.8, k2_free=True))


def test_fix_k1_perp_ratio_and_msrd_uncertainty(k_grid, harmonic_topo):
    fwd = _make_forward(k_grid)
    cfg = InverseConfig(
        n_samples=32, n_eval_samples=64, optimizer="lbfgs", num_steps=40, compute_uq=True,
        fit_transverse=True, fix_k2_ratio=0.1, fix_k1_perp_ratio=-0.08,
        window=FFTWindowConfig(rmax=3.0),
    )
    chi_target = _harmonic_target(fwd, harmonic_topo, k_grid, cfg)
    res = optimize_harmonic(
        fwd, chi_target, k_grid, harmonic_topo, init_a=3.65, init_k1=2.0, init_k2=0.3,
        fit_nuisance=True, init_s02=0.95, cfg=cfg,
    )
    assert res["k1_perp_fixed_ratio"] == pytest.approx(-0.08)
    assert res["k1_perp"] == pytest.approx(-0.08 * res["k1"], rel=1e-6)
    uq = res["uq"]
    assert uq["param_names"] == ["a", "k1", "s02", "de0"]  # k2 and k1_perp both fixed
    assert set(uq["msrd_stderr"]) == {1, 2} and set(uq["msrd_rel_stderr"]) == {1, 2}
    assert all(v > 0 for v in uq["msrd_stderr"].values())
    assert np.isfinite(uq["cond_number"])
    assert res["diagnostics"] == uq["diagnostics"]


def test_carry_over_springs_keeps_negative_k2_and_k1_perp():
    from exafs_inverse.inverse import _carry_over_springs

    ext = {"k1": 2.0, "k2": -0.3, "k1_perp": -0.2}
    plain = _carry_over_springs(InverseConfig(), ext)
    assert plain == {"fix_k2_ratio": 0.01}  # negative k2 / k1 clipped without allow_negative_k2

    signed = _carry_over_springs(InverseConfig(allow_negative_k2=True, fit_transverse=True), ext)
    assert signed["fix_k2_ratio"] == pytest.approx(-0.15)
    assert signed["fix_k1_perp_ratio"] == pytest.approx(-0.1)
    # not carried over when k1_perp was not fitted, or the user already fixed it
    assert "fix_k1_perp_ratio" not in _carry_over_springs(InverseConfig(allow_negative_k2=True), ext)
    pre = InverseConfig(fit_transverse=True, fix_k1_perp_ratio=-0.05)
    assert "fix_k1_perp_ratio" not in _carry_over_springs(pre, ext)


def test_warn_window_vs_data_range():
    from exafs_inverse.inverse import _warn_window_vs_data

    w = FFTWindowConfig(kmax=18.0, dk=4.0)  # taper reaches k = 20
    with pytest.warns(UserWarning, match="zero-padded"):
        _warn_window_vs_data(w, 19.13)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_window_vs_data(w, 20.0)


@pytest.mark.parametrize("qmc", [False, True])
def test_resample_each_step_uses_whitened_bank(k_grid, einstein_topo, monkeypatch, qmc):
    import exafs_inverse.inverse as inv

    calls = []
    real = inv.make_whitened_eps_bank

    def spy(n_samples, n_atoms, seed=0, dtype=None, qmc=False):
        calls.append(seed)
        return real(n_samples, n_atoms, seed, dtype=dtype, qmc=qmc)

    monkeypatch.setattr(inv, "make_whitened_eps_bank", spy)
    fwd = _make_forward(k_grid)
    cfg = InverseConfig(
        n_samples=8, n_eval_samples=16, resample_each_step=True, optimizer="adam",
        num_steps=4, lr=5e-2, whitened_crn=True, qmc=qmc,
    )
    chi_target = _chi_from(
        fwd,
        sample_einstein_clusters(
            3.61, 0.1, make_eps_bank(einstein_topo, 8, 0), einstein_topo
        ),
        einstein_topo, k_grid,
    )
    res = optimize_einstein(fwd, chi_target, k_grid, einstein_topo, cfg=cfg)
    assert np.isfinite(res["rfactor_eval"])
    # two fixed banks (opt + eval) plus one fresh whitened bank per step, each with a new seed
    assert len(calls) == 2 + cfg.num_steps
    assert len(set(calls[2:])) == cfg.num_steps
