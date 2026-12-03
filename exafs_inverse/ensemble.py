"""Differentiable thermal ensembles: Einstein (Stage 1) and harmonic FCC (Stage 2)."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

KB_EV_PER_K = 8.617333262e-5
SHELL_DISTANCES_UNIT = {1: 1.0 / np.sqrt(2.0), 2: 1.0, 3: np.sqrt(1.5), 4: np.sqrt(2.0)}
SHELL_COUNTS = {1: 12, 2: 6, 3: 24, 4: 12}
FCC_BASIS = np.array(
    [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]
)


# ---------------------------------------------------------------------------
# Positive parameter transforms
# ---------------------------------------------------------------------------


def to_positive(raw: jnp.ndarray, min_val: float = 1e-4) -> jnp.ndarray:
    return jax.nn.softplus(raw) + min_val


def from_positive(val: float | jnp.ndarray, min_val: float = 1e-4) -> jnp.ndarray:
    y = jnp.asarray(val) - min_val
    # inverse softplus: log(expm1(y)) = y + log1p(-exp(-y))
    return y + jnp.log(-jnp.expm1(-y))


# ---------------------------------------------------------------------------
# Degenerate-safe differentiable pseudo-inverse square root
# ---------------------------------------------------------------------------


def _effective_tol(w: jnp.ndarray, tol: float) -> jnp.ndarray:
    # In float32 the numerical null space of H sits at ~eps*|H|, far above 1e-8.
    eps = jnp.finfo(w.dtype).eps
    return jnp.maximum(tol, 100.0 * eps * jnp.max(jnp.abs(w)))


def _pinv_sqrt_forward(H: jnp.ndarray, tol: float):
    w, V = jnp.linalg.eigh(H)
    mask = w > _effective_tol(w, tol)
    f_w = jnp.where(mask, jax.lax.rsqrt(jnp.where(mask, w, 1.0)), 0.0)
    S = (V * f_w[None, :]) @ V.T
    return S, (w, V, mask, f_w)


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def symmetric_pinv_sqrt(H: jnp.ndarray, tol: float = 1e-8) -> jnp.ndarray:
    """Symmetric ``H^{+1/2} = V diag(f(w)) V^T`` with ``f = w^{-1/2}`` above ``tol``, else 0.

    The VJP uses the Daleckii-Krein formula (divided-difference Loewner matrix),
    which is finite for degenerate eigenvalues. Couplings between the null space
    and the range are dropped: valid when the null space is independent of the
    differentiated parameters (translational modes of a spring network).
    """
    return _pinv_sqrt_forward(H, tol)[0]


def _pinv_sqrt_fwd(H, tol):
    return _pinv_sqrt_forward(H, tol)


def _pinv_sqrt_bwd(tol, res, g):
    w, V, mask, f_w = res
    g_sym = 0.5 * (g + g.T)
    G_eig = V.T @ g_sym @ V

    w_safe = jnp.where(mask, w, 1.0)
    wi, wj = w_safe[:, None], w_safe[None, :]
    fi, fj = f_w[:, None], f_w[None, :]
    diff = wi - wj
    scale = jnp.maximum(1.0, jnp.maximum(jnp.abs(wi), jnp.abs(wj)))
    deg_rtol = max(1e-7, float(np.sqrt(np.finfo(np.dtype(w.dtype)).eps)))
    degenerate = jnp.abs(diff) <= deg_rtol * scale

    divided = (fi - fj) / jnp.where(degenerate, 1.0, diff)
    w_mid = 0.5 * (wi + wj)
    derivative = -0.5 * w_mid**-1.5
    K = jnp.where(degenerate, derivative, divided)
    K = jnp.where(mask[:, None] & mask[None, :], K, 0.0)

    dH = V @ (K * G_eig) @ V.T
    return (0.5 * (dH + dH.T),)


symmetric_pinv_sqrt.defvjp(_pinv_sqrt_fwd, _pinv_sqrt_bwd)


# ---------------------------------------------------------------------------
# Quantum (Bose-Einstein) covariance square root
# ---------------------------------------------------------------------------

_HBAR_EV_S = 6.582119569e-16
_AMU_KG = 1.66053906660e-27
_EV_J = 1.602176634e-19
# hbar * sqrt(eV / (A^2 amu)) in eV: hbar*omega = HBAR_EV_ANG_SQRT_AMU * sqrt(lambda), lambda in eV/(A^2 amu)
HBAR_EV_ANG_SQRT_AMU = float(_HBAR_EV_S * np.sqrt(_EV_J / (1e-20 * _AMU_KG)))


def _quantum_x(w_safe: jnp.ndarray, temperature_K: float) -> jnp.ndarray:
    return HBAR_EV_ANG_SQRT_AMU * jnp.sqrt(w_safe) / (2.0 * KB_EV_PER_K * temperature_K)


def _quantum_f(w: jnp.ndarray, mask: jnp.ndarray, temperature_K: float) -> jnp.ndarray:
    """sqrt of the mass-weighted mode variance c / (2 sqrt(w) tanh(x)), zero on the null space."""
    w_safe = jnp.where(mask, w, 1.0)
    x = _quantum_x(w_safe, temperature_K)
    v = HBAR_EV_ANG_SQRT_AMU / (2.0 * jnp.sqrt(w_safe) * jnp.tanh(x))
    return jnp.where(mask, jnp.sqrt(v), 0.0)


def _quantum_fprime(w_safe: jnp.ndarray, temperature_K: float) -> jnp.ndarray:
    x = _quantum_x(w_safe, temperature_K)
    xc = jnp.minimum(x, 20.0)
    t = jnp.where(x > 20.0, 0.0, 2.0 * xc / jnp.sinh(2.0 * xc))
    v = HBAR_EV_ANG_SQRT_AMU / (2.0 * jnp.sqrt(w_safe) * jnp.tanh(x))
    f = jnp.sqrt(v)
    return -f / (4.0 * w_safe) * (1.0 + t)


def _quantum_sqrt_forward(D: jnp.ndarray, temperature_K: float, tol: float):
    w, V = jnp.linalg.eigh(D)
    mask = w > _effective_tol(w, tol)
    f_w = _quantum_f(w, mask, temperature_K)
    S = (V * f_w[None, :]) @ V.T
    return S, (w, V, mask, f_w)


@partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def _symmetric_quantum_sqrt(D: jnp.ndarray, temperature_K: float, tol: float = 1e-8) -> jnp.ndarray:
    """``V diag(f(w)) V^T`` with ``f(w)^2 = hbar/(2 sqrt(w)) coth(hbar sqrt(w)/(2 kB T))`` above ``tol``."""
    return _quantum_sqrt_forward(D, temperature_K, tol)[0]


def _quantum_sqrt_fwd(D, temperature_K, tol):
    return _quantum_sqrt_forward(D, temperature_K, tol)


def _quantum_sqrt_bwd(temperature_K, tol, res, g):
    w, V, mask, f_w = res
    g_sym = 0.5 * (g + g.T)
    G_eig = V.T @ g_sym @ V

    w_safe = jnp.where(mask, w, 1.0)
    wi, wj = w_safe[:, None], w_safe[None, :]
    fi, fj = f_w[:, None], f_w[None, :]
    diff = wi - wj
    scale = jnp.maximum(jnp.abs(wi), jnp.abs(wj))
    deg_rtol = max(1e-7, float(np.sqrt(np.finfo(np.dtype(w.dtype)).eps)))
    degenerate = jnp.abs(diff) <= deg_rtol * scale

    divided = (fi - fj) / jnp.where(degenerate, 1.0, diff)
    derivative = _quantum_fprime(0.5 * (wi + wj), temperature_K)
    K = jnp.where(degenerate, derivative, divided)
    K = jnp.where(mask[:, None] & mask[None, :], K, 0.0)

    dD = V @ (K * G_eig) @ V.T
    return (0.5 * (dD + dD.T),)


_symmetric_quantum_sqrt.defvjp(_quantum_sqrt_fwd, _quantum_sqrt_bwd)


def _expand_mass(mass_amu, n_atoms: int) -> jnp.ndarray:
    m = jnp.asarray(mass_amu, dtype=float)
    if m.ndim == 0:
        return jnp.full((3 * n_atoms,), m)
    if m.shape == (n_atoms,):
        return jnp.repeat(m, 3)
    if m.shape == (3 * n_atoms,):
        return m
    raise ValueError(f"mass_amu must be scalar, ({n_atoms},) or ({3 * n_atoms},); got {m.shape}")


def symmetric_pinv_quantum_sqrt(
    H: jnp.ndarray, temperature_K: float, mass_amu=63.546, tol: float = 1e-8
) -> jnp.ndarray:
    """``S`` with ``S S^T = M^{-1/2} v(M^{-1/2} H M^{-1/2}) M^{-1/2}``, the quantum covariance (A^2).

    ``H`` is in eV/A^2 and ``mass_amu`` is a scalar or per-atom array (amu).
    """
    m3 = _expand_mass(mass_amu, H.shape[0] // 3)
    minv = 1.0 / jnp.sqrt(m3)
    D = H * minv[:, None] * minv[None, :]
    return minv[:, None] * _symmetric_quantum_sqrt(D, temperature_K, tol)


def _sqrt_covariance_from_hessian(
    H: jnp.ndarray, temperature_K: float, quantum: bool, mass_amu, tol: float
) -> jnp.ndarray:
    if quantum:
        return symmetric_pinv_quantum_sqrt(H, temperature_K, mass_amu, tol)
    return jnp.sqrt(KB_EV_PER_K * temperature_K) * symmetric_pinv_sqrt(H, tol)


def _is_zero(x) -> bool:
    return isinstance(x, (int, float)) and x == 0


def make_whitened_eps_bank(
    n_samples: int, n_atoms: int, seed: int = 0, dtype=None, qmc: bool = False
) -> jnp.ndarray:
    """Antithetic standard-normal bank with exactly zero mean and unit variance per coordinate.

    With ``qmc=True``, the base half-bank is drawn from a scrambled Sobol sequence (when
    ``n_samples // 2`` is a power of two; Latin hypercube otherwise) mapped via the inverse
    normal CDF, reducing Monte Carlo variance at larger banks (e.g. ``n_samples >= 128``).
    """
    if n_samples < 2 or n_samples % 2 != 0:
        raise ValueError("n_samples must be an even integer >= 2")
    half = n_samples // 2
    kwargs = {} if dtype is None else {"dtype": dtype}
    if qmc:
        from scipy.stats import norm
        from scipy.stats.qmc import LatinHypercube, Sobol

        dim = 3 * n_atoms
        if half & (half - 1) == 0:
            u = Sobol(d=dim, scramble=True, seed=seed).random_base2(half.bit_length() - 1)
        else:
            u = LatinHypercube(d=dim, seed=seed).random(half)
        z_np = norm.ppf(np.clip(u, 1e-6, 1.0 - 1e-6)).reshape(half, n_atoms, 3)
        z = jnp.asarray(z_np, **kwargs)
    else:
        z = jax.random.normal(jax.random.PRNGKey(seed), (half, n_atoms, 3), **kwargs)
    raw = jnp.concatenate([z, -z], axis=0)
    std = jnp.sqrt(jnp.mean(raw**2, axis=0, keepdims=True) + 1e-12)
    return raw / std


def hessian_stability_penalty(
    H: jnp.ndarray, min_eig: float | jnp.ndarray = 1e-2, n_zero_modes: int = 3
) -> jnp.ndarray:
    """Smooth quadratic barrier ``sum(relu(min_eig - w[n_zero_modes:])^2)`` against soft modes.

    Zero whenever all non-translational eigenvalues exceed ``min_eig``; safe under reverse-mode AD
    even at degenerate eigenvalues because the penalty depends symmetrically on eigenvalues only.
    """
    w = jnp.linalg.eigvalsh(0.5 * (H + H.T))
    deficit = jax.nn.relu(min_eig - w[n_zero_modes:])
    return jnp.sum(deficit**2)


def _apply_anharmonic_warp(
    dr_cluster: jnp.ndarray, ref_offsets: jnp.ndarray, node_mask: jnp.ndarray, g3
) -> jnp.ndarray:
    """Re-centred quadratic skew of the radial displacement: x -> x + g3 (x^2 - <x^2>)."""
    nrm = jnp.linalg.norm(ref_offsets, axis=-1, keepdims=True)
    u_hat = ref_offsets / jnp.where(nrm > 0, nrm, 1.0)
    valid = node_mask & (nrm[:, 0] > 0)
    x = jnp.sum(dr_cluster * u_hat[None], axis=-1)
    x2 = x**2
    dx = g3 * (x2 - jnp.mean(x2, axis=0, keepdims=True)) * valid[None, :]
    return dr_cluster + dx[..., None] * u_hat[None]


def reweighted_ensemble_k2chi(
    k2chi_samples: jnp.ndarray,
    energies_target: jnp.ndarray,
    log_q_proposal: jnp.ndarray,
    temperature_K: float = 300.0,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Self-normalised importance-weighted mean of stored ``k^2 chi`` samples and its ESS."""
    beta = 1.0 / (KB_EV_PER_K * temperature_K)
    log_w = -beta * energies_target - log_q_proposal
    log_w = log_w - jnp.max(log_w)
    w = jax.nn.softmax(log_w)
    mean = jnp.sum(w[:, None] * k2chi_samples, axis=0)
    ess = 1.0 / jnp.sum(w**2)
    return mean, ess


# ---------------------------------------------------------------------------
# Stage 1: uncorrelated Einstein smoke test
# ---------------------------------------------------------------------------


@dataclass
class EinsteinTopology:
    base_unit_coords: jnp.ndarray
    atomic_numbers: jnp.ndarray
    node_mask: jnp.ndarray
    n_valid: int


def build_einstein_topology(
    r_cluster_ref: float = 6.0,
    a_ref: float = 3.6115,
    max_nodes: int = 96,
    atomic_number: int = 29,
) -> EinsteinTopology:
    r_unit = r_cluster_ref / a_ref
    n_range = int(np.ceil(r_unit)) + 1
    cells = np.array(list(itertools.product(range(-n_range, n_range + 1), repeat=3)), float)
    pts = (cells[:, None, :] + FCC_BASIS[None, :, :]).reshape(-1, 3)
    dist = np.linalg.norm(pts, axis=1)
    keep = dist <= r_unit + 1e-9
    pts, dist = pts[keep], dist[keep]
    order = np.argsort(np.round(dist, 6), kind="stable")
    pts = pts[order]
    n_valid = len(pts)
    if n_valid > max_nodes:
        raise ValueError(f"cluster has {n_valid} atoms > max_nodes={max_nodes}")
    assert np.allclose(pts[0], 0.0)

    coords = np.zeros((max_nodes, 3))
    coords[:n_valid] = pts
    numbers = np.zeros(max_nodes, dtype=np.int32)
    numbers[:n_valid] = atomic_number
    mask = np.zeros(max_nodes, dtype=bool)
    mask[:n_valid] = True
    return EinsteinTopology(
        base_unit_coords=jnp.asarray(coords),
        atomic_numbers=jnp.asarray(numbers, dtype=jnp.int32),
        node_mask=jnp.asarray(mask),
        n_valid=n_valid,
    )


def sample_einstein_clusters(
    a: jnp.ndarray,
    sigma_atom: jnp.ndarray,
    eps: jnp.ndarray,
    topology: EinsteinTopology,
) -> jnp.ndarray:
    pos = a * topology.base_unit_coords[None, :, :] + sigma_atom * eps
    pos = pos - pos[:, 0:1, :]
    return pos * topology.node_mask[None, :, None]


# ---------------------------------------------------------------------------
# Stage 2: correlated periodic harmonic spring network on FCC
# ---------------------------------------------------------------------------


@dataclass
class HarmonicFCCTopology:
    n_cells: int
    n_atoms: int
    max_nodes: int
    unit_positions: jnp.ndarray
    H1_unit: jnp.ndarray
    H2_unit: jnp.ndarray
    H1_perp_unit: jnp.ndarray
    H2_perp_unit: jnp.ndarray
    cluster_atom_indices: jnp.ndarray
    cluster_unit_offsets: jnp.ndarray
    atomic_numbers: jnp.ndarray
    node_mask: jnp.ndarray
    shell_pairs: dict[int, tuple[jnp.ndarray, jnp.ndarray]] = field(default_factory=dict)


def _minimum_image(d: np.ndarray, box: float) -> np.ndarray:
    return d - box * np.round(d / box)


def _spring_hessian(
    rel: np.ndarray, target: float, perp: bool = False
) -> tuple[np.ndarray, int]:
    """Unit-stiffness Hessian of all undirected bonds at distance ``target`` (unit-a).

    ``perp=True`` uses the transverse bond block ``I - u u^T`` instead of ``u u^T``.
    """
    n = len(rel)
    dist = np.linalg.norm(rel, axis=-1)
    ii, jj = np.nonzero(np.triu(np.abs(dist - target) < 1e-6, k=1))
    H = np.zeros((3 * n, 3 * n))
    for i, j in zip(ii, jj):
        u = rel[i, j] / dist[i, j]
        B = np.eye(3) - np.outer(u, u) if perp else np.outer(u, u)
        H[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] += B
        H[3 * j : 3 * j + 3, 3 * j : 3 * j + 3] += B
        H[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] -= B
        H[3 * j : 3 * j + 3, 3 * i : 3 * i + 3] -= B
    return H, len(ii)


def build_fcc_harmonic_topology(
    n_cells: int = 3,
    r_cluster_ref: float = 6.0,
    a_ref: float = 3.6115,
    max_nodes: int = 96,
    atomic_number: int = 29,
) -> HarmonicFCCTopology:
    if n_cells < 3:
        raise ValueError("n_cells >= 3 is required for exact minimum-image shells 1-4")

    cells = np.array(list(itertools.product(range(n_cells), repeat=3)), float)
    pos = (cells[:, None, :] + FCC_BASIS[None, :, :]).reshape(-1, 3)
    n_atoms = len(pos)
    assert n_atoms == 4 * n_cells**3
    box = float(n_cells)

    rel = _minimum_image(pos[None, :, :] - pos[:, None, :], box)  # rel[i, j] = r_j - r_i
    H1, n_bonds1 = _spring_hessian(rel, SHELL_DISTANCES_UNIT[1])
    H2, n_bonds2 = _spring_hessian(rel, SHELL_DISTANCES_UNIT[2])
    H1p, _ = _spring_hessian(rel, SHELL_DISTANCES_UNIT[1], perp=True)
    H2p, _ = _spring_hessian(rel, SHELL_DISTANCES_UNIT[2], perp=True)
    assert n_bonds1 == 6 * n_atoms and n_bonds2 == 3 * n_atoms
    assert np.isclose(np.trace(H1), 12 * n_atoms) and np.isclose(np.trace(H2), 6 * n_atoms)

    # absorber-centred cluster from all periodic images with shifts in {-1, 0, 1}^3
    r_unit = r_cluster_ref / a_ref
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)), float) * box
    vec = (pos[None, :, :] + shifts[:, None, :] - pos[0][None, None, :]).reshape(-1, 3)
    atom_idx = np.tile(np.arange(n_atoms), len(shifts))
    dist = np.linalg.norm(vec, axis=1)
    keep = dist <= r_unit + 1e-9
    vec, atom_idx, dist = vec[keep], atom_idx[keep], dist[keep]
    order = np.argsort(np.round(dist, 6), kind="stable")
    vec, atom_idx = vec[order], atom_idx[order]
    n_valid = len(vec)
    if n_valid > max_nodes:
        raise ValueError(f"cluster has {n_valid} atoms > max_nodes={max_nodes}")
    assert atom_idx[0] == 0 and np.allclose(vec[0], 0.0)

    cluster_idx = np.zeros(max_nodes, dtype=np.int32)
    cluster_idx[:n_valid] = atom_idx
    offsets = np.zeros((max_nodes, 3))
    offsets[:n_valid] = vec
    numbers = np.zeros(max_nodes, dtype=np.int32)
    numbers[:n_valid] = atomic_number
    mask = np.zeros(max_nodes, dtype=bool)
    mask[:n_valid] = True

    shell_pairs = {}
    d0 = np.linalg.norm(rel[0], axis=-1)
    for m, target in SHELL_DISTANCES_UNIT.items():
        js = np.nonzero(np.abs(d0 - target) < 1e-6)[0]
        assert len(js) == SHELL_COUNTS[m]
        u_hat = rel[0, js] / d0[js, None]
        shell_pairs[m] = (jnp.asarray(js, dtype=jnp.int32), jnp.asarray(u_hat))

    return HarmonicFCCTopology(
        n_cells=n_cells,
        n_atoms=n_atoms,
        max_nodes=max_nodes,
        unit_positions=jnp.asarray(pos),
        H1_unit=jnp.asarray(H1),
        H2_unit=jnp.asarray(H2),
        H1_perp_unit=jnp.asarray(H1p),
        H2_perp_unit=jnp.asarray(H2p),
        cluster_atom_indices=jnp.asarray(cluster_idx, dtype=jnp.int32),
        cluster_unit_offsets=jnp.asarray(offsets),
        atomic_numbers=jnp.asarray(numbers, dtype=jnp.int32),
        node_mask=jnp.asarray(mask),
        shell_pairs=shell_pairs,
    )


def build_hessian(
    topology: HarmonicFCCTopology,
    k1: jnp.ndarray,
    k2: jnp.ndarray,
    k1_perp: jnp.ndarray | float = 0.0,
    k2_perp: jnp.ndarray | float = 0.0,
) -> jnp.ndarray:
    H = k1 * topology.H1_unit + k2 * topology.H2_unit
    if not (_is_zero(k1_perp) and _is_zero(k2_perp)):
        H = H + k1_perp * topology.H1_perp_unit + k2_perp * topology.H2_perp_unit
    return H


def compute_sqrt_covariance(
    topology: HarmonicFCCTopology,
    k1: jnp.ndarray,
    k2: jnp.ndarray,
    temperature_K: float = 300.0,
    tol: float = 1e-8,
    k1_perp: jnp.ndarray | float = 0.0,
    k2_perp: jnp.ndarray | float = 0.0,
    quantum: bool = False,
    mass_amu=63.546,
) -> jnp.ndarray:
    """``S`` with ``S S^T = kB T H^+`` (classical) or the Bose-Einstein covariance (``quantum``)."""
    H = build_hessian(topology, k1, k2, k1_perp, k2_perp)
    return _sqrt_covariance_from_hessian(H, temperature_K, quantum, mass_amu, tol)


def sample_harmonic_clusters(
    a: jnp.ndarray,
    k1: jnp.ndarray,
    k2: jnp.ndarray,
    eps: jnp.ndarray,
    topology: HarmonicFCCTopology,
    temperature_K: float = 300.0,
    k1_perp: jnp.ndarray | float = 0.0,
    k2_perp: jnp.ndarray | float = 0.0,
    quantum: bool = False,
    mass_amu=63.546,
    anharmonic_g3: jnp.ndarray | float = 0.0,
) -> jnp.ndarray:
    S_mat = compute_sqrt_covariance(
        topology, k1, k2, temperature_K, k1_perp=k1_perp, k2_perp=k2_perp,
        quantum=quantum, mass_amu=mass_amu,
    )
    n_s = eps.shape[0]
    dr = (eps.reshape(n_s, -1) @ S_mat.T).reshape(n_s, topology.n_atoms, 3)
    dr_cluster = dr[:, topology.cluster_atom_indices, :] - dr[:, 0:1, :]
    if not _is_zero(anharmonic_g3):
        dr_cluster = _apply_anharmonic_warp(
            dr_cluster, topology.cluster_unit_offsets, topology.node_mask, anharmonic_g3
        )
    pos = a * topology.cluster_unit_offsets[None, :, :] + dr_cluster
    return pos * topology.node_mask[None, :, None]


def _shell_msrds(Sigma, n_atoms, shell_pairs) -> dict[int, jnp.ndarray]:
    Sigma = Sigma.reshape(n_atoms, 3, n_atoms, 3)
    S00 = Sigma[0, :, 0, :]
    out = {}
    for m, (js, u_hat) in shell_pairs.items():
        Sjj = Sigma[js, :, js, :]
        S0j = Sigma[0, :, js, :]
        M = S00[None] + Sjj - S0j - jnp.swapaxes(S0j, -1, -2)
        out[m] = jnp.mean(jnp.einsum("pi,pij,pj->p", u_hat, M, u_hat))
    return out


def compute_analytical_msrds(
    topology: HarmonicFCCTopology,
    k1: jnp.ndarray,
    k2: jnp.ndarray,
    temperature_K: float = 300.0,
    k1_perp: jnp.ndarray | float = 0.0,
    k2_perp: jnp.ndarray | float = 0.0,
    quantum: bool = False,
    mass_amu=63.546,
) -> dict[int, jnp.ndarray]:
    S_mat = compute_sqrt_covariance(
        topology, k1, k2, temperature_K, k1_perp=k1_perp, k2_perp=k2_perp,
        quantum=quantum, mass_amu=mass_amu,
    )
    return _shell_msrds(S_mat @ S_mat.T, topology.n_atoms, topology.shell_pairs)


def compute_cluster_shell_cumulants(
    pos_batch: jnp.ndarray | np.ndarray,
    topology: HarmonicFCCTopology,
) -> dict[str, float]:
    """Empirical 1st/2nd-shell radial moments (mean, variance, C3, skewness) of sampled clusters."""
    pos = np.asarray(pos_batch, dtype=np.float64)
    offsets = np.asarray(topology.cluster_unit_offsets, dtype=np.float64)
    mask = np.asarray(topology.node_mask, dtype=bool)
    d0 = np.linalg.norm(offsets, axis=-1)
    out: dict[str, float] = {}
    for m in (1, 2):
        sel = np.nonzero(mask & (np.abs(d0 - SHELL_DISTANCES_UNIT[m]) < 1e-5))[0]
        if sel.size == 0:
            continue
        r = np.linalg.norm(pos[:, sel, :], axis=-1).ravel()
        mean = float(np.mean(r))
        dev = r - mean
        var = float(np.mean(dev**2))
        c3 = float(np.mean(dev**3))
        out[f"r{m}_mean"] = mean
        out[f"sigma2_{m}"] = var
        out[f"c3_{m}"] = c3
        out[f"skew_{m}"] = float(c3 / (var**1.5 + 1e-30))
    return out


# ---------------------------------------------------------------------------
# General crystals / nanoparticles from ASE atoms
# ---------------------------------------------------------------------------


@dataclass
class CrystalSpringTopology:
    n_atoms: int
    max_nodes: int
    absorber_index: int
    periodic: bool
    n_shells: int
    shell_distances: np.ndarray
    masses_amu: jnp.ndarray
    H_par_units: tuple
    H_perp_units: tuple
    cluster_atom_indices: jnp.ndarray
    cluster_ref_offsets: jnp.ndarray
    atomic_numbers: jnp.ndarray
    node_mask: jnp.ndarray
    shell_pairs: dict[int, tuple[jnp.ndarray, jnp.ndarray]] = field(default_factory=dict)


_SHELL_EPS = 1e-5


def _group_shells(dists: np.ndarray, rtol: float) -> np.ndarray:
    """Representative (smallest) distance of each shell; a shell spans ``[rep, rep (1 + rtol)]``."""
    starts: list[float] = []
    for d in np.unique(np.round(dists, 5)):
        if not starts or d > starts[-1] * (1.0 + rtol) + _SHELL_EPS:
            starts.append(float(d))
    return np.asarray(starts)


def _shell_index(dist: np.ndarray, starts: np.ndarray, rtol: float) -> np.ndarray:
    """1-based shell index of each distance, 0 if outside every shell."""
    if len(starts) == 0:
        return np.zeros(np.shape(dist), dtype=int)
    idx = np.searchsorted(starts - _SHELL_EPS, dist, side="right")
    rep = starts[np.maximum(idx - 1, 0)]
    ok = (idx >= 1) & (dist <= rep * (1.0 + rtol) + _SHELL_EPS)
    return np.where(ok, idx, 0)


def _shell_dict(k) -> dict[int, jnp.ndarray]:
    if isinstance(k, dict):
        return {int(m): v for m, v in k.items()}
    arr = jnp.atleast_1d(jnp.asarray(k))
    return {i + 1: arr[i] for i in range(arr.shape[0])}


def _cell_half_height(cell: np.ndarray) -> float:
    vol = abs(np.linalg.det(cell))
    heights = [vol / np.linalg.norm(np.cross(cell[(i + 1) % 3], cell[(i + 2) % 3])) for i in range(3)]
    return 0.5 * min(heights)


def build_crystal_topology(
    atoms,
    n_cells: int = 3,
    absorber_index: int = 0,
    periodic: bool = True,
    r_cluster_ref: float = 6.0,
    max_nodes: int = 96,
    max_shells: int = 4,
    shell_rtol: float = 0.10,
) -> CrystalSpringTopology:
    atoms_s = atoms.repeat((n_cells, n_cells, n_cells)) if (periodic and n_cells > 1) else atoms.copy()
    pos = np.asarray(atoms_s.get_positions(), dtype=float)
    n = len(pos)

    if periodic:
        cell = np.asarray(atoms_s.get_cell(), dtype=float)
        frac = pos @ np.linalg.inv(cell)
        dfrac = frac[None, :, :] - frac[:, None, :]
        dfrac -= np.round(dfrac)
        rel = dfrac @ cell
    else:
        rel = pos[None, :, :] - pos[:, None, :]
    dist = np.linalg.norm(rel, axis=-1)

    pair_d = dist[np.triu_indices(n, k=1)]
    if periodic:
        d_lim = _cell_half_height(cell)
        pair_d = pair_d[pair_d < d_lim - 1e-6]
    starts = _group_shells(pair_d, shell_rtol)[:max_shells]
    n_shells = len(starts)
    if n_shells == 0:
        raise ValueError("no neighbour shells found (supercell too small?)")
    shell_idx = _shell_index(dist, starts, shell_rtol)

    H_par, H_perp = [], []
    for m in range(1, n_shells + 1):
        ii, jj = np.nonzero(np.triu(shell_idx == m, k=1))
        Hp = np.zeros((3 * n, 3 * n))
        Hq = np.zeros((3 * n, 3 * n))
        for i, j in zip(ii, jj):
            u = rel[i, j] / dist[i, j]
            for H, B in ((Hp, np.outer(u, u)), (Hq, np.eye(3) - np.outer(u, u))):
                H[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] += B
                H[3 * j : 3 * j + 3, 3 * j : 3 * j + 3] += B
                H[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] -= B
                H[3 * j : 3 * j + 3, 3 * i : 3 * i + 3] -= B
        H_par.append(jnp.asarray(Hp))
        H_perp.append(jnp.asarray(Hq))

    # absorber-centred cluster
    if periodic:
        nrep = int(np.ceil(r_cluster_ref / (2.0 * d_lim))) + 1
        ints = np.array(list(itertools.product(range(-nrep, nrep + 1), repeat=3)), float)
        shifts = ints @ cell
        vec = (pos[None, :, :] + shifts[:, None, :] - pos[absorber_index][None, None, :]).reshape(-1, 3)
        atom_idx = np.tile(np.arange(n), len(shifts))
    else:
        vec = pos - pos[absorber_index][None, :]
        atom_idx = np.arange(n)
    cdist = np.linalg.norm(vec, axis=1)
    keep = cdist <= r_cluster_ref + 1e-9
    vec, atom_idx, cdist = vec[keep], atom_idx[keep], cdist[keep]
    order = np.argsort(np.round(cdist, 6), kind="stable")
    vec, atom_idx = vec[order], atom_idx[order]
    n_valid = len(vec)
    max_nodes = max(max_nodes, n_valid)
    assert atom_idx[0] == absorber_index and np.allclose(vec[0], 0.0)

    cluster_idx = np.zeros(max_nodes, dtype=np.int32)
    cluster_idx[:n_valid] = atom_idx
    offsets = np.zeros((max_nodes, 3))
    offsets[:n_valid] = vec
    numbers = np.zeros(max_nodes, dtype=np.int32)
    numbers[:n_valid] = np.asarray(atoms_s.get_atomic_numbers())[atom_idx]
    mask = np.zeros(max_nodes, dtype=bool)
    mask[:n_valid] = True

    shell_pairs = {}
    for m in range(1, n_shells + 1):
        js = np.nonzero(shell_idx[absorber_index] == m)[0]
        if len(js) == 0:
            continue
        u_hat = rel[absorber_index, js] / dist[absorber_index, js, None]
        shell_pairs[m] = (jnp.asarray(js, dtype=jnp.int32), jnp.asarray(u_hat))

    return CrystalSpringTopology(
        n_atoms=n,
        max_nodes=max_nodes,
        absorber_index=absorber_index,
        periodic=periodic,
        n_shells=n_shells,
        shell_distances=starts,
        masses_amu=jnp.asarray(atoms_s.get_masses()),
        H_par_units=tuple(H_par),
        H_perp_units=tuple(H_perp),
        cluster_atom_indices=jnp.asarray(cluster_idx, dtype=jnp.int32),
        cluster_ref_offsets=jnp.asarray(offsets),
        atomic_numbers=jnp.asarray(numbers, dtype=jnp.int32),
        node_mask=jnp.asarray(mask),
        shell_pairs=shell_pairs,
    )


def build_crystal_hessian(topo: CrystalSpringTopology, k_par, k_perp=None) -> jnp.ndarray:
    H = jnp.zeros((3 * topo.n_atoms, 3 * topo.n_atoms))
    for ks, units in ((k_par, topo.H_par_units), (k_perp, topo.H_perp_units)):
        if ks is None:
            continue
        for m, k in _shell_dict(ks).items():
            if not 1 <= m <= topo.n_shells:
                raise ValueError(f"shell {m} not in 1..{topo.n_shells}")
            H = H + k * units[m - 1]
    return H


def compute_crystal_sqrt_covariance(
    topo: CrystalSpringTopology,
    k_par,
    temperature_K: float = 300.0,
    k_perp=None,
    quantum: bool = False,
    mass_amu=None,
    tol: float = 1e-8,
) -> jnp.ndarray:
    H = build_crystal_hessian(topo, k_par, k_perp)
    mass = topo.masses_amu if mass_amu is None else mass_amu
    return _sqrt_covariance_from_hessian(H, temperature_K, quantum, mass, tol)


def sample_crystal_clusters(
    scale: jnp.ndarray,
    k_par,
    eps: jnp.ndarray,
    topo: CrystalSpringTopology,
    temperature_K: float = 300.0,
    k_perp=None,
    quantum: bool = False,
    mass_amu=None,
    anharmonic_g3: jnp.ndarray | float = 0.0,
) -> jnp.ndarray:
    S_mat = compute_crystal_sqrt_covariance(topo, k_par, temperature_K, k_perp, quantum, mass_amu)
    n_s = eps.shape[0]
    dr = (eps.reshape(n_s, -1) @ S_mat.T).reshape(n_s, topo.n_atoms, 3)
    a = topo.absorber_index
    dr_cluster = dr[:, topo.cluster_atom_indices, :] - dr[:, a : a + 1, :]
    if not _is_zero(anharmonic_g3):
        dr_cluster = _apply_anharmonic_warp(
            dr_cluster, topo.cluster_ref_offsets, topo.node_mask, anharmonic_g3
        )
    pos = scale * topo.cluster_ref_offsets[None, :, :] + dr_cluster
    return pos * topo.node_mask[None, :, None]


def compute_crystal_msrds(
    topo: CrystalSpringTopology,
    k_par,
    temperature_K: float = 300.0,
    k_perp=None,
    quantum: bool = False,
    mass_amu=None,
) -> dict[int, jnp.ndarray]:
    S_mat = compute_crystal_sqrt_covariance(topo, k_par, temperature_K, k_perp, quantum, mass_amu)
    Sigma = (S_mat @ S_mat.T).reshape(topo.n_atoms, 3, topo.n_atoms, 3)
    a = topo.absorber_index
    Saa = Sigma[a, :, a, :]
    out = {}
    for m, (js, u_hat) in topo.shell_pairs.items():
        Sjj = Sigma[js, :, js, :]
        Saj = Sigma[a, :, js, :]
        M = Saa[None] + Sjj - Saj - jnp.swapaxes(Saj, -1, -2)
        out[m] = jnp.mean(jnp.einsum("pi,pij,pj->p", u_hat, M, u_hat))
    return out


# ---------------------------------------------------------------------------
# Reciprocal-space dynamical matrix: MSRDs and phonon frequencies
# ---------------------------------------------------------------------------


def compute_reciprocal_msrds_and_dos(
    atoms,
    k_par,
    q_mesh: tuple[int, int, int] = (6, 6, 6),
    temperature_K: float = 300.0,
    quantum: bool = False,
    k_perp=None,
    mass_amu=None,
    shell_rtol: float = 0.10,
    tol: float = 1e-8,
) -> dict:
    """Shell MSRDs (bonds from basis atom 0) and phonon frequencies from ``D(q)`` on a q mesh.

    The Hermitian ``D(q)`` is embedded as a real symmetric ``[[Re, -Im], [Im, Re]]`` matrix so the
    degenerate-safe Daleckii-Krein VJP gives NaN-free gradients at high-symmetry q-points.
    """
    kd = _shell_dict(k_par)
    kpd = _shell_dict(k_perp) if k_perp is not None else {}
    n_req = max(kd)
    cell = np.asarray(atoms.get_cell(), dtype=float)
    pos = np.asarray(atoms.get_positions(), dtype=float)
    nb = len(pos)
    masses = (
        np.asarray(atoms.get_masses(), dtype=float)
        if mass_amu is None
        else np.broadcast_to(np.asarray(mass_amu, dtype=float), (nb,)).copy()
    )

    ints = np.array(list(itertools.product(range(-2, 3), repeat=3)), float)
    vec = pos[None, :, None, :] + (ints @ cell)[None, None, :, :] - pos[:, None, None, :]
    dist = np.linalg.norm(vec, axis=-1)  # (alpha, beta, image)
    starts = _group_shells(dist[dist > 1e-6], shell_rtol)[:n_req]
    sidx = _shell_index(dist, starts, shell_rtol)
    al, be, im = np.nonzero(sidx > 0)
    shell_b = sidx[al, be, im]
    d_b = dist[al, be, im]
    u = vec[al, be, im] / d_b[:, None]
    m_a, m_b = masses[al], masses[be]

    zero = jnp.asarray(0.0)
    kpar_arr = jnp.stack([jnp.asarray(kd.get(m, zero)) for m in range(1, n_req + 1)])
    kperp_arr = jnp.stack([jnp.asarray(kpd.get(m, zero)) for m in range(1, n_req + 1)])
    UU = u[:, :, None] * u[:, None, :]
    Phi = kpar_arr[shell_b - 1][:, None, None] * UU + kperp_arr[shell_b - 1][:, None, None] * (
        np.eye(3)[None] - UU
    )

    grid = np.stack(
        np.meshgrid(*[np.arange(k) / k for k in q_mesh], indexing="ij"), axis=-1
    ).reshape(-1, 3)
    nq = len(grid)
    phase = 2.0 * np.pi * grid @ ints[im].T  # (nq, nbond)
    inv_sqrt_m = 1.0 / np.sqrt(m_a * m_b)
    pref = Phi[None] * inv_sqrt_m[None, :, None, None]
    Dre = jnp.zeros((nq, nb, nb, 3, 3)).at[:, al, be].add(-pref * np.cos(phase)[:, :, None, None])
    Dim = jnp.zeros((nq, nb, nb, 3, 3)).at[:, al, be].add(-pref * np.sin(phase)[:, :, None, None])
    onsite = jnp.zeros((nb, 3, 3)).at[al].add(Phi / m_a[:, None, None])
    diag = np.arange(nb)
    Dre = Dre.at[:, diag, diag].add(onsite[None])

    n3 = 3 * nb

    def to_mat(X):
        return X.transpose(0, 1, 3, 2, 4).reshape(nq, n3, n3)

    A, B = to_mat(Dre), to_mat(Dim)
    w_all = jnp.linalg.eigvalsh(A + 1j * B)
    frequencies_mev = 1000.0 * HBAR_EV_ANG_SQRT_AMU * jnp.sqrt(jnp.maximum(w_all, 0.0)).ravel()

    E = jnp.concatenate(
        [jnp.concatenate([A, -B], axis=-1), jnp.concatenate([B, A], axis=-1)], axis=-2
    )
    if quantum:
        sqrt_fn = lambda X: _symmetric_quantum_sqrt(X, temperature_K, tol)
    else:
        sqrt_fn = lambda X: jnp.sqrt(KB_EV_PER_K * temperature_K) * symmetric_pinv_sqrt(X, tol)
    S = jax.vmap(sqrt_fn)(E)
    Mm = S @ S
    Mre = Mm[:, :n3, :n3].reshape(nq, nb, 3, nb, 3).transpose(0, 1, 3, 2, 4)
    Mim = Mm[:, n3:, :n3].reshape(nq, nb, 3, nb, 3).transpose(0, 1, 3, 2, 4)

    sel = np.nonzero(al == 0)[0]
    a_s, b_s, u_s = al[sel], be[sel], u[sel]
    quad = lambda X: jnp.einsum("bi,qbij,bj->qb", u_s, X, u_s)
    ph = phase[:, sel]
    val = (
        quad(Mre[:, a_s, a_s]) / m_a[sel]
        + quad(Mre[:, b_s, b_s]) / m_b[sel]
        - 2.0
        / np.sqrt(m_a[sel] * m_b[sel])
        * (quad(Mre[:, a_s, b_s]) * np.cos(ph) + quad(Mim[:, a_s, b_s]) * np.sin(ph))
    )
    sigma_b = jnp.mean(val, axis=0)
    msrds = {}
    for m in range(1, n_req + 1):
        pick = np.nonzero(shell_b[sel] == m)[0]
        if len(pick):
            msrds[m] = jnp.mean(sigma_b[pick])
    return {"msrds": msrds, "frequencies_mev": frequencies_mev}


def ensemble_predict_k2chi(model, pos_batch, atomic_numbers, node_mask) -> jnp.ndarray:
    chi = jax.vmap(lambda p: model(p, atomic_numbers, node_mask))(pos_batch)
    return jnp.mean(chi, axis=0)
