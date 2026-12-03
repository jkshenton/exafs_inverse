"""Smooth, differentiable Equinox GNN predicting k^2 chi(k) from 3D atomic coordinates.

Distances are computed *inside* the forward pass from ``pos`` so the whole model is
differentiable w.r.t. atomic positions. The graph is dense and masked (no neighbour
lists), with C^1-smooth cosine cutoffs, so there are no discontinuities as atoms move.

Conventions
-----------
* Node 0 is the absorber; nodes ``1..N-1`` are scatterers.
* ``node_mask`` is a boolean ``(N,)`` array; padded nodes (``False``) have no influence
  on the output and receive exactly zero gradient.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp

Array = jax.Array

_EPS = 1e-12


@dataclass(frozen=True)
class GNNConfig:
    num_elements: int = 100
    emb_dim: int = 32
    hidden_dim: int = 128
    num_layers: int = 4
    num_rbf: int = 32
    rbf_min: float = 1.5
    rbf_max: float = 6.0
    r_cut_abs: float = 6.0
    r_cut_ss: float = 4.0
    out_dim: int = 400
    use_pooling: bool = True
    r_on_abs: float = 0.0
    r_on_ss: float = 0.0
    use_angles: bool = False
    num_angle_basis: int = 8

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> GNNConfig:
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def cosine_cutoff(r: Array, r_cut: Array | float) -> Array:
    """0.5 * (1 + cos(pi r / r_cut)) for r < r_cut, exactly 0 (with 0 slope) beyond."""
    u = jnp.clip(r / r_cut, 0.0, 1.0)
    return 0.5 * (1.0 + jnp.cos(jnp.pi * u))


def smooth_switch_cutoff(r: Array, r_on: Array | float, r_cut: Array | float) -> Array:
    """C^2 quintic switch: 1 for r <= r_on, 0 for r >= r_cut, smooth in between.

    The polynomial is only evaluated at a safe interior value outside ``(r_on, r_cut)`` so
    first and second derivatives are exactly zero (and finite) there.
    """
    width = r_cut - r_on
    interior = (r > r_on) & (r < r_cut)
    u = jnp.where(interior, (r - r_on) / width, 0.5)
    poly = 1.0 - u**3 * (10.0 - 15.0 * u + 6.0 * u**2)
    return jnp.where(r <= r_on, 1.0, jnp.where(r >= r_cut, 0.0, poly))


def _cutoff(r: Array, r_on: Array | float, r_cut: Array | float) -> Array:
    """Flat-top C^2 switch if ``r_on > 0`` (static config value), else the legacy cosine cutoff."""
    if isinstance(r_on, (int, float)) and r_on == 0.0:
        return cosine_cutoff(r, r_cut)
    return smooth_switch_cutoff(r, r_on, r_cut)


def gaussian_rbf(
    r: Array, centers: Array, gamma: float, r_cut: Array | float | None = None
) -> Array:
    """Gaussian radial basis ``(..., num_rbf)``; multiplied by the cosine cutoff if ``r_cut`` is given."""
    rbf = jnp.exp(-gamma * (r[..., None] - centers) ** 2)
    if r_cut is not None:
        rbf = rbf * cosine_cutoff(r, r_cut)[..., None]
    return rbf


def _vmap_last(layer, x: Array) -> Array:
    """Apply a 1D-input Equinox layer over all leading axes of ``x``."""
    f = layer
    for _ in range(x.ndim - 1):
        f = jax.vmap(f)
    return f(x)


class MessagePassingLayer(eqx.Module):
    lin_i: eqx.nn.Linear
    lin_j: eqx.nn.Linear
    lin_e: eqx.nn.Linear
    lin_msg: eqx.nn.Linear
    update_mlp: eqx.nn.MLP
    norm: eqx.nn.LayerNorm
    hidden_dim: int = eqx.field(static=True)

    def __init__(self, hidden_dim: int, num_rbf: int, *, key: Array):
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        self.hidden_dim = hidden_dim
        self.lin_i = eqx.nn.Linear(hidden_dim, hidden_dim, key=k1)
        self.lin_j = eqx.nn.Linear(hidden_dim, hidden_dim, use_bias=False, key=k2)
        self.lin_e = eqx.nn.Linear(num_rbf, hidden_dim, use_bias=False, key=k3)
        self.lin_msg = eqx.nn.Linear(hidden_dim, 2 * hidden_dim, key=k4)
        self.update_mlp = eqx.nn.MLP(
            2 * hidden_dim, hidden_dim, hidden_dim, depth=1, activation=jax.nn.silu, key=k5
        )
        self.norm = eqx.nn.LayerNorm(hidden_dim)

    def __call__(
        self, h: Array, edge_feat: Array, edge_weight: Array, node_mask: Array
    ) -> Array:
        # h: (N, D); edge_feat: (N, N, K); edge_weight: (N, N); entry [i, j] = edge j -> i.
        # First linear layer of phi_m(h_i, h_j, e_ij), factorised to avoid (N, N, 2D+K) concat.
        z = (
            _vmap_last(self.lin_i, h)[:, None, :]
            + _vmap_last(self.lin_j, h)[None, :, :]
            + _vmap_last(self.lin_e, edge_feat)
        )
        z = _vmap_last(self.lin_msg, jax.nn.silu(z))
        val, gate = z[..., : self.hidden_dim], z[..., self.hidden_dim :]
        m = jax.nn.silu(val) * jax.nn.sigmoid(gate) * edge_weight[..., None]
        agg = jnp.sum(m, axis=1)  # sum over neighbours j
        delta = _vmap_last(self.update_mlp, jnp.concatenate([h, agg], axis=-1))
        delta = _vmap_last(self.norm, delta)
        return (h + delta) * node_mask[:, None].astype(h.dtype)


class EXAFSGNN(eqx.Module):
    config: GNNConfig = eqx.field(static=True)
    rbf_centers: tuple[float, ...] = eqx.field(static=True)
    rbf_gamma: float = eqx.field(static=True)
    angle_gamma: float = eqx.field(static=True)
    embedding: eqx.nn.Embedding
    node_init_proj: eqx.nn.Linear
    layers: list[MessagePassingLayer]
    readout_mlp: eqx.nn.MLP

    def __init__(self, config: GNNConfig, *, key: Array):
        if config.r_cut_abs <= 0.0 or not (0.0 <= config.r_on_abs < config.r_cut_abs):
            raise ValueError(
                f"require 0 <= r_on_abs < r_cut_abs; got r_on_abs={config.r_on_abs}, "
                f"r_cut_abs={config.r_cut_abs}"
            )
        if config.r_cut_ss <= 0.0 or not (0.0 <= config.r_on_ss < config.r_cut_ss):
            raise ValueError(
                f"require 0 <= r_on_ss < r_cut_ss; got r_on_ss={config.r_on_ss}, "
                f"r_cut_ss={config.r_cut_ss}"
            )
        self.config = config
        K = config.num_rbf
        spacing = (config.rbf_max - config.rbf_min) / max(K - 1, 1)
        self.rbf_centers = tuple(config.rbf_min + spacing * i for i in range(K))
        self.rbf_gamma = 1.0 / spacing**2 if spacing > 0 else 1.0

        edge_dim = K + (config.num_angle_basis if config.use_angles else 0)
        A = config.num_angle_basis
        self.angle_gamma = 1.0 / (2.0 / max(A - 1, 1)) ** 2

        keys = jax.random.split(key, config.num_layers + 3)
        self.embedding = eqx.nn.Embedding(config.num_elements, config.emb_dim, key=keys[0])
        self.node_init_proj = eqx.nn.Linear(config.emb_dim + 1, config.hidden_dim, key=keys[1])
        self.layers = [
            MessagePassingLayer(config.hidden_dim, edge_dim, key=keys[2 + i])
            for i in range(config.num_layers)
        ]
        readout_in = config.hidden_dim * (2 if config.use_pooling else 1)
        self.readout_mlp = eqx.nn.MLP(
            readout_in,
            config.out_dim,
            config.hidden_dim,
            depth=1,
            activation=jax.nn.silu,
            key=keys[-1],
        )

    def __call__(self, pos: Array, atomic_numbers: Array, node_mask: Array) -> Array:
        """pos (N, 3), atomic_numbers (N,) int, node_mask (N,) bool -> k^2 chi(k) of shape (out_dim,)."""
        cfg = self.config
        N = pos.shape[0]
        node_mask = node_mask.astype(bool)

        pos = jnp.where(node_mask[:, None], pos, 0.0)
        diff = pos[None, :, :] - pos[:, None, :]
        r = jnp.sqrt(jnp.sum(diff**2, axis=-1) + _EPS)

        valid = node_mask[:, None] & node_mask[None, :] & ~jnp.eye(N, dtype=bool)
        is_abs = jnp.arange(N) == 0
        touches_abs = is_abs[:, None] | is_abs[None, :]
        r_cut_abs = jnp.asarray(cfg.r_cut_abs, dtype=r.dtype)
        r_cut_ss = jnp.asarray(cfg.r_cut_ss, dtype=r.dtype)

        valid_f = valid.astype(r.dtype)
        # Smooth absorber-radial envelope per node: any scatterer reaching r_cut_abs from the
        # absorber has all of its edges (absorber-scatterer and scatterer-scatterer) vanish smoothly.
        r_abs = r[0]
        abs_env = jnp.where(
            is_abs, 1.0, _cutoff(r_abs, cfg.r_on_abs, r_cut_abs)
        ) * node_mask.astype(r.dtype)
        ss_env = jnp.where(touches_abs, 1.0, abs_env[:, None] * abs_env[None, :])

        cutoff_ss = _cutoff(r, cfg.r_on_ss, r_cut_ss)
        cutoff = jnp.where(touches_abs, _cutoff(r, cfg.r_on_abs, r_cut_abs), cutoff_ss)

        edge_weight = cutoff * valid_f * ss_env
        centers = jnp.asarray(self.rbf_centers, dtype=r.dtype)
        edge_feat = (
            gaussian_rbf(r, centers, self.rbf_gamma) * cutoff[..., None]
        ) * (valid_f * ss_env)[..., None]

        if cfg.use_angles:
            # Absorber-centred cos(theta_0ij); |u| < 1 thanks to _EPS so no clipping is needed.
            v = pos - pos[0]
            r0 = jnp.sqrt(jnp.sum(v**2, axis=-1) + _EPS)
            u = v / r0[:, None]
            cos_theta = jnp.sum(u[:, None, :] * u[None, :, :], axis=-1)
            a_centers = jnp.linspace(-1.0, 1.0, cfg.num_angle_basis, dtype=r.dtype)
            ang = jnp.exp(-self.angle_gamma * (cos_theta[..., None] - a_centers) ** 2)
            ang_mask = valid_f * (~touches_abs).astype(r.dtype) * ss_env * cutoff_ss
            edge_feat = jnp.concatenate([edge_feat, ang * ang_mask[..., None]], axis=-1)

        z = jnp.clip(atomic_numbers, 0, cfg.num_elements - 1)
        emb = jax.vmap(self.embedding)(z)
        x = jnp.concatenate([emb, is_abs.astype(emb.dtype)[:, None]], axis=-1)
        mask_f = node_mask[:, None].astype(emb.dtype)
        h = _vmap_last(self.node_init_proj, x) * mask_f

        for layer in self.layers:
            h = layer(h, edge_feat, edge_weight, node_mask)

        feat = h[0]
        if cfg.use_pooling:
            pool_w = abs_env[:, None].astype(h.dtype)
            pooled = jnp.sum(h * pool_w, axis=0) / jnp.maximum(jnp.sum(pool_w), 1.0)
            feat = jnp.concatenate([feat, pooled], axis=-1)
        return self.readout_mlp(feat)


def _json_path(path: Path) -> Path:
    return path.with_suffix(".json")


def _inexact_dtype_name(model) -> str:
    leaves = jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array))
    return str(leaves[0].dtype) if leaves else "float32"


def _cast_inexact(model, dtype):
    dtype = jnp.dtype(dtype)
    return jax.tree_util.tree_map(
        lambda x: x.astype(dtype) if eqx.is_inexact_array(x) else x, model
    )


def save_model(path: str | Path, model: EXAFSGNN, metadata: dict | None = None) -> None:
    """Save weights to ``path`` (e.g. ``ckpt.eqx``) and config + metadata to ``path.with_suffix('.json')``
    (e.g. ``ckpt.json``). The JSON has keys ``{"config": {...}, "metadata": {...}, "dtype": "float32"}``."""
    path = Path(path)
    jpath = _json_path(path)
    if jpath == path:
        raise ValueError("path must not have a '.json' suffix; use e.g. 'ckpt.eqx'")
    path.parent.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(path, model)
    with open(jpath, "w") as f:
        json.dump(
            {
                "config": model.config.to_dict(),
                "metadata": metadata or {},
                "dtype": _inexact_dtype_name(model),
            },
            f,
            indent=2,
            default=str,
        )


def load_model(path: str | Path, dtype=None) -> tuple[EXAFSGNN, dict]:
    """Inverse of :func:`save_model`; returns ``(model, metadata)``.

    Weights are read in the dtype they were saved in (default float32 for legacy checkpoints) and
    then cast to ``dtype`` (default: JAX's current default float, float64 under x64).
    """
    path = Path(path)
    with open(_json_path(path)) as f:
        blob = json.load(f)
    config = GNNConfig.from_dict(blob["config"])
    skeleton = EXAFSGNN(config, key=jax.random.PRNGKey(0))
    saved = blob.get("dtype", "float32")
    other = "float64" if saved == "float32" else "float32"
    try:
        model = eqx.tree_deserialise_leaves(path, _cast_inexact(skeleton, saved))
    except RuntimeError:
        model = eqx.tree_deserialise_leaves(path, _cast_inexact(skeleton, other))
    target = jnp.dtype(dtype) if dtype is not None else jnp.result_type(float)
    return _cast_inexact(model, target), blob.get("metadata", {})
