"""Training pipeline for the EXAFS GNN.

Trains :class:`~exafs_inverse.model.EXAFSGNN` to predict ``k^2 chi(k)`` from local
atomic clusters using ``MSE_k + lambda_r * MSE_R`` (see :mod:`exafs_inverse.fft`).
Data is split by MD frame, the best-validation checkpoint is saved with a JSON
summary, and held-out test diagnostics (per-snapshot and ensemble-averaged
R-factors) are logged at the end.
"""

from __future__ import annotations

import argparse
import logging
import warnings
from dataclasses import asdict, dataclass, fields
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from exafs_inverse.data import (
    DatasetSourceConfig,
    build_cluster_dataset,
    load_dataset_records,
    load_sources_from_yaml,
    split_by_frame,
)
from exafs_inverse.fft import (
    chi_to_k2chi,
    combined_exafs_loss,
    exafs_fft,
    k2chi_to_chi,
    k_space_mse,
    r_space_mse,
    r_space_rfactor,
)
from exafs_inverse.model import EXAFSGNN, GNNConfig, load_model, save_model

log = logging.getLogger(__name__)

EVAL_BATCH_SIZE = 64
_NORM_EPS = 1e-8  # matches combined_exafs_loss
_WINDOW_ARGS = ("kmin", "kmax", "dk", "kweight")


@dataclass
class TrainConfig:
    # Model
    emb_dim: int = 32
    hidden_dim: int = 96
    num_layers: int = 3
    num_rbf: int = 32
    rbf_min: float = 1.5
    rbf_max: float = 6.0
    r_cut_abs: float = 6.0
    r_cut_ss: float = 4.0
    use_pooling: bool = True
    r_on_abs: float = 5.2
    r_on_ss: float = 3.2
    use_angles: bool = True
    num_angle_basis: int = 8
    # Data / split
    r_cluster: float = 6.0
    max_nodes: int = 96
    train_frac: float = 0.8
    val_frac: float = 0.1
    split_seed: int = 42
    split_mode: str = "random"  # "random", "block" or "loto" (leave-one-temperature-out)
    holdout_temperatures: str | tuple[float, ...] | list[float] = ""  # comma-separated for CLI
    # Optimization
    epochs: int = 200
    batch_size: int = 16
    lr: float = 1e-3
    lr_min: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    lambda_r: float = 1.0
    normalize_loss: bool = True
    seed: int = 0
    # Spectral windows
    kmin: float = 3.0
    kmax: float = 18.0
    kmin_mse: float = 1.0
    dk: float = 4.0
    kweight: float = 2.0
    rmin: float = 1.0
    rmax: float = 6.0
    # Output
    checkpoint_path: str = "checkpoints/model.eqx"
    resume_from: str = ""
    log_every: int = 10
    eval_every: int = 1


# ---------------------------------------------------------------------------
# Prediction & evaluation
# ---------------------------------------------------------------------------


@eqx.filter_jit
def predict_batch(
    model: EXAFSGNN, pos: jnp.ndarray, atomic_numbers: jnp.ndarray, node_mask: jnp.ndarray
) -> jnp.ndarray:
    """Batched prediction: (B, N, 3), (B, N), (B, N) -> k^2 chi(k) of shape (B, n_k)."""
    return jax.vmap(model)(pos, atomic_numbers, node_mask)


def _chir(k2chi: jnp.ndarray, k_grid: jnp.ndarray, kmin, kmax, dk, kweight):
    return exafs_fft(
        k2chi_to_chi(k2chi, k_grid), k_grid, kmin=kmin, kmax=kmax, dk=dk, kweight=kweight
    )


@partial(jax.jit, static_argnames=_WINDOW_ARGS + ("rmin", "rmax"))
def _snapshot_metrics(pred, true, k_grid, kmin, kmax, dk, kweight, rmin, rmax, kmin_mse):
    """Per-snapshot metrics (each of shape (B,)) for a batch of k^2 chi(k)."""
    r_grid, chir_p = _chir(pred, k_grid, kmin, kmax, dk, kweight)
    _, chir_t = _chir(true, k_grid, kmin, kmax, dk, kweight)
    return {
        "k_mse": k_space_mse(pred, true, k_grid, kmin_mse, kmax),
        "r_mse": r_space_mse(chir_p, chir_t, r_grid, rmin, rmax),
        "k_norm": k_space_mse(jnp.zeros_like(true), true, k_grid, kmin_mse, kmax),
        "r_norm": r_space_mse(jnp.zeros_like(chir_t), chir_t, r_grid, rmin, rmax),
        "rfactor_1_6": r_space_rfactor(chir_p, chir_t, r_grid, 1.0, 6.0),
        "rfactor_1_3": r_space_rfactor(chir_p, chir_t, r_grid, 1.0, 3.0),
    }


@partial(jax.jit, static_argnames=_WINDOW_ARGS)
def _ensemble_metrics(pred_mean, true_mean, k_grid, kmin, kmax, dk, kweight):
    """R-factors of ensemble-averaged spectra (inputs of shape (n_k,))."""
    r_grid, chir_p = _chir(pred_mean, k_grid, kmin, kmax, dk, kweight)
    _, chir_t = _chir(true_mean, k_grid, kmin, kmax, dk, kweight)
    kmask = (k_grid >= kmin) & (k_grid <= kmax)
    k_num = jnp.sum(jnp.where(kmask, (pred_mean - true_mean) ** 2, 0.0))
    k_den = jnp.sum(jnp.where(kmask, true_mean**2, 0.0))
    return {
        "ensemble_rfactor_1_6": r_space_rfactor(chir_p, chir_t, r_grid, 1.0, 6.0),
        "ensemble_rfactor_1_3": r_space_rfactor(chir_p, chir_t, r_grid, 1.0, 3.0),
        "ensemble_rfactor_1_48": r_space_rfactor(chir_p, chir_t, r_grid, 1.0, 4.8),
        "ensemble_k_rfactor": k_num / (k_den + 1e-12),
    }


def evaluate_split(
    model: EXAFSGNN, split: dict[str, np.ndarray], cfg: TrainConfig
) -> dict[str, float]:
    """Evaluate ``model`` on a split in mini-batches; returns scalar metrics."""
    n = len(split["pos"])
    if n == 0:
        return {}
    k_grid = jnp.asarray(split["k_grid"])
    win = {"kmin": cfg.kmin, "kmax": cfg.kmax, "dk": cfg.dk, "kweight": cfg.kweight}

    per_snap: dict[str, list[np.ndarray]] = {}
    pred_sum = np.zeros(k_grid.shape[0], dtype=np.float64)
    true_sum = np.zeros_like(pred_sum)

    for start in range(0, n, EVAL_BATCH_SIZE):
        sl = slice(start, start + EVAL_BATCH_SIZE)
        pred = predict_batch(
            model,
            jnp.asarray(split["pos"][sl]),
            jnp.asarray(split["atomic_numbers"][sl]),
            jnp.asarray(split["node_mask"][sl]),
        )
        true = chi_to_k2chi(jnp.asarray(split["chi_k"][sl]), k_grid)
        metrics = _snapshot_metrics(
            pred, true, k_grid, **win, rmin=cfg.rmin, rmax=cfg.rmax, kmin_mse=cfg.kmin_mse
        )
        for name, value in metrics.items():
            per_snap.setdefault(name, []).append(np.asarray(value, dtype=np.float64))
        pred_sum += np.asarray(pred, dtype=np.float64).sum(axis=0)
        true_sum += np.asarray(true, dtype=np.float64).sum(axis=0)

    snap = {name: np.concatenate(v) for name, v in per_snap.items()}
    if cfg.normalize_loss:
        loss = snap["k_mse"] / (snap["k_norm"] + _NORM_EPS) + cfg.lambda_r * (
            snap["r_mse"] / (snap["r_norm"] + _NORM_EPS)
        )
    else:
        loss = snap["k_mse"] + cfg.lambda_r * snap["r_mse"]
    mean = {name: float(v.mean()) for name, v in snap.items()}
    ens = _ensemble_metrics(
        jnp.asarray(pred_sum / n, dtype=k_grid.dtype),
        jnp.asarray(true_sum / n, dtype=k_grid.dtype),
        k_grid,
        **win,
    )
    return {
        "loss": float(loss.mean()),
        "k_mse": mean["k_mse"],
        "r_mse": mean["r_mse"],
        "snapshot_rfactor_1_6": mean["rfactor_1_6"],
        "snapshot_rfactor_1_3": mean["rfactor_1_3"],
        **{name: float(value) for name, value in ens.items()},
    }


def evaluate_by_source(
    model: EXAFSGNN, split: dict[str, np.ndarray], cfg: TrainConfig
) -> dict[str, dict[str, float]]:
    """:func:`evaluate_split` for each source in ``split``, keyed by ``str(source_id)``."""
    out: dict[str, dict[str, float]] = {}
    for sid in np.unique(split["source_id"]):
        rows = split["source_id"] == sid
        sub = {
            key: np.array(value, copy=True) if key == "k_grid" else np.asarray(value)[rows]
            for key, value in split.items()
        }
        out[str(int(sid))] = evaluate_split(model, sub, cfg)
    return out


def _parse_holdout_temperatures(value) -> list[float] | None:
    if isinstance(value, str):
        temps = [float(x) for x in value.split(",") if x.strip()]
    elif isinstance(value, (list, tuple)):
        temps = [float(x) for x in value]
    else:
        temps = []
    return temps or None


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _frame_list(split: dict[str, np.ndarray]) -> list[list[int]]:
    """Unique ``[source_id, frame_id]`` pairs present in a split."""
    pairs = np.stack([split["source_id"], split["frame_id"]], axis=1)
    return np.unique(pairs, axis=0).astype(int).tolist()


def _validate_train_config(cfg: TrainConfig) -> None:
    if cfg.eval_every < 1:
        raise ValueError(f"eval_every must be >= 1; got {cfg.eval_every}")
    if cfg.resume_from:
        return
    if cfg.r_cut_abs > cfg.r_cluster + 1e-9:
        raise ValueError(
            f"r_cut_abs ({cfg.r_cut_abs}) exceeds r_cluster ({cfg.r_cluster}); "
            "atoms crossing r_cluster would have non-zero cutoff weight and break boundary "
            "smoothness. Set r_cut_abs <= r_cluster (and r_on_abs < r_cut_abs)."
        )
    if cfg.r_cut_abs <= 0.0 or not (0.0 <= cfg.r_on_abs < cfg.r_cut_abs):
        raise ValueError(
            f"require 0 <= r_on_abs < r_cut_abs; got r_on_abs={cfg.r_on_abs}, "
            f"r_cut_abs={cfg.r_cut_abs}"
        )
    if cfg.r_cut_ss <= 0.0 or not (0.0 <= cfg.r_on_ss < cfg.r_cut_ss):
        raise ValueError(
            f"require 0 <= r_on_ss < r_cut_ss; got r_on_ss={cfg.r_on_ss}, "
            f"r_cut_ss={cfg.r_cut_ss}"
        )
    if cfg.rbf_max > cfg.r_cut_abs + 1e-9:
        warnings.warn(
            f"rbf_max ({cfg.rbf_max}) exceeds r_cut_abs ({cfg.r_cut_abs}); "
            "outer RBF centers will never be active.",
            UserWarning,
        )
    if cfg.r_on_abs == 0.0:
        warnings.warn(
            "r_on_abs=0.0 uses the legacy cosine cutoff, which attenuates outer shells "
            "(2nd-4th shells). Prefer a flat-top C^2 switch such as r_on_abs=5.2, r_cut_abs=6.0.",
            UserWarning,
        )


def _source_temperatures(split: dict[str, np.ndarray]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    temps = split.get("temperature_K")
    if temps is None:
        return out
    for sid in np.unique(split["source_id"]):
        vals = np.asarray(temps)[split["source_id"] == sid]
        finite = vals[np.isfinite(vals)]
        out[str(int(sid))] = float(finite[0]) if finite.size else None
    return out


def _summarize_by_source(by_source: dict[str, dict[str, float]]) -> dict[str, float]:
    if not by_source:
        return {}
    metrics_list = list(by_source.values())
    out: dict[str, float] = {}
    for key in ("snapshot_rfactor_1_6", "ensemble_rfactor_1_6", "ensemble_rfactor_1_48"):
        vals = [m[key] for m in metrics_list if key in m and np.isfinite(m[key])]
        if vals:
            out[f"mean_{key}"] = float(np.mean(vals))
            out[f"max_{key}"] = float(np.max(vals))
    return out


def _format_metrics(m: dict[str, float]) -> str:
    return (
        f"loss={m['loss']:.4e} k_mse={m['k_mse']:.4e} r_mse={m['r_mse']:.4e}\n"
        f"    per-snapshot R-factor: [1,6]={m['snapshot_rfactor_1_6']:.4f} "
        f"[1,3]={m['snapshot_rfactor_1_3']:.4f}\n"
        f"    ensemble R-factor:     [1,6]={m['ensemble_rfactor_1_6']:.4f} "
        f"[1,3]={m['ensemble_rfactor_1_3']:.4f} [1,4.8]={m['ensemble_rfactor_1_48']:.4f} "
        f"k-space={m['ensemble_k_rfactor']:.4f}"
    )


def train_model(
    dataset: dict[str, np.ndarray] | None = None,
    sources: list[DatasetSourceConfig] | None = None,
    cfg: TrainConfig | None = None,
) -> tuple[EXAFSGNN, dict]:
    """Train the GNN; returns ``(best_model, summary)`` (best by validation loss)."""
    cfg = cfg or TrainConfig()
    _validate_train_config(cfg)

    if dataset is None:
        if not sources:
            raise ValueError("train_model needs either `dataset` or `sources`")
        records = load_dataset_records(sources)
        dataset = build_cluster_dataset(
            records, r_cluster=cfg.r_cluster, max_nodes=cfg.max_nodes
        )
    train, val, test = split_by_frame(
        dataset,
        cfg.train_frac,
        cfg.val_frac,
        seed=cfg.split_seed,
        split_mode=cfg.split_mode,
        holdout_temperatures=_parse_holdout_temperatures(cfg.holdout_temperatures),
    )
    n_train = len(train["pos"])
    if n_train == 0:
        raise ValueError("Training split is empty; check dataset size and split fractions.")
    log.info(
        "Snapshots: train=%d val=%d test=%d", n_train, len(val["pos"]), len(test["pos"])
    )

    k_grid = jnp.asarray(train["k_grid"])
    train_pos = jnp.asarray(train["pos"])
    train_z = jnp.asarray(train["atomic_numbers"])
    train_mask = jnp.asarray(train["node_mask"])
    train_target = chi_to_k2chi(jnp.asarray(train["chi_k"]), k_grid)

    batch_size = min(cfg.batch_size, n_train)
    steps_per_epoch = n_train // batch_size  # drop the remainder: fixed shapes, no recompiles
    history: list[dict] = []
    start_epoch = 1
    if cfg.resume_from:
        # Optimizer state is not checkpointed, so AdamW moments restart from zero.
        model, prev_meta = load_model(cfg.resume_from)
        if model.config.r_cut_abs > cfg.r_cluster + 1e-9:
            warnings.warn(
                f"resumed model r_cut_abs ({model.config.r_cut_abs}) exceeds cfg.r_cluster "
                f"({cfg.r_cluster}); boundary decoupling may be discontinuous.",
                UserWarning,
            )
        history = list(prev_meta.get("history", []))
        start_epoch = len(history) + 1
        best_epoch = prev_meta.get("best_epoch", len(history))
        best_val_loss = prev_meta.get("best_val_loss", float("inf"))
        best_val_metrics = prev_meta.get("val_metrics", {})
        best_model = model
        log.info("Resuming from %s at epoch %d", cfg.resume_from, start_epoch)
    else:
        gnn_cfg = GNNConfig.from_dict(
            {
                "emb_dim": cfg.emb_dim,
                "hidden_dim": cfg.hidden_dim,
                "num_layers": cfg.num_layers,
                "num_rbf": cfg.num_rbf,
                "rbf_min": cfg.rbf_min,
                "rbf_max": cfg.rbf_max,
                "r_cut_abs": cfg.r_cut_abs,
                "r_cut_ss": cfg.r_cut_ss,
                "out_dim": int(k_grid.shape[0]),
                "use_pooling": cfg.use_pooling,
                "r_on_abs": cfg.r_on_abs,
                "r_on_ss": cfg.r_on_ss,
                "use_angles": cfg.use_angles,
                "num_angle_basis": cfg.num_angle_basis,
            }
        )
        model = EXAFSGNN(gnn_cfg, key=jax.random.PRNGKey(cfg.seed))
        best_model, best_epoch, best_val_loss, best_val_metrics = model, 0, float("inf"), {}

    remaining_steps = max((cfg.epochs - start_epoch + 1) * steps_per_epoch, 1)
    schedule = optax.cosine_decay_schedule(
        init_value=cfg.lr, decay_steps=remaining_steps, alpha=cfg.lr_min / cfg.lr
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip),
        optax.adamw(learning_rate=schedule, weight_decay=cfg.weight_decay),
    )
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    def loss_fn(model, pos, z, mask, target):
        pred = jax.vmap(model)(pos, z, mask)
        return combined_exafs_loss(
            pred,
            target,
            k_grid,
            lambda_r=cfg.lambda_r,
            kmin=cfg.kmin,
            kmax=cfg.kmax,
            dk=cfg.dk,
            kweight=cfg.kweight,
            rmin=cfg.rmin,
            rmax=cfg.rmax,
            normalize_by_energy=cfg.normalize_loss,
            kmin_mse=cfg.kmin_mse,
        )

    _, static_model = eqx.partition(model, eqx.is_array)

    @jax.jit
    def train_epoch(params, opt_state, batch_indices):
        def step(carry, idx):
            p, st = carry
            m = eqx.combine(p, static_model)
            loss, grads = eqx.filter_value_and_grad(loss_fn)(
                m, train_pos[idx], train_z[idx], train_mask[idx], train_target[idx]
            )
            updates, st = optimizer.update(grads, st, p)
            p = eqx.apply_updates(p, updates)
            return (p, st), loss

        (params, opt_state), losses = jax.lax.scan(step, (params, opt_state), batch_indices)
        return params, opt_state, jnp.mean(losses)

    base_meta = {
        "train_config": asdict(cfg),
        "split_seed": cfg.split_seed,
        "train_frames": _frame_list(train),
        "val_frames": _frame_list(val),
        "test_frames": _frame_list(test),
    }

    rng = np.random.default_rng(cfg.seed + start_epoch - 1)
    params, _ = eqx.partition(model, eqx.is_array)

    for epoch in range(start_epoch, cfg.epochs + 1):
        perm = rng.permutation(n_train)[: steps_per_epoch * batch_size]
        batch_indices = jnp.asarray(perm.reshape(steps_per_epoch, batch_size))
        params, opt_state, train_loss_arr = train_epoch(params, opt_state, batch_indices)
        model = eqx.combine(params, static_model)
        train_loss = float(train_loss_arr)

        do_eval = (
            epoch == start_epoch
            or epoch % cfg.eval_every == 0
            or epoch == cfg.epochs
        )
        if do_eval:
            val_metrics = evaluate_split(model, val, cfg)
            val_loss = val_metrics.get("loss", train_loss)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_k_mse": val_metrics.get("k_mse"),
                    "val_r_mse": val_metrics.get("r_mse"),
                    "val_ensemble_rfactor_1_6": val_metrics.get("ensemble_rfactor_1_6"),
                }
            )
            if val_loss < best_val_loss:
                best_model, best_epoch, best_val_loss = model, epoch, val_loss
                best_val_metrics = val_metrics
                save_model(
                    cfg.checkpoint_path,
                    best_model,
                    {
                        **base_meta,
                        "best_epoch": best_epoch,
                        "best_val_loss": best_val_loss,
                        "val_metrics": best_val_metrics,
                        "test_metrics": None,
                        "history": history,
                    },
                )
        else:
            val_loss = None
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": None,
                    "val_k_mse": None,
                    "val_r_mse": None,
                    "val_ensemble_rfactor_1_6": None,
                }
            )

        if epoch == 1 or epoch % cfg.log_every == 0 or epoch == cfg.epochs:
            val_str = f"{val_loss:.4e}" if val_loss is not None else "skipped"
            log.info(
                "epoch %4d/%d train_loss=%.4e val_loss=%s (best %.4e @ %d)",
                epoch, cfg.epochs, train_loss, val_str, best_val_loss, best_epoch,
            )

    test_metrics = evaluate_split(best_model, test, cfg)
    val_metrics_by_source = evaluate_by_source(best_model, val, cfg)
    test_metrics_by_source = evaluate_by_source(best_model, test, cfg)
    val_source_summary = _summarize_by_source(val_metrics_by_source)
    test_source_summary = _summarize_by_source(test_metrics_by_source)
    source_temps = _source_temperatures(test)

    log.info("Best epoch %d, val_loss=%.4e", best_epoch, best_val_loss)
    if best_val_metrics:
        log.info("Validation (best model): %s", _format_metrics(best_val_metrics))
    if test_metrics:
        if len(test_metrics_by_source) > 1:
            log.info(
                "Test (pooled across %d sources; note pooled ensemble R-factor mixes "
                "sources/temperatures—use per-source metrics below): %s",
                len(test_metrics_by_source), _format_metrics(test_metrics),
            )
            log.info(
                "Test per-source summary: mean/max ensemble[1,6]=%.4f/%.4f, "
                "mean/max snapshot[1,6]=%.4f/%.4f",
                test_source_summary["mean_ensemble_rfactor_1_6"],
                test_source_summary["max_ensemble_rfactor_1_6"],
                test_source_summary["mean_snapshot_rfactor_1_6"],
                test_source_summary["max_snapshot_rfactor_1_6"],
            )
        else:
            log.info("Test (best model): %s", _format_metrics(test_metrics))
    else:
        log.warning("Test split is empty; no test metrics computed.")
    for sid, metrics in test_metrics_by_source.items():
        t_val = source_temps.get(sid)
        t_lbl = f" (T={t_val:g} K)" if t_val is not None else ""
        log.info("Test source %s%s: %s", sid, t_lbl, _format_metrics(metrics))

    summary = {
        **base_meta,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "val_metrics_by_source": val_metrics_by_source,
        "test_metrics_by_source": test_metrics_by_source,
        "val_metrics_source_summary": val_source_summary,
        "test_metrics_source_summary": test_source_summary,
        "history": history,
    }
    save_model(cfg.checkpoint_path, best_model, summary)
    return best_model, summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the EXAFS GNN on MD-derived Cu spectra.")
    parser.add_argument(
        "--config", required=True, help="YAML file with a top-level 'datasets' list"
    )
    # Every TrainConfig field is overridable; unspecified flags keep dataclass defaults.
    for f in fields(TrainConfig):
        flags = ["--" + f.name.replace("_", "-")]
        if f.name == "checkpoint_path":
            flags.insert(0, "--checkpoint")
        default = f.default
        kwargs = {"dest": f.name, "default": None, "help": f"(default: {default})"}
        if isinstance(default, bool):
            kwargs["action"] = argparse.BooleanOptionalAction
        else:
            kwargs["type"] = type(default)
        parser.add_argument(*flags, **kwargs)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    overrides = {
        f.name: getattr(args, f.name)
        for f in fields(TrainConfig)
        if getattr(args, f.name) is not None
    }
    cfg = TrainConfig(**overrides)
    sources = load_sources_from_yaml(args.config)
    train_model(sources=sources, cfg=cfg)


if __name__ == "__main__":
    main()
