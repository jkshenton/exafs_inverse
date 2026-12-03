"""Fast synthetic tests of the training pipeline (no external data files needed).

Assumed new ``TrainConfig`` fields (planned in train.py):
  * ``normalize_loss`` -- per-source normalisation of the spectral losses.
  * ``kmin_mse``       -- lower k bound of the k-space MSE term (independent of ``kmin``).
  * ``split_mode``     -- ``"random"`` (default, as before) or ``"block"``: each source's frames are
                          split into contiguous blocks (train / val / test) instead of a random shuffle.
  * ``resume_from``    -- checkpoint (.eqx) whose weights and history are continued; ``epochs`` is the
                          total epoch count, so epochs ``len(history)+1 .. epochs`` are run.
``summary`` gains ``val_metrics_by_source`` / ``test_metrics_by_source``: ``{source_id: metrics}``.
"""

import itertools
import json

import numpy as np
import pytest

from exafs_inverse.model import EXAFSGNN, load_model
from exafs_inverse.train import TrainConfig, train_model

N_K = 400
MAX_NODES = 16
N_FRAMES = 10
N_SITES = 2
A_CU = 3.61

# (damping sigma^2 [A^2], thermal position noise [A]) ~ 100 K vs 500 K: the hot source has a
# much weaker EXAFS amplitude, which the normalised loss must not let dominate/vanish.
SOURCES = {0: (0.002, 0.03), 1: (0.012, 0.09)}

_NN = np.array(
    [
        v
        for v in itertools.product((-1, 0, 1), repeat=3)
        if sorted(abs(x) for x in v) == [0, 1, 1]
    ],
    dtype=float,
) * (A_CU / 2.0)


def _synthetic_chi(pos, mask, k, sigma2):
    r = np.linalg.norm(pos, axis=1)[mask][1:]
    phase = 2.0 * k[:, None] * r[None, :] - 0.5
    amp = np.exp(-2.0 * r / 6.0) / r**2
    return 1.0 * np.exp(-2.0 * sigma2 * k**2) * np.sum(amp * np.sin(phase), axis=1) / k


def _synthetic_dataset(seed=0):
    rng = np.random.default_rng(seed)
    k = (np.arange(1, N_K + 1) * 0.05).astype(np.float64)
    rows = {key: [] for key in ("pos", "z", "mask", "chi", "frame", "site", "source", "temp")}
    for source_id, (sigma2, noise) in SOURCES.items():
        for frame in range(N_FRAMES):
            for site in range(N_SITES):
                pos = np.zeros((MAX_NODES, 3))
                pos[1:13] = _NN + rng.normal(scale=noise, size=_NN.shape)
                mask = np.zeros(MAX_NODES, bool)
                mask[:13] = True
                z = np.where(mask, 29, 0)
                rows["pos"].append(pos)
                rows["z"].append(z)
                rows["mask"].append(mask)
                rows["chi"].append(_synthetic_chi(pos, mask, k, sigma2))
                rows["frame"].append(frame)
                rows["site"].append(site)
                rows["source"].append(source_id)
                rows["temp"].append(100.0 if source_id == 0 else 500.0)
    return {
        "pos": np.stack(rows["pos"]).astype(np.float32),
        "atomic_numbers": np.stack(rows["z"]).astype(np.int32),
        "node_mask": np.stack(rows["mask"]),
        "chi_k": np.stack(rows["chi"]).astype(np.float32),
        "k_grid": k.astype(np.float32),
        "frame_id": np.asarray(rows["frame"], np.int32),
        "site_id": np.asarray(rows["site"], np.int32),
        "source_id": np.asarray(rows["source"], np.int32),
        "temperature_K": np.asarray(rows["temp"], np.float32),
    }


@pytest.fixture(scope="module")
def dataset():
    return _synthetic_dataset()


def _cfg(ckpt, **overrides):
    kwargs = {
        "emb_dim": 8, "hidden_dim": 16, "num_layers": 2, "num_rbf": 8,
        "max_nodes": MAX_NODES, "train_frac": 0.6, "val_frac": 0.2,
        "epochs": 3, "batch_size": 8, "lr": 1e-2, "lr_min": 1e-3, "log_every": 1,
        "checkpoint_path": str(ckpt),
    }
    kwargs.update(overrides)
    return TrainConfig(**kwargs)


def _frames(summary, name):
    return {tuple(f) for f in summary[f"{name}_frames"]}


def test_synthetic_sources_have_different_amplitudes(dataset):
    k = dataset["k_grid"].astype(float)
    win = (k >= 3.0) & (k <= 12.0)
    power = np.sqrt(np.mean((dataset["chi_k"][:, win] * k[win] ** 2) ** 2, axis=1))
    cold = power[dataset["source_id"] == 0].mean()
    hot = power[dataset["source_id"] == 1].mean()
    assert np.all(np.isfinite(dataset["chi_k"])) and hot > 0
    assert cold > 3 * hot


def test_train_normalized_loss_block_split_and_per_source_metrics(tmp_path, dataset):
    ckpt = tmp_path / "block.eqx"
    cfg = _cfg(ckpt, normalize_loss=True, kmin_mse=1.0, split_mode="block")
    model, summary = train_model(dataset=dataset, cfg=cfg)

    assert isinstance(model, EXAFSGNN)
    assert [h["epoch"] for h in summary["history"]] == [1, 2, 3]
    assert np.all(np.isfinite([h["train_loss"] for h in summary["history"]]))
    assert summary["train_config"]["normalize_loss"] is True
    assert summary["train_config"]["kmin_mse"] == 1.0
    assert summary["train_config"]["split_mode"] == "block"

    # per-source metrics for both held-out splits, one entry per source
    for name in ("val", "test"):
        by_source = summary[f"{name}_metrics_by_source"]
        assert {str(s) for s in by_source} == {"0", "1"}
        for metrics in by_source.values():
            for key in ("loss", "k_mse", "r_mse", "ensemble_rfactor_1_6"):
                assert key in metrics and np.isfinite(metrics[key]), (name, key)

    # block split: no frame leakage, all frames used, every source in every split,
    # and within a source each split is one contiguous block of frames
    train_f, val_f, test_f = (_frames(summary, n) for n in ("train", "val", "test"))
    assert not (train_f & val_f) and not (train_f & test_f) and not (val_f & test_f)
    assert train_f | val_f | test_f == {(s, f) for s in SOURCES for f in range(N_FRAMES)}
    label = {}
    for name, fr in (("train", train_f), ("val", val_f), ("test", test_f)):
        label.update({frame: name for frame in fr})
    for source_id in SOURCES:
        seq = [label[(source_id, f)] for f in range(N_FRAMES)]
        assert set(seq) == {"train", "val", "test"}
        assert sum(a != b for a, b in itertools.pairwise(seq)) <= 2, seq

    # checkpoint + JSON summary written, incl. the new per-source metrics
    assert ckpt.exists() and ckpt.with_suffix(".json").exists()
    _, meta = load_model(ckpt)
    assert "test_metrics_by_source" in meta and "val_metrics_by_source" in meta
    json.dumps(meta, default=str)


def test_train_resume_from_checkpoint(tmp_path, dataset):
    first = tmp_path / "first.eqx"
    _, s1 = train_model(dataset=dataset, cfg=_cfg(first, epochs=3))
    h1 = s1["history"]
    assert len(h1) == 3 and first.exists()

    resumed = tmp_path / "resumed.eqx"
    cfg2 = _cfg(resumed, epochs=5, resume_from=str(first))
    model2, s2 = train_model(dataset=dataset, cfg=cfg2)
    h2 = s2["history"]

    assert isinstance(model2, EXAFSGNN)
    assert len(h2) > len(h1)  # history advanced
    assert [h["epoch"] for h in h2] == list(range(1, len(h2) + 1))
    assert h2[: len(h1)] == h1  # previous epochs preserved verbatim
    assert np.all(np.isfinite([h["train_loss"] for h in h2]))
    assert h2[len(h1)]["train_loss"] < h1[0]["train_loss"]  # continued from trained weights

    # same split as the original run, new checkpoint is loadable
    for name in ("train", "val", "test"):
        assert _frames(s2, name) == _frames(s1, name)
    assert resumed.exists()
    loaded, meta = load_model(resumed)
    assert isinstance(loaded, EXAFSGNN)
    assert meta["history"][: len(h1)] == h1


def test_train_validates_cutoffs_and_supports_eval_every(tmp_path, dataset):
    with pytest.raises(ValueError, match="r_cut_abs"):
        train_model(
            dataset=dataset,
            cfg=_cfg(tmp_path / "bad.eqx", r_cluster=5.5, r_cut_abs=6.0, r_on_abs=5.0),
        )
    with pytest.raises(ValueError, match="r_on_abs"):
        train_model(
            dataset=dataset,
            cfg=_cfg(tmp_path / "bad2.eqx", r_cluster=5.5, r_cut_abs=5.5, r_on_abs=5.5),
        )

    ckpt = tmp_path / "eval2.eqx"
    _, summary = train_model(dataset=dataset, cfg=_cfg(ckpt, epochs=4, eval_every=2))
    assert len(summary["history"]) == 4
    assert summary["history"][0]["val_loss"] is not None  # epoch 1 evaluated
    assert summary["history"][1]["val_loss"] is not None  # epoch 2 evaluated
    assert summary["history"][2]["val_loss"] is None      # epoch 3 skipped
    assert summary["history"][3]["val_loss"] is not None  # final epoch 4 evaluated
    src_sum = summary["test_metrics_source_summary"]
    assert "mean_ensemble_rfactor_1_6" in src_sum and "max_ensemble_rfactor_1_6" in src_sum
    assert src_sum["max_ensemble_rfactor_1_6"] >= src_sum["mean_ensemble_rfactor_1_6"] - 1e-12
