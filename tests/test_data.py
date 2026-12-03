import os
from pathlib import Path

import ase.io
import h5py
import numpy as np
import pytest
from ase.build import bulk

from exafs_inverse.data import (
    DEFAULT_MAX_NODES,
    DatasetSourceConfig,
    build_cluster_dataset,
    compute_md_ground_truth,
    extract_pbc_cluster,
    load_dataset_records,
    load_experimental_spectrum,
    split_by_frame,
)

# Tests that need external Cu MD/FEFF data run only if EXAFS_TEST_DATA_DIR points at it.
DATA_DIR = Path(os.environ.get("EXAFS_TEST_DATA_DIR", "/nonexistent"))
RESULTS_H5 = DATA_DIR / "pipeline_output" / "results.h5"
EXTXYZ = DATA_DIR / "cu_orthogonal.extxyz"
EXP_DAT = DATA_DIR / "cuexp_k_chi.dat"
EXP_SWAPPED = DATA_DIR / "cuexp.txt"

needs_cu_data = pytest.mark.skipif(
    not (RESULTS_H5.exists() and EXTXYZ.exists() and EXP_DAT.exists()),
    reason="Cu data files not available",
)


@pytest.fixture(scope="module")
def records():
    return load_dataset_records(
        [DatasetSourceConfig(results_h5=str(RESULTS_H5), extxyz=str(EXTXYZ))]
    )


@pytest.fixture(scope="module")
def dataset(records):
    return build_cluster_dataset(records)


@needs_cu_data
def test_load_results_schema(records, dataset):
    assert len(records) == 1000
    assert dataset["chi_k"].shape == (1000, 400)
    assert dataset["k_grid"].shape == (400,)
    assert dataset["pos"].shape == (1000, DEFAULT_MAX_NODES, 3)
    assert dataset["node_mask"].dtype == bool


@needs_cu_data
def test_frame_mapping_0_200_2(records):
    frame_ids = {r.frame_id for r in records}
    site_ids = {r.site_id for r in records}
    assert len(frame_ids) == 100
    assert len(site_ids) == 10
    assert len({(r.frame_id, r.site_id) for r in records}) == 1000
    assert records[0].positions.shape == (256, 3)


@needs_cu_data
def test_pbc_cluster_shells(records):
    rec = records[0]
    pos, numbers, mask = extract_pbc_cluster(
        rec.positions, rec.cell, rec.atomic_numbers, rec.absorber_idx
    )
    assert pos.shape == (DEFAULT_MAX_NODES, 3)
    assert numbers.shape == (DEFAULT_MAX_NODES,)
    assert mask.shape == (DEFAULT_MAX_NODES,)
    np.testing.assert_array_equal(pos[0], [0.0, 0.0, 0.0])
    assert mask[0]
    n_valid = int(mask.sum())
    assert 75 <= n_valid <= DEFAULT_MAX_NODES
    assert np.all(mask[:n_valid]) and not np.any(mask[n_valid:])
    assert np.all(numbers[:n_valid] == 29)
    assert np.all(numbers[n_valid:] == 0)

    d = np.linalg.norm(pos[mask][1:], axis=1)
    assert np.all(np.diff(d) >= 0)
    assert np.sum((d >= 2.2) & (d <= 2.9)) == 12
    assert np.sum((d >= 3.3) & (d <= 3.9)) == 6
    assert np.all(d > 1e-6)
    assert 2.2 < d[0] < 2.9
    assert n_valid == 79


@needs_cu_data
def test_cluster_overflow_raises(records):
    rec = records[0]
    with pytest.raises(ValueError):
        extract_pbc_cluster(
            rec.positions, rec.cell, rec.atomic_numbers, rec.absorber_idx,
            max_nodes=10,
        )


@needs_cu_data
def test_split_by_frame_no_leakage(dataset):
    train, val, test = split_by_frame(dataset)
    total = sum(len(s["frame_id"]) for s in (train, val, test))
    assert total == 1000

    def keys(s):
        return set(zip(s["source_id"].tolist(), s["frame_id"].tolist()))

    k_tr, k_va, k_te = keys(train), keys(val), keys(test)
    assert not (k_tr & k_va)
    assert not (k_tr & k_te)
    assert not (k_va & k_te)
    for s in (train, val, test):
        np.testing.assert_array_equal(s["k_grid"], dataset["k_grid"])
        assert s["k_grid"].shape == (400,)


@needs_cu_data
def test_load_experimental_spectrum():
    k_grid = np.linspace(0.05, 20.0, 400)
    k_raw, _chi_raw = load_experimental_spectrum(EXP_DAT)
    assert k_raw.shape == (505,)
    assert 0.55 <= k_raw.min() and k_raw.max() <= 19.14

    _k, chi = load_experimental_spectrum(EXP_DAT, k_grid=k_grid)
    assert chi.shape == (400,)
    assert np.all(np.isfinite(chi))
    assert np.all(chi[k_grid < k_raw.min()] == 0.0)
    assert np.all(chi[k_grid > k_raw.max()] == 0.0)


@needs_cu_data
@pytest.mark.skipif(not EXP_SWAPPED.exists(), reason="cuexp.txt not present")
def test_swapped_columns_rejected():
    with pytest.raises(ValueError):
        load_experimental_spectrum(EXP_SWAPPED)


@needs_cu_data
def test_compute_md_ground_truth():
    gt = compute_md_ground_truth(EXTXYZ)
    assert gt["a"] == pytest.approx(3.6115, abs=1e-3)
    assert gt["r1_mean"] == pytest.approx(3.6115 / np.sqrt(2), abs=0.02)
    assert gt["sigma2_1"] == pytest.approx(0.0072, abs=0.001)
    assert gt["sigma2_2"] == pytest.approx(0.010, abs=0.002)
    assert gt["sigma2_1"] < gt["sigma2_2"]


# --------------------------------------------------------------------------- synthetic (self-contained)


def _make_split_dataset(temps, n_frames=20, n_sites=2):
    source_id, frame_id, site_id, temperature_K = [], [], [], []
    for sid, temp in enumerate(temps):
        for fid in range(n_frames):
            for site in range(n_sites):
                source_id.append(sid)
                frame_id.append(fid)
                site_id.append(site)
                temperature_K.append(temp)
    n = len(source_id)
    return {
        "pos": np.zeros((n, 4, 3), dtype=np.float32),
        "atomic_numbers": np.zeros((n, 4), dtype=np.int32),
        "node_mask": np.ones((n, 4), dtype=bool),
        "chi_k": np.zeros((n, 400), dtype=np.float32),
        "k_grid": np.linspace(0.05, 20.0, 400),
        "frame_id": np.asarray(frame_id, dtype=np.int32),
        "site_id": np.asarray(site_id, dtype=np.int32),
        "source_id": np.asarray(source_id, dtype=np.int32),
        "temperature_K": np.asarray(temperature_K, dtype=np.float32),
    }


def _frame_keys(split):
    return set(zip(split["source_id"].tolist(), split["frame_id"].tolist()))


def test_load_format4_401_kgrid_and_identity_site_map(tmp_path):
    rng = np.random.default_rng(0)
    base = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((2, 2, 2))
    frames = []
    for _ in range(4):
        at = base.copy()
        at.positions += rng.normal(0.0, 0.02, size=at.positions.shape)
        frames.append(at)
    extxyz = tmp_path / "traj.extxyz"
    ase.io.write(str(extxyz), frames, format="extxyz")

    k_grid = np.round(np.arange(401) * 0.05, 2)
    k = k_grid[1:]
    chi = np.full((8, 401), np.nan, dtype=np.float32)
    for row in range(8):
        chi[row, 1:] = np.sin(2.0 * k * 2.55 + 0.3 * row) / k
    results = tmp_path / "results.h5"
    with h5py.File(results, "w") as f:
        g = f.create_group("site_results")
        g.create_dataset("k_grid", data=k_grid)
        g.create_dataset("chi", data=chi)
        g.create_dataset("frame_index", data=np.array([0, 0, 1, 1, 2, 2, 3, 3]))
        g.create_dataset("site_index", data=np.array([12, 25, 12, 25, 12, 25, 12, 25]))
        g.create_dataset("success", data=np.ones(8, dtype=bool))

    def make_cfg(site_to_atom):
        return DatasetSourceConfig(
            results_h5=str(results),
            extxyz=str(extxyz),
            frame_slice=":",
            site_to_atom=site_to_atom,
            temperature_K=200.0,
        )

    with pytest.warns(UserWarning, match=r"k\s*=\s*0"):
        records = load_dataset_records([make_cfg("identity")])
    assert len(records) == 8
    for r in records:
        assert r.k_grid.shape == (400,)
        assert r.chi_k.shape == (400,)
        assert np.all(np.isfinite(r.chi_k))
    assert records[0].absorber_idx == 12
    assert records[1].absorber_idx == 25

    records_none = load_dataset_records([make_cfg(None)])
    assert [r.absorber_idx for r in records_none] == [r.absorber_idx for r in records]
    for a, b in zip(records, records_none):
        np.testing.assert_array_equal(a.chi_k, b.chi_k)


def test_split_by_frame_block_mode():
    ds = _make_split_dataset([100.0, 300.0], n_frames=20, n_sites=2)
    train, val, test = split_by_frame(ds, train_frac=0.6, val_frac=0.2, split_mode="block")

    assert len(train["frame_id"]) + len(val["frame_id"]) + len(test["frame_id"]) == 80
    assert not (_frame_keys(train) & _frame_keys(val))
    assert not (_frame_keys(train) & _frame_keys(test))
    assert not (_frame_keys(val) & _frame_keys(test))

    for sid in (0, 1):
        frames = {}
        for name, split in (("train", train), ("val", val), ("test", test)):
            m = split["source_id"] == sid
            frames[name] = np.unique(split["frame_id"][m])
            assert frames[name].size > 0
        assert frames["train"].size == 12
        assert frames["val"].size == 4
        assert frames["test"].size == 4
        assert frames["train"].max() < frames["val"].min()
        assert frames["val"].min() <= frames["val"].max() < frames["test"].min()


def test_split_by_frame_loto_mode():
    ds = _make_split_dataset([100.0, 300.0, 500.0], n_frames=10, n_sites=2)
    train, val, test = split_by_frame(
        ds,
        train_frac=0.8,
        val_frac=0.2,
        split_mode="loto",
        holdout_temperatures=[300.0],
    )

    assert len(test["frame_id"]) == 20
    assert np.all(test["temperature_K"] == 300.0)
    assert not np.any(train["temperature_K"] == 300.0)
    assert not np.any(val["temperature_K"] == 300.0)
    assert len(train["frame_id"]) + len(val["frame_id"]) == 40
    assert not (_frame_keys(train) & _frame_keys(val))
    assert _frame_keys(train) | _frame_keys(val) == {
        (sid, fid) for sid in (0, 2) for fid in range(10)
    }


def test_compute_md_ground_truth_includes_cumulants(tmp_path):
    rng = np.random.default_rng(0)
    base = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((2, 2, 2))
    frames = []
    for _ in range(20):
        at = base.copy()
        at.positions += 0.05 * (rng.gamma(2.0, 1.0, size=at.positions.shape) - 2.0)
        frames.append(at)
    extxyz = tmp_path / "skewed.extxyz"
    ase.io.write(str(extxyz), frames, format="extxyz")

    gt = compute_md_ground_truth(extxyz, frame_slice=":", n_cells=2)
    for key in ("c3_1", "c3_2", "skew_1", "skew_2"):
        assert key in gt
        assert np.isfinite(gt[key]), key
        assert isinstance(gt[key], float)


def test_generate_strained_rattled_structures():
    from ase import Atoms

    from exafs_inverse.data import generate_strained_rattled_structures

    base = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((2, 2, 2))
    out = generate_strained_rattled_structures(
        base,
        strains=(-0.03, 0.0, 0.03),
        rattle_stds=(0.02, 0.08),
        n_per_combo=2,
        seed=0,
    )
    assert len(out) == 3 * 2 * 2
    assert all(isinstance(a, Atoms) for a in out)
    assert all(len(a) == len(base) for a in out)

    base_len = base.cell.lengths()
    scale = np.array([np.mean(a.cell.lengths() / base_len) for a in out])
    np.testing.assert_allclose(
        np.unique(np.round(scale, 6)), [0.97, 1.0, 1.03], rtol=1e-5
    )

    for a in out:
        ideal = base.get_scaled_positions() @ a.cell.array
        dev = a.positions - ideal
        assert np.sqrt(np.mean(dev**2)) > 1e-3


def test_compute_md_ground_truth_high_t_auto_windows_and_truncation_warning(tmp_path):
    rng = np.random.default_rng(7)
    base = bulk("Cu", "fcc", a=3.63, cubic=True).repeat((3, 3, 3))
    frames = []
    # High-T (~500 K) displacements with sigma_atom ~ 0.10 A -> pair sigma ~ 0.14 A
    for _ in range(30):
        at = base.copy()
        at.positions += rng.normal(0.0, 0.095, size=at.positions.shape)
        at.set_velocities(rng.normal(0.0, 0.01, size=at.positions.shape))
        frames.append(at)
    extxyz = tmp_path / "hot.extxyz"
    ase.io.write(str(extxyz), frames, format="extxyz")

    # Auto n_cells (=3) and FCC midpoint windows avoid truncating the 2nd-shell tail
    gt_auto = compute_md_ground_truth(extxyz, frame_slice=":")
    assert gt_auto["a"] == pytest.approx(3.63, abs=1e-4)
    assert gt_auto["cn_1"] == pytest.approx(12.0, abs=0.2)
    assert gt_auto["cn_2"] == pytest.approx(6.0, abs=0.2)
    assert gt_auto["n_frames"] == 30
    assert gt_auto["temperature_K_kinetic"] is not None and gt_auto["temperature_K_kinetic"] > 0.0

    # Legacy tight window (3.3, 3.9) clips the upper tail at high T and triggers a warning
    with pytest.warns(UserWarning, match="shell 2"):
        gt_tight = compute_md_ground_truth(
            extxyz, frame_slice=":", shell1_range=(2.2, 2.9), shell2_range=(3.3, 3.9)
        )
    assert gt_tight["sigma2_2"] < 0.92 * gt_auto["sigma2_2"]
