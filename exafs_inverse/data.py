"""HDF5 + extxyz + experimental spectrum loaders and PBC cluster builder."""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import ase.io
import h5py
import numpy as np
import yaml
from ase.neighborlist import neighbor_list

DEFAULT_MAX_NODES = 96
DEFAULT_R_CLUSTER = 6.0
N_K = 400


@dataclass
class DatasetSourceConfig:
    results_h5: str
    extxyz: str
    frame_slice: str = "0:200:2"
    site_to_atom: list[int] | str | None = field(default_factory=lambda: list(range(10)))
    temperature_K: float | None = 300.0


@dataclass
class SnapshotRecord:
    positions: np.ndarray
    cell: np.ndarray
    atomic_numbers: np.ndarray
    absorber_idx: int
    k_grid: np.ndarray
    chi_k: np.ndarray
    frame_id: int
    site_id: int
    temperature_K: float | None = None
    source_id: int = 0


def load_sources_from_yaml(path: str | Path) -> list[DatasetSourceConfig]:
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict) or "datasets" not in cfg:
        raise ValueError(f"{path}: expected a top-level 'datasets' list")
    return [DatasetSourceConfig(**entry) for entry in cfg["datasets"]]


def _load_frames(extxyz: str, frame_slice: str):
    frames = ase.io.read(extxyz, index=frame_slice)
    if not isinstance(frames, list):
        frames = [frames]
    return [
        (
            np.asarray(atoms.get_positions(), dtype=np.float64),
            np.asarray(atoms.get_cell().array, dtype=np.float64),
            np.asarray(atoms.get_atomic_numbers(), dtype=np.int32),
        )
        for atoms in frames
    ]


def load_dataset_records(
    sources: list[DatasetSourceConfig | dict],
) -> list[SnapshotRecord]:
    records: list[SnapshotRecord] = []
    for source_id, src in enumerate(sources):
        if isinstance(src, dict):
            src = DatasetSourceConfig(**src)

        with h5py.File(src.results_h5, "r") as f:
            g = f["site_results"]
            k_grid = np.asarray(g["k_grid"][...], dtype=np.float64)
            chi = np.asarray(g["chi"][...], dtype=np.float32)
            frame_index = np.asarray(g["frame_index"][...], dtype=np.int64)
            site_index = np.asarray(g["site_index"][...], dtype=np.int64)
            success = np.asarray(g["success"][...], dtype=bool)

        if k_grid.shape == (N_K + 1,) and np.isclose(k_grid[0], 0.0):
            warnings.warn(
                f"{src.results_h5}: stripping spurious k=0 column from 401-point k_grid",
                UserWarning,
            )
            k_grid = k_grid[1:]
            chi = chi[:, 1:]
        if k_grid.shape != (N_K,):
            raise ValueError(
                f"{src.results_h5}: k_grid shape {k_grid.shape}, expected ({N_K},)"
            )

        keep = np.flatnonzero(success)
        finite = np.all(np.isfinite(chi[keep]), axis=1)
        if not finite.all():
            warnings.warn(
                f"{src.results_h5}: dropping {int((~finite).sum())} successful rows "
                "with non-finite chi",
                UserWarning,
            )
            keep = keep[finite]
        frame_index = frame_index[keep]
        site_index = site_index[keep]
        chi = chi[keep]

        identity_sites = src.site_to_atom is None or src.site_to_atom == "identity"
        frames = _load_frames(src.extxyz, src.frame_slice)
        if frame_index.size and frame_index.max() >= len(frames):
            raise ValueError(
                f"{src.results_h5}: frame_index {frame_index.max()} out of range "
                f"for {len(frames)} frames from {src.extxyz}[{src.frame_slice}]"
            )
        if (
            not identity_sites
            and site_index.size
            and site_index.max() >= len(src.site_to_atom)
        ):
            raise ValueError(
                f"{src.results_h5}: site_index {site_index.max()} out of range "
                f"for site_to_atom of length {len(src.site_to_atom)}"
            )

        for row in range(len(keep)):
            f_id = int(frame_index[row])
            s_id = int(site_index[row])
            positions, cell, numbers = frames[f_id]
            absorber_idx = s_id if identity_sites else int(src.site_to_atom[s_id])
            if not 0 <= absorber_idx < len(positions):
                raise ValueError(
                    f"absorber index {absorber_idx} out of range for {len(positions)} atoms"
                )
            records.append(
                SnapshotRecord(
                    positions=positions,
                    cell=cell,
                    atomic_numbers=numbers,
                    absorber_idx=absorber_idx,
                    k_grid=k_grid,
                    chi_k=chi[row],
                    frame_id=f_id,
                    site_id=s_id,
                    temperature_K=src.temperature_K,
                    source_id=source_id,
                )
            )
    return records


def extract_pbc_cluster(
    positions: np.ndarray,
    cell: np.ndarray,
    atomic_numbers: np.ndarray,
    absorber_idx: int,
    r_cluster: float = DEFAULT_R_CLUSTER,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positions = np.asarray(positions, dtype=np.float64)
    cell = np.asarray(cell, dtype=np.float64)
    atomic_numbers = np.asarray(atomic_numbers)

    if cell is None or np.allclose(cell, 0.0):
        rel_all = positions - positions[absorber_idx]
        dist_all = np.linalg.norm(rel_all, axis=-1)
        j_idx = np.nonzero((dist_all < r_cluster) & (dist_all > 1e-8))[0]
        order = np.argsort(dist_all[j_idx], kind="stable") if j_idx.size else np.zeros(0, dtype=np.int64)
        j_idx = j_idx[order]
        rel = rel_all[j_idx]
    else:
        inv_cell = np.linalg.inv(cell)
        frac = positions @ inv_cell
        dfrac = frac - frac[absorber_idx]
        dfrac -= np.round(dfrac)

        spacing = 1.0 / np.linalg.norm(inv_cell, axis=0)
        n_max = np.ceil(r_cluster / spacing + 0.5).astype(int)
        shifts = np.array(
            list(itertools.product(*[range(-n, n + 1) for n in n_max])), dtype=np.float64
        )

        vec = (dfrac[:, None, :] + shifts[None, :, :]) @ cell
        dist = np.linalg.norm(vec, axis=-1)
        j_idx, s_idx = np.nonzero((dist < r_cluster) & (dist > 1e-8))
        if j_idx.size == 0:
            order = np.zeros(0, dtype=np.int64)
        else:
            order = np.argsort(dist[j_idx, s_idx], kind="stable")
        j_idx = j_idx[order]
        rel = vec[j_idx, s_idx[order]]

    n_valid = 1 + len(j_idx)
    if n_valid > max_nodes:
        raise ValueError(f"cluster has {n_valid} atoms, exceeds max_nodes={max_nodes}")

    pos = np.zeros((max_nodes, 3), dtype=np.float32)
    pos[1:n_valid] = rel
    numbers = np.zeros(max_nodes, dtype=np.int32)
    numbers[0] = atomic_numbers[absorber_idx]
    numbers[1:n_valid] = atomic_numbers[j_idx]
    node_mask = np.zeros(max_nodes, dtype=bool)
    node_mask[:n_valid] = True
    return pos, numbers, node_mask


def build_cluster_dataset(
    records: list[SnapshotRecord],
    r_cluster: float = DEFAULT_R_CLUSTER,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> dict[str, np.ndarray]:
    if not records:
        raise ValueError("no records to build dataset from")
    k_grid = np.asarray(records[0].k_grid, dtype=np.float32)

    pos, numbers, masks, chi, frame_ids, site_ids, source_ids, temps = (
        [] for _ in range(8)
    )
    for rec in records:
        if rec.k_grid.shape != (N_K,):
            raise ValueError(f"k_grid shape {rec.k_grid.shape}, expected ({N_K},)")
        p, z, m = extract_pbc_cluster(
            rec.positions, rec.cell, rec.atomic_numbers, rec.absorber_idx,
            r_cluster=r_cluster, max_nodes=max_nodes,
        )
        pos.append(p)
        numbers.append(z)
        masks.append(m)
        chi.append(np.asarray(rec.chi_k, dtype=np.float32))
        frame_ids.append(rec.frame_id)
        site_ids.append(rec.site_id)
        source_ids.append(rec.source_id)
        temps.append(np.nan if rec.temperature_K is None else rec.temperature_K)

    return {
        "pos": np.stack(pos).astype(np.float32),
        "atomic_numbers": np.stack(numbers).astype(np.int32),
        "node_mask": np.stack(masks).astype(bool),
        "chi_k": np.stack(chi).astype(np.float32),
        "k_grid": k_grid,
        "frame_id": np.asarray(frame_ids, dtype=np.int32),
        "site_id": np.asarray(site_ids, dtype=np.int32),
        "source_id": np.asarray(source_ids, dtype=np.int32),
        "temperature_K": np.asarray(temps, dtype=np.float32),
    }


def split_by_frame(
    dataset: dict[str, np.ndarray],
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    seed: int = 42,
    split_mode: str = "random",
    holdout_temperatures: list[float] | tuple[float, ...] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    per_row = np.stack([dataset["source_id"], dataset["frame_id"]], axis=1)
    frames, inverse = np.unique(per_row, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)

    rng = np.random.default_rng(seed)
    group = np.empty(len(frames), dtype=np.int8)
    if split_mode == "random":
        perm = rng.permutation(len(frames))
        n_train = round(train_frac * len(frames))
        n_val = round(val_frac * len(frames))
        group[perm[:n_train]] = 0
        group[perm[n_train:n_train + n_val]] = 1
        group[perm[n_train + n_val:]] = 2
    elif split_mode == "block":
        for sid in np.unique(frames[:, 0]):
            idx = np.flatnonzero(frames[:, 0] == sid)
            idx = idx[np.argsort(frames[idx, 1], kind="stable")]
            n_f = len(idx)
            n_train = round(train_frac * n_f)
            n_val = round(val_frac * n_f)
            group[idx[:n_train]] = 0
            group[idx[n_train:n_train + n_val]] = 1
            group[idx[n_train + n_val:]] = 2
    elif split_mode == "loto":
        if not holdout_temperatures:
            raise ValueError("split_mode='loto' requires non-empty holdout_temperatures")
        row_temp = np.asarray(dataset["temperature_K"], dtype=np.float64)
        frame_temp = np.zeros(len(frames), dtype=np.float64)
        frame_temp[inverse] = row_temp
        held = np.zeros(len(frames), dtype=bool)
        for t in holdout_temperatures:
            held |= np.isclose(frame_temp, float(t), rtol=0.0, atol=1e-3)
        group[held] = 2
        remaining = np.flatnonzero(~held)
        perm = remaining[rng.permutation(len(remaining))]
        train_ratio = train_frac / (train_frac + val_frac)
        n_train = round(train_ratio * len(remaining))
        group[perm[:n_train]] = 0
        group[perm[n_train:]] = 1
    else:
        raise ValueError(f"unknown split_mode {split_mode!r}")
    row_group = group[inverse]

    splits = []
    for g in range(3):
        sel = row_group == g
        split = {}
        for key, value in dataset.items():
            if key == "k_grid":
                split[key] = np.array(value, copy=True)
            else:
                split[key] = np.asarray(value)[sel]
        splits.append(split)
    return splits[0], splits[1], splits[2]


def load_experimental_spectrum(
    path: str | Path, k_grid: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path, comments="#", ndmin=2)
    if data.shape[1] != 2:
        raise ValueError(f"{path}: expected 2 columns, got {data.shape[1]}")
    k, chi = data[:, 0], data[:, 1]
    if not (np.all(np.diff(k) > 0) and k.min() >= 0):
        raise ValueError(
            f"{path}: first column is not a strictly increasing non-negative k grid "
            "(are the columns swapped?)"
        )
    if k_grid is None:
        return k, chi
    k_grid = np.asarray(k_grid, dtype=np.float64)
    chi_interp = np.interp(k_grid, k, chi, left=0.0, right=0.0)
    return k_grid, chi_interp


def _infer_fcc_n_cells(n_atoms: int) -> int:
    n = round((n_atoms / 4.0) ** (1.0 / 3.0))
    if n >= 1 and 4 * n**3 == n_atoms:
        return n
    raise ValueError(
        f"cannot infer cubic FCC supercell size n_cells from {n_atoms} atoms "
        "(expected 4 * n_cells^3); pass n_cells explicitly"
    )


def compute_md_ground_truth(
    extxyz_path: str | Path,
    frame_slice: str = "0:200:2",
    frame_indices: list[int] | np.ndarray | None = None,
    absorber_indices: list[int] | None = None,
    n_cells: int | None = None,
    shell1_range: tuple[float, float] | None = None,
    shell2_range: tuple[float, float] | None = None,
) -> dict[str, float | int | tuple[float, float] | None]:
    """Compute MD ground-truth lattice constant and 1st/2nd-shell pair moments.

    When ``n_cells`` is ``None`` it is inferred from the atom count ``4 * n_cells^3``.
    When ``shell1_range`` / ``shell2_range`` are ``None`` they default to FCC midpoint
    windows derived from the mean lattice parameter ``a`` (``[0.55a, 0.853a]`` and
    ``[0.854a, 1.112a]``), preventing high-temperature tail truncation of the 2nd shell.
    """
    frames = ase.io.read(extxyz_path, index=frame_slice)
    if not isinstance(frames, list):
        frames = [frames]
    if frame_indices is not None:
        frames = [frames[int(i)] for i in frame_indices]
    if not frames:
        raise ValueError(f"no frames selected from {extxyz_path}[{frame_slice}]")

    if n_cells is None:
        n_cells = _infer_fcc_n_cells(len(frames[0]))

    a_vals = [float(np.mean(atoms.cell.lengths()) / n_cells) for atoms in frames]
    a_mean = float(np.mean(a_vals))
    if shell1_range is None:
        shell1_range = (0.55 * a_mean, 0.853 * a_mean)
    if shell2_range is None:
        shell2_range = (0.854 * a_mean, 1.112 * a_mean)

    cutoff = max(shell1_range[1], shell2_range[1]) + 0.05
    d1_all, d2_all, temps_kin = [], [], []
    n_abs_total = 0
    for atoms in frames:
        i_idx, d = neighbor_list("id", atoms, cutoff)
        if absorber_indices is None:
            is_abs = np.ones(len(atoms), dtype=bool)
        else:
            is_abs = np.zeros(len(atoms), dtype=bool)
            is_abs[list(absorber_indices)] = True
        n_abs_total += int(is_abs.sum())
        sel = is_abs[i_idx]
        d = d[sel]
        d1_all.append(d[(d >= shell1_range[0]) & (d <= shell1_range[1])])
        d2_all.append(d[(d >= shell2_range[0]) & (d <= shell2_range[1])])
        if atoms.get_velocities() is not None and np.any(atoms.get_velocities() != 0.0):
            temps_kin.append(float(atoms.get_temperature()))

    d1 = np.concatenate(d1_all)
    d2 = np.concatenate(d2_all)
    if d1.size == 0 or d2.size == 0:
        raise ValueError(
            f"empty shell selection: n1={d1.size} in {shell1_range}, n2={d2.size} in {shell2_range}"
        )

    for label, arr, (lo, hi), expected_cn in (
        ("shell 1", d1, shell1_range, 12.0),
        ("shell 2", d2, shell2_range, 6.0),
    ):
        cn = arr.size / max(n_abs_total, 1)
        edge_frac = float(np.mean((arr - lo < 0.02) | (hi - arr < 0.02)))
        if abs(cn - expected_cn) > 0.5 or edge_frac > 0.01:
            warnings.warn(
                f"compute_md_ground_truth: {label} window [{lo:.3f}, {hi:.3f}] A may be "
                f"truncating or overlapping neighbours (mean CN={cn:.2f} vs {expected_cn:.0f}, "
                f"edge_frac={edge_frac:.3f})",
                UserWarning,
            )

    c3_1 = float(np.mean((d1 - np.mean(d1)) ** 3))
    c3_2 = float(np.mean((d2 - np.mean(d2)) ** 3))
    return {
        "a": a_mean,
        "r1_mean": float(np.mean(d1)),
        "r2_mean": float(np.mean(d2)),
        "sigma2_1": float(np.var(d1)),
        "sigma2_2": float(np.var(d2)),
        "c3_1": c3_1,
        "c3_2": c3_2,
        "skew_1": float(c3_1 / (np.var(d1) ** 1.5 + 1e-30)),
        "skew_2": float(c3_2 / (np.var(d2) ** 1.5 + 1e-30)),
        "cn_1": float(d1.size / max(n_abs_total, 1)),
        "cn_2": float(d2.size / max(n_abs_total, 1)),
        "n_frames": len(frames),
        "shell1_range": (float(shell1_range[0]), float(shell1_range[1])),
        "shell2_range": (float(shell2_range[0]), float(shell2_range[1])),
        "temperature_K_kinetic": float(np.mean(temps_kin)) if temps_kin else None,
    }


def generate_strained_rattled_structures(
    base_atoms,
    strains: tuple[float, ...] | list[float] = (-0.04, -0.02, 0.0, 0.02, 0.04),
    rattle_stds: tuple[float, ...] | list[float] = (0.02, 0.05, 0.09),
    n_per_combo: int = 1,
    seed: int = 0,
) -> list:
    rng = np.random.default_rng(seed)
    out = []
    for strain in strains:
        strained = base_atoms.copy()
        strained.set_cell(base_atoms.cell * (1.0 + strain), scale_atoms=True)
        for std in rattle_stds:
            for _ in range(n_per_combo):
                atoms = strained.copy()
                atoms.positions += rng.normal(0.0, std, size=atoms.positions.shape)
                atoms.info["strain"] = float(strain)
                atoms.info["rattle_std"] = float(std)
                out.append(atoms)
    return out
