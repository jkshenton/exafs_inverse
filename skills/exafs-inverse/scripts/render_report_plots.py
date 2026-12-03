#!/usr/bin/env python
"""Render the publication figures (fig0-fig6) of an EXAFS inverse-design report.

CLI-parameterised: works for any trained checkpoint, dataset YAML and
``exafs_inverse.inverse --output-json`` results file.
Each figure is generated only if its inputs are available; the rest are skipped and logged.

Figures written to ``--out-dir``:
  fig0_workflow_diagram.png          always
  fig1_training_curves.png           checkpoint .json with a non-empty ``history``
  fig2_forward_model_validation.png  checkpoint + dataset (--sources-yaml)
  fig3_fft_and_msrd_physics.png      results.h5 (Larch FFT check) and/or inverse JSON fit
  fig4_case_a_md_recovery.png        inverse JSON with ``case_a``
  fig5_case_b_experimental.png       inverse JSON with ``case_b``
  fig6_benchmark_summary.png         inverse JSON with ``case_a`` and/or ``case_b``

Example (from any directory):
  uv run python skills/exafs-inverse/scripts/render_report_plots.py \\
      --out-dir reports/my_run/figures --checkpoint checkpoints/my.eqx \\
      --sources-yaml datasets.yaml --inverse-json checkpoints/inverse_results.json

A JSON manifest (generated / skipped / failed figures) is printed to stdout; progress logs go to
stderr. Exit status is 0 unless a figure failed or an explicitly requested figure was not produced.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.path import Path as MplPath
from matplotlib.ticker import FuncFormatter, MaxNLocator

ROOT = Path(__file__).resolve().parents[3]
if (ROOT / "exafs_inverse").is_dir() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import jax
import jax.numpy as jnp

from exafs_inverse.data import (
    build_cluster_dataset,
    load_dataset_records,
    load_experimental_spectrum,
    load_sources_from_yaml,
    split_by_frame,
)
from exafs_inverse.ensemble import (
    SHELL_COUNTS,
    SHELL_DISTANCES_UNIT,
    build_fcc_harmonic_topology,
    compute_analytical_msrds,
    compute_sqrt_covariance,
    sample_harmonic_clusters,
)
from exafs_inverse.fft import (
    chi_to_k2chi,
    exafs_fft,
    k2chi_to_chi,
    make_k_grid,
)
from exafs_inverse.inverse import make_eps_bank
from exafs_inverse.model import load_model
from exafs_inverse.train import predict_batch

DPI = 240
FIG_DIR = Path(".")

NAVY = "#1b365d"
ORANGE = "#d95f02"
TEAL = "#1b9e77"
PURPLE = "#7570b3"
GRAY = "#666666"
TINT_WARM = "#fde8d7"
TINT_COOL = "#e6f0fa"
GOLD = "#ffd23f"

FIG_FILES = {
    "fig0": "fig0_workflow_diagram.png",
    "fig1": "fig1_training_curves.png",
    "fig2": "fig2_forward_model_validation.png",
    "fig3": "fig3_fft_and_msrd_physics.png",
    "fig4": "fig4_case_a_md_recovery.png",
    "fig5": "fig5_case_b_experimental.png",
    "fig6": "fig6_benchmark_summary.png",
}

DEFAULT_WINDOWS = {"default": (1.0, 3.0), "extended": (1.0, 4.8)}
WINDOW_TITLES = {"default": "Default window", "extended": "Extended multi-shell window"}
REF_LABELS = {
    "fit_a": "Ref fit_a (MD ensemble)",
    "fit_b": r"Ref fit_b (MD static + $\alpha$)",
}
REF_COLORS = [TEAL, PURPLE, GRAY]

XLAB_K = r"$k$ (Å$^{-1}$)"
XLAB_R = r"$R$ (Å)"
YLAB_K2CHI = r"$k^2\chi(k)$ (Å$^{-2}$)"
YLAB_MAG = r"$|\tilde{\chi}(R)|$ (Å$^{-3}$)"
YLAB_RE = r"Re $\tilde{\chi}(R)$ (Å$^{-3}$)"
YLAB_MAG_S = r"$|\tilde{\chi}(R)|$"
YLAB_RE_S = r"Re $\tilde{\chi}(R)$"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.6,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


class Skip(Exception):
    """Raised by a figure function when its required inputs are unavailable."""


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _as_complex(arr) -> np.ndarray:
    """Rebuild a complex128 array from ``[[re, im], ...]`` pairs (shape ``(..., 2)``)."""
    a = np.asarray(arr)
    if np.iscomplexobj(a):
        return a.astype(np.complex128)
    a = a.astype(np.float64)
    if a.ndim >= 2 and a.shape[-1] == 2:
        return a[..., 0] + 1j * a[..., 1]
    return a.astype(np.complex128)


def _f(x) -> float:
    return float("nan") if x is None else float(x)


def _msrd(d: dict, m: int) -> float:
    """MSRD of shell ``m`` from a JSON dict whose keys were stringified."""
    return float(d[str(m)] if str(m) in d else d[m])


def _x64_ctx():
    if hasattr(jax, "enable_x64"):
        return jax.enable_x64(True)
    from jax.experimental import enable_x64

    return enable_x64()


def rfactor_np(chir_p, chir_t, r, rmin, rmax):
    """Complex R-factor over [rmin, rmax]; reduces over the last axis."""
    m = (r >= rmin) & (r <= rmax)
    num = np.sum(np.abs(chir_p[..., m] - chir_t[..., m]) ** 2, axis=-1)
    den = np.sum(np.abs(chir_t[..., m]) ** 2, axis=-1)
    return num / (den + 1e-12)


def new_fig(figsize):
    fig = plt.figure(figsize=figsize, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.08, wspace=0.06, hspace=0.06)
    return fig


def ttl(ax, head: str, sub: str | None = None) -> None:
    """Left-aligned panel title with an optional smaller sub-title line(s) beneath it."""
    n = 0 if sub is None else sub.count("\n") + 1
    ax.set_title(head, loc="left", pad=3 + 10.8 * n + 4)
    if sub:
        ax.annotate(
            sub,
            xy=(0.0, 1.0),
            xycoords="axes fraction",
            xytext=(0, 3),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=9,
            color="0.25",
            linespacing=1.2,
        )


def stacked(fig, spec, heights):
    """Vertically stacked axes sharing x; only the bottom one keeps its tick labels."""
    sub = spec.subgridspec(len(heights), 1, height_ratios=list(heights))
    axes = [fig.add_subplot(sub[0])]
    for i in range(1, len(heights)):
        axes.append(fig.add_subplot(sub[i], sharex=axes[0]))
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    return axes


def line_handle(color, ls="-", lw=1.6, label="", **kw):
    return Line2D([], [], color=color, ls=ls, lw=lw, label=label, **kw)


def plot_r_bands(ax_m, ax_r, curves, rmax, window=None, window_color=TINT_WARM):
    """Plot |chi(R)| on ``ax_m`` and Re chi(R) on ``ax_r`` for a list of curve dicts."""
    for ax in (ax_m, ax_r):
        if window is not None:
            ax.axvspan(window[0], window[1], facecolor=window_color, edgecolor="none", zorder=0)
    for c in curves:
        rr = np.asarray(c["r"])
        sel = rr <= rmax + 1e-9
        chir = np.asarray(c["chir"])
        kw = {"color": c["color"], "ls": c.get("ls", "-"), "lw": c.get("lw", 1.6), "zorder": c.get("z", 3)}
        ax_m.plot(rr[sel], np.abs(chir[sel]), **kw)
        ax_r.plot(rr[sel], chir[sel].real, **kw)
    ax_r.axhline(0.0, color="0.55", lw=0.6, zorder=1)
    for ax in (ax_m, ax_r):
        ax.set_xlim(0.0, rmax)
    ax_m.set_ylim(bottom=0.0)


def save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    log(f"  wrote {path}")
    return path


def lim_from(vals, lo_frac=0.25, hi_frac=0.25, min_span=1e-9):
    v = np.asarray([x for x in vals if np.isfinite(x)], dtype=np.float64)
    lo, hi = float(v.min()), float(v.max())
    span = max(hi - lo, min_span)
    return lo - lo_frac * span, hi + hi_frac * span


def parse_windows(spec: str | None) -> dict[str, tuple[float, float]]:
    """``"default=1.0:3.0,extended=1.0:4.8"`` -> ``{name: (rmin, rmax)}``."""
    out = dict(DEFAULT_WINDOWS)
    if spec:
        for item in spec.split(","):
            name, rng = item.split("=")
            lo, hi = rng.split(":")
            out[name.strip()] = (float(lo), float(hi))
    return out


def case_b_windows(cb: dict | None) -> list[tuple[str, dict]]:
    """Window fits of ``case_b`` in JSON order (everything with an R-space fit result)."""
    if not cb:
        return []
    return [(k, v) for k, v in cb.items() if isinstance(v, dict) and "chir_pred_eval" in v]


def window_of(name: str, res: dict, windows: dict) -> tuple[float, float] | None:
    w = res.get("window")
    if w is not None and len(w) == 2:
        return float(w[0]), float(w[1])
    return windows.get(name)


def short_name(name: str, n: int = 22) -> str:
    return name if len(name) <= n else name[: n // 2 - 1] + "…" + name[-(n - n // 2) :]


# ---------------------------------------------------------------------------
# Shared run context (lazy-loaded inputs)
# ---------------------------------------------------------------------------


class Ctx:
    def __init__(self, args):
        self.args = args
        self.meta: dict = {}
        self.ckpt_path: Path | None = Path(args.checkpoint) if args.checkpoint else None
        self.inv: dict = {}
        self.sources = None
        self.sources_origin: str | None = None
        self.results_h5: Path | None = None
        self._model = None
        self._model_meta = None
        self._topo = None
        self.windows = parse_windows(args.case_b_windows)

        if self.ckpt_path is not None:
            jpath = self.ckpt_path.with_suffix(".json")
            if jpath.exists():
                with open(jpath) as fh:
                    self.meta = json.load(fh).get("metadata", {}) or {}
            else:
                log(f"WARNING: checkpoint companion {jpath} not found; metadata unavailable")
        if args.inverse_json:
            with open(args.inverse_json) as fh:
                self.inv = json.load(fh)
        self._resolve_sources()
        self._resolve_results_h5()

    # -- inputs ---------------------------------------------------------
    def _resolve_sources(self) -> None:
        a = self.args
        if a.sources_yaml:
            self.sources = load_sources_from_yaml(a.sources_yaml)
            self.sources_origin = "yaml"
            return

    def _resolve_results_h5(self) -> None:
        if self.args.results_h5:
            self.results_h5 = Path(self.args.results_h5)
        elif self.sources:
            s = self.sources[0]
            self.results_h5 = Path(s["results_h5"] if isinstance(s, dict) else s.results_h5)

    @property
    def case_a(self) -> dict | None:
        return self.inv.get("case_a")

    @property
    def case_b(self) -> dict | None:
        return self.inv.get("case_b")

    @property
    def b_windows(self) -> list[tuple[str, dict]]:
        return case_b_windows(self.case_b)

    @property
    def msrd_fit(self) -> tuple[str, dict] | None:
        """Harmonic fit used for the MSRD panel: Case A, else the first Case B window."""
        if self.case_a and "k1" in self.case_a:
            return "Case A", self.case_a
        for name, res in self.b_windows:
            if "k1" in res:
                return f"Case B, {name}", res
        return None

    def model(self):
        if self._model is None:
            if self.ckpt_path is None:
                raise Skip("no --checkpoint")
            self._model, self._model_meta = load_model(self.ckpt_path)
        return self._model

    def topo(self):
        if self._topo is None:
            self._topo = build_fcc_harmonic_topology(n_cells=self.args.n_cells)
        return self._topo


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def heldout_eval(ctx: Ctx) -> dict:
    """Evaluate the GNN on the held-out test split (same split as in training)."""
    meta = ctx.meta
    tc = meta.get("train_config") or {}
    model = ctx.model()
    records = load_dataset_records(ctx.sources)
    dataset = build_cluster_dataset(
        records, r_cluster=tc.get("r_cluster", 6.0), max_nodes=tc.get("max_nodes", 96)
    )
    _, _, test = split_by_frame(
        dataset,
        train_frac=tc.get("train_frac", 0.8),
        val_frac=tc.get("val_frac", 0.1),
        seed=int(meta.get("split_seed", tc.get("split_seed", 42))),
    )
    n = len(test["pos"])
    if n == 0:
        raise Skip("held-out test split is empty")
    got = np.unique(np.stack([test["source_id"], test["frame_id"]], axis=1), axis=0)
    if "test_frames" in meta and got.astype(int).tolist() != meta["test_frames"]:
        log("  WARNING: reconstructed test frames differ from checkpoint metadata")
    log(f"  held-out test split: {n} snapshots from {len(got)} frames")

    k_j = jnp.asarray(test["k_grid"])
    preds = []
    for s in range(0, n, 50):
        sl = slice(s, s + 50)
        out = predict_batch(
            model,
            jnp.asarray(test["pos"][sl]),
            jnp.asarray(test["atomic_numbers"][sl]),
            jnp.asarray(test["node_mask"][sl]),
        )
        preds.append(np.asarray(out))
    pred = np.concatenate(preds)
    true = np.asarray(chi_to_k2chi(jnp.asarray(test["chi_k"]), k_j))

    K = np.asarray(make_k_grid(), dtype=np.float64)

    def chir_of(k2chi):
        arr = jnp.asarray(k2chi, dtype=k_j.dtype)
        r, c = exafs_fft(k2chi_to_chi(arr, k_j), k_j)
        return np.asarray(r, dtype=np.float64), np.asarray(c).astype(np.complex128)

    r, chir_pred_snap = chir_of(pred)
    _, chir_true_snap = chir_of(true)
    pred_mean = pred.astype(np.float64).mean(axis=0)
    true_mean = true.astype(np.float64).mean(axis=0)
    _, chir_pred_mean = chir_of(pred_mean)
    _, chir_true_mean = chir_of(true_mean)

    km = (K >= 3.0) & (K <= 18.0)
    rf_k = float(np.sum((pred_mean[km] - true_mean[km]) ** 2) / (np.sum(true_mean[km] ** 2) + 1e-12))
    rf = {
        "k": rf_k,
        "1_3": float(rfactor_np(chir_pred_mean, chir_true_mean, r, 1.0, 3.0)),
        "1_6": float(rfactor_np(chir_pred_mean, chir_true_mean, r, 1.0, 6.0)),
    }
    tm = meta.get("test_metrics") or {}
    log(
        "  ensemble R-factors (computed | checkpoint): "
        f"k {rf['k']:.4f} | {_f(tm.get('ensemble_k_rfactor')):.4f}, "
        f"[1,3] {rf['1_3']:.4f} | {_f(tm.get('ensemble_rfactor_1_3')):.4f}, "
        f"[1,6] {rf['1_6']:.4f} | {_f(tm.get('ensemble_rfactor_1_6')):.4f}"
    )

    rf13_snap = rfactor_np(chir_pred_snap, chir_true_snap, r, 1.0, 3.0)
    rf16_snap = rfactor_np(chir_pred_snap, chir_true_snap, r, 1.0, 6.0)
    order = np.argsort(rf13_snap)
    snaps = []
    for tag, q in (("25th", 0.25), ("75th", 0.75)):
        i = int(order[round(q * (n - 1))])
        snaps.append(
            {
                "tag": tag,
                "frame": int(test["frame_id"][i]),
                "site": int(test["site_id"][i]),
                "true": true[i].astype(np.float64),
                "pred": pred[i].astype(np.float64),
                "rf13": float(rf13_snap[i]),
                "rf16": float(rf16_snap[i]),
            }
        )
    return {
        "n": n, "K": K, "r": r, "true_mean": true_mean, "pred_mean": pred_mean,
        "chir_true_mean": chir_true_mean, "chir_pred_mean": chir_pred_mean, "rf": rf, "snaps": snaps,
    }


def harmonic_ensemble_spectrum(model, topo, a, k1, k2, n_samples, seed, temperature_K):
    """Ensemble-mean k^2 chi and complex chi(R) of a harmonic FCC ensemble (S0^2=1, dE0=0)."""
    eps = make_eps_bank(topo, n_samples, seed)
    pos = sample_harmonic_clusters(a, k1, k2, eps, topo, temperature_K)
    n_s = pos.shape[0]
    z = jnp.broadcast_to(topo.atomic_numbers, (n_s,) + topo.atomic_numbers.shape)
    mask = jnp.broadcast_to(topo.node_mask, (n_s,) + topo.node_mask.shape)
    k2chi = jnp.mean(predict_batch(model, pos, z, mask), axis=0)
    k_j = jnp.asarray(make_k_grid())
    r, chir = exafs_fft(k2chi_to_chi(k2chi, k_j), k_j)
    return (
        np.asarray(k2chi, dtype=np.float64),
        np.asarray(r, dtype=np.float64),
        np.asarray(chir).astype(np.complex128),
    )


def msrd_validation(topo, fit: dict, temperature_K: float, n_mc: int = 2048, seed: int = 2024) -> dict:
    """Analytical vs Monte-Carlo shell MSRDs of a harmonic fit."""
    k1, k2 = float(fit["k1"]), float(fit["k2"])
    analytic = {
        int(m): float(v) for m, v in compute_analytical_msrds(topo, k1, k2, temperature_K).items()
    }
    S_mat = compute_sqrt_covariance(topo, k1, k2, temperature_K)
    eps = make_eps_bank(topo, n_mc, seed)
    dr = (eps.reshape(n_mc, -1) @ S_mat.T).reshape(n_mc, topo.n_atoms, 3)
    mc = {}
    for m, (js, u_hat) in topo.shell_pairs.items():
        d = dr[:, js, :] - dr[:, 0:1, :]
        proj = jnp.einsum("spi,pi->sp", d, u_hat)
        mc[int(m)] = float(jnp.mean(proj**2))
    for m in sorted(analytic):
        extra = ""
        if fit.get("msrds"):
            try:
                extra = f"  json {_msrd(fit['msrds'], m):.5f}"
            except KeyError:
                pass
        log(f"  shell {m}: analytic {analytic[m]:.5f}  MC {mc[m]:.5f}{extra}")
    return {"analytic": analytic, "mc": mc, "n_mc": n_mc}


def fft_vs_larch(path: Path) -> dict:
    """JAX exafs_fft (float32 and float64) against the stored Larch overall average."""
    with h5py.File(path, "r") as f:
        if "aggregates/overall_average" not in f:
            raise Skip(f"{path} has no aggregates/overall_average group")
        g = f["aggregates/overall_average"]
        ref = {
            key: np.asarray(g[key][()], dtype=np.float64)
            for key in ("k", "chi", "r", "chir_re", "chir_im", "chir_mag")
        }
    ref_c = ref["chir_re"] + 1j * ref["chir_im"]

    r32, c32 = exafs_fft(
        jnp.asarray(ref["chi"], dtype=jnp.float32), jnp.asarray(ref["k"], dtype=jnp.float32)
    )
    c32 = np.asarray(c32).astype(np.complex128)
    r32 = np.asarray(r32, dtype=np.float64)

    with _x64_ctx():
        r64, c64 = exafs_fft(jnp.asarray(ref["chi"]), jnp.asarray(ref["k"]))
        c64 = np.asarray(c64).astype(np.complex128)
        r64 = np.asarray(r64, dtype=np.float64)

    out = {
        "r": ref["r"],
        "ref": ref_c,
        "c32": c32,
        "c64": c64,
        "err32": float(np.max(np.abs(c32 - ref_c))),
        "err64": float(np.max(np.abs(c64 - ref_c))),
        "corr32": float(np.corrcoef(np.abs(c32), ref["chir_mag"])[0, 1]),
        "corr64": float(np.corrcoef(np.abs(c64), ref["chir_mag"])[0, 1]),
    }
    log(
        f"  FFT vs Larch: max|d| f32 {out['err32']:.2e} f64 {out['err64']:.2e}; "
        f"corr f32 {out['corr32']:.9f} f64 {out['corr64']:.12f}; "
        f"r-grid dev f32 {np.max(np.abs(r32 - ref['r'])):.1e} f64 {np.max(np.abs(r64 - ref['r'])):.1e}"
    )
    return out


# ---------------------------------------------------------------------------
# Figure 1: training curves
# ---------------------------------------------------------------------------


def fig1_training_curves(ctx: Ctx) -> Path:
    hist = ctx.meta.get("history") or []
    if not hist:
        raise Skip("checkpoint metadata has no non-empty 'history'")
    ep = np.array([h["epoch"] for h in hist])
    tr = np.array([_f(h.get("train_loss")) for h in hist])
    va = np.array([_f(h.get("val_loss")) for h in hist])
    kmse = np.array([_f(h.get("val_k_mse")) for h in hist])
    rmse = np.array([_f(h.get("val_r_mse")) for h in hist])
    rfac = np.array([_f(h.get("val_ensemble_rfactor_1_6")) for h in hist])
    if ctx.meta.get("best_epoch") is not None and np.any(ep == int(ctx.meta["best_epoch"])):
        best = int(ctx.meta["best_epoch"])
    else:
        best = int(ep[int(np.nanargmin(va))])
    ib = int(np.where(ep == best)[0][0])

    fig = new_fig((11, 4.2))
    gs = fig.add_gridspec(1, 2)
    legend_kw = {"loc": "upper center", "bbox_to_anchor": (0.5, -0.22), "ncol": 2, "columnspacing": 1.6}
    plain = FuncFormatter(lambda v, _: f"{v:g}")

    def set_epoch_axis(ax):
        ax.set_xlim(0, ep.max() + 1.5)
        if ep.max() <= 40:
            ticks = [1] + list(range(5, int(ep.max()) + 1, 5)) if ep.max() >= 5 else list(ep)
            ax.set_xticks(ticks)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        ax.set_xlabel("Epoch")

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(ep, tr, color=NAVY, lw=1.8, label="Train loss")
    ax.plot(ep, va, color=ORANGE, lw=1.8, label="Validation loss")
    ax.plot(
        [best], [va[ib]], ls="none", marker="*", ms=16, mfc=GOLD, mec=NAVY, mew=1.0,
        zorder=5, label=f"Best epoch ({best})",
    )
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(plain)
    dx = -70 if best > 0.5 * ep.max() else 70
    ax.annotate(
        f"best epoch {best}\nval loss = {va[ib]:.3f}",
        xy=(best, va[ib]),
        xytext=(dx, 55),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9,
        arrowprops={"arrowstyle": "-|>", "color": GRAY, "lw": 1.0, "shrinkA": 2, "shrinkB": 7},
    )
    set_epoch_axis(ax)
    ax.set_ylabel(r"Loss  (MSE$_k$ + MSE$_R$)")
    ttl(ax, "(a) Training and validation loss")
    ax.legend(**legend_kw)

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(ep, kmse, color=TEAL, lw=1.8, label=r"Val. MSE$_k$")
    ax.plot(ep, rmse, color=PURPLE, lw=1.8, label=r"Val. MSE$_R$")
    set_epoch_axis(ax)
    ax.set_ylabel("Validation MSE")
    ax.set_ylim(0, float(np.nanmax(np.concatenate([kmse, rmse]))) * 1.08)

    if np.any(np.isfinite(rfac) & (rfac > 0)):
        ax2 = ax.twinx()
        ax2.grid(False)
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color(ORANGE)
        ax2.tick_params(axis="y", colors=ORANGE)
        ax2.plot(ep, rfac, color=ORANGE, lw=1.8, marker="o", ms=3.2,
                 label=r"Val. ensemble $R$-factor [1, 6]")
        ax2.axhline(0.02, color=GRAY, ls="--", lw=1.2, label="Target (0.02)")
        if np.isfinite(rfac[ib]):
            ax2.plot([best], [rfac[ib]], ls="none", marker="*", ms=14, mfc=GOLD, mec=NAVY,
                     mew=1.0, zorder=6)
            ax2.annotate(
                f"{rfac[ib]:.4f}", xy=(best, rfac[ib]), xytext=(-30, -24),
                textcoords="offset points", ha="center", va="top", fontsize=9, color=ORANGE,
                arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 0.8, "shrinkA": 1, "shrinkB": 6},
            )
        pos_vals = rfac[np.isfinite(rfac) & (rfac > 0)]
        ax2.set_yscale("log")
        ax2.set_ylim(min(pos_vals.min() / 2.0, 0.01), max(pos_vals.max() * 2.0, 0.04))
        ax2.set_ylabel(r"Ensemble $R$-factor [1, 6]", color=ORANGE)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, **legend_kw)
    else:
        ax.legend(**legend_kw)
    ttl(ax, "(b) Validation errors")
    return save(fig, FIG_FILES["fig1"])


# ---------------------------------------------------------------------------
# Figure 2: forward-model validation on held-out MD
# ---------------------------------------------------------------------------


def fig2_forward_model_validation(ctx: Ctx) -> Path:
    if ctx.ckpt_path is None:
        raise Skip("no --checkpoint")
    if not ctx.sources:
        raise Skip("no dataset available (pass --sources-yaml)")
    H = heldout_eval(ctx)
    K, r = H["K"], H["r"]
    kmask = (K >= 2.0) & (K <= 19.0)
    kp = K[kmask]
    rmax = 6.5

    fig = new_fig((12, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1.0])

    ax, axres = stacked(fig, gs[0, 0], [3.4, 1.0])
    true_k = H["true_mean"][kmask]
    pred_k = H["pred_mean"][kmask]
    ax.plot(kp, true_k, color=NAVY, lw=1.8)
    ax.plot(kp, pred_k, color=ORANGE, lw=1.5, ls="--")
    ax.set_ylabel(YLAB_K2CHI)
    res = pred_k - true_k
    axres.plot(kp, res, color=GRAY, lw=1.1)
    axres.axhline(0.0, color="0.55", lw=0.6)
    lim = float(np.max(np.abs(res))) * 1.3 + 1e-12
    axres.set_ylim(-lim, lim)
    axres.yaxis.set_major_locator(MaxNLocator(3))
    axres.set_ylabel("GNN − True")
    axres.set_xlabel(XLAB_K)
    ax.set_xlim(2, 19)
    ttl(
        ax,
        r"(a) Held-out ensemble $k^2\chi(k)$",
        f"{H['n']} snapshots;  $k$-space $R$-factor = {H['rf']['k']:.4f}",
    )

    ax_m, ax_r = stacked(fig, gs[0, 1], [1.35, 1.0])
    curves = [
        {"r": r, "chir": H["chir_true_mean"], "color": NAVY, "ls": "-", "lw": 1.8},
        {"r": r, "chir": H["chir_pred_mean"], "color": ORANGE, "ls": "--", "lw": 1.5},
    ]
    plot_r_bands(ax_m, ax_r, curves, rmax)
    ax_m.set_ylabel(YLAB_MAG_S)
    ax_r.set_ylabel(YLAB_RE_S)
    ax_r.set_xlabel(XLAB_R)
    ttl(
        ax_m,
        r"(b) Held-out ensemble $\tilde{\chi}(R)$",
        r"$R$-factor [1, 3] = " + f"{H['rf']['1_3']:.4f},   [1, 6] = {H['rf']['1_6']:.4f}",
    )

    for col, snap, letter in ((0, H["snaps"][0], "c"), (1, H["snaps"][1], "d")):
        ax = fig.add_subplot(gs[1, col])
        ax.plot(kp, snap["true"][kmask], color=NAVY, lw=1.7)
        ax.plot(kp, snap["pred"][kmask], color=ORANGE, lw=1.4, ls="--")
        ax.set_xlim(2, 19)
        ax.set_xlabel(XLAB_K)
        ax.set_ylabel(YLAB_K2CHI)
        ttl(
            ax,
            f"({letter}) Single snapshot, {snap['tag']} percentile of [1, 3] error",
            f"MD frame {snap['frame']}, absorber site {snap['site']};  "
            + r"$R$-factor [1, 3] = "
            + f"{snap['rf13']:.3f}",
        )

    fig.legend(
        handles=[
            line_handle(NAVY, "-", 1.8, f"{ctx.args.feff_version} on MD snapshots (held-out truth)"),
            line_handle(ORANGE, "--", 1.5, "GNN prediction"),
        ],
        loc="outside upper center",
        ncol=2,
        columnspacing=2.5,
    )
    return save(fig, FIG_FILES["fig2"])


# ---------------------------------------------------------------------------
# Figure 3: FFT and MSRD physics
# ---------------------------------------------------------------------------


def _fig3_panel_fft(ax, fl: dict, letter: str) -> None:
    below = {"loc": "upper center", "bbox_to_anchor": (0.5, -0.2)}
    r = fl["r"]
    sel = r <= 6.5
    comps = [
        (r"$|\tilde{\chi}(R)|$", NAVY, "o", np.abs(fl["c32"]), np.abs(fl["ref"])),
        (r"Re $\tilde{\chi}(R)$", ORANGE, "s", fl["c32"].real, fl["ref"].real),
        (r"Im $\tilde{\chi}(R)$", TEAL, "^", fl["c32"].imag, fl["ref"].imag),
    ]
    handles = []
    for lab, col, mk, jax_v, ref_v in comps:
        ax.plot(r[sel], jax_v[sel], color=col, lw=1.5, zorder=3)
        ax.plot(
            r[sel][::3], ref_v[sel][::3], ls="none", marker=mk, ms=4.2, mfc="white",
            mec=col, mew=0.9, zorder=4,
        )
        handles.append(
            Line2D([], [], color=col, lw=1.5, marker=mk, ms=4.2, mfc="white", mec=col, mew=0.9, label=lab)
        )
    handles.append(line_handle("0.3", "-", 1.5, "line: JAX (float32)"))
    handles.append(
        Line2D([], [], color="0.3", ls="none", marker="o", ms=4.2, mfc="white", mew=0.9,
               label="markers: Larch")
    )
    ax.axhline(0.0, color="0.55", lw=0.6, zorder=1)
    ax.set_xlim(0, 6.5)
    ax.set_xlabel(XLAB_R)
    ax.set_ylabel(r"$\tilde{\chi}(R)$ (Å$^{-3}$)")
    ttl(
        ax,
        f"({letter}) JAX FFT vs Larch (overall average)",
        r"max $|\Delta\tilde{\chi}|$ = " + f"{fl['err32']:.1e} (float32),  {fl['err64']:.1e} (float64)\n"
        + r"corr($|\tilde{\chi}|$) = " + f"{fl['corr32']:.7f} (float32)",
    )
    ax.legend(handles=handles, ncol=3, columnspacing=1.2, handlelength=1.8, **below)


def _fig3_panel_msrd(ax, msrd: dict, fit: dict, fit_name: str, ctx: Ctx, letter: str) -> None:
    ms = sorted(msrd["analytic"])
    shells = np.array(ms)
    an = np.array([msrd["analytic"][m] for m in ms]) * 1e3
    mc = np.array([msrd["mc"][m] for m in ms]) * 1e3
    gt = (ctx.case_a or {}).get("ground_truth") or {}
    gt_abs, gt_all = gt.get("absorbers_0_9"), gt.get("all_atoms")
    einstein = ctx.inv.get("einstein")
    allv = list(an) + list(mc)

    handles = [
        Line2D([], [], color=ORANGE, lw=1.6, marker="o", ms=7, label="Analytical (harmonic fit)"),
        Line2D([], [], ls="none", marker="o", ms=11, mfc="none", mec=NAVY, mew=1.5,
               label=f"Monte Carlo (S = {msrd['n_mc']})"),
    ]
    if einstein and einstein.get("sigma_atom") is not None:
        ein = 2.0 * float(einstein["sigma_atom"]) ** 2 * 1e3
        ax.axhline(ein, color=GRAY, ls="--", lw=1.4, zorder=2)
        allv.append(ein)
        handles.append(line_handle(GRAY, "--", 1.4, r"Einstein ref. $2\sigma^2_{\rm atom}$ (uncorrelated)"))
    ax.plot(shells, an, color=ORANGE, lw=1.6, marker="o", ms=7, zorder=3)
    ax.plot(shells, mc, ls="none", marker="o", ms=13, mfc="none", mec=NAVY, mew=1.5, zorder=4)
    for gt_d, dx, mk, ms_, col, lab in (
        (gt_abs, -0.14, "*", 13, PURPLE, "MD held-out, absorbers"),
        (gt_all, +0.14, "D", 7, TEAL, "MD held-out, all atoms"),
    ):
        if gt_d and "sigma2_1" in gt_d and "sigma2_2" in gt_d:
            ys = [gt_d["sigma2_1"] * 1e3, gt_d["sigma2_2"] * 1e3]
            ax.plot([1 + dx, 2 + dx], ys, ls="none", marker=mk, ms=ms_, mfc=col, mec="white",
                    mew=0.6, zorder=5)
            allv += ys
            handles.append(Line2D([], [], ls="none", marker=mk, ms=ms_ - 1, mfc=col, mec="white", label=lab))

    a_fit = float(fit["a"])
    ax.set_xticks(shells)
    ax.set_xticklabels(
        [
            f"{m}\n{a_fit * SHELL_DISTANCES_UNIT[m]:.2f} Å\nN = {SHELL_COUNTS[m]}"
            for m in ms
        ]
    )
    ax.set_xlim(shells.min() - 0.5, shells.max() + 0.5)
    ax.set_ylim(*lim_from(allv, 0.3, 0.3))
    ax.set_xlabel("Coordination shell")
    ax.set_ylabel(r"MSRD $\sigma^2_m$ ($10^{-3}$ Å$^2$)")
    ttl(
        ax,
        f"({letter}) Correlated shell MSRDs ({fit_name} fit)",
        r"harmonic FCC, $k_1$ = " + f"{fit['k1']:.3f},  $k_2$ = {fit['k2']:.3f} eV/Å$^2$,  "
        + f"$T$ = {ctx.args.temperature_K:g} K",
    )
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=2,
              fontsize=8.5, labelspacing=0.45)


def fig3_fft_and_msrd_physics(ctx: Ctx) -> Path:
    fl = None
    if ctx.results_h5 is not None and ctx.results_h5.exists():
        try:
            fl = fft_vs_larch(ctx.results_h5)
        except Skip as e:
            log(f"  FFT panel unavailable: {e}")
        except Exception as e:  # noqa: BLE001
            log(f"  FFT panel unavailable ({type(e).__name__}: {e})")
    elif ctx.results_h5 is not None:
        log(f"  FFT panel unavailable: {ctx.results_h5} not found")

    msrd, fit_info = None, ctx.msrd_fit
    if fit_info is not None:
        msrd = msrd_validation(ctx.topo(), fit_info[1], ctx.args.temperature_K)
    if fl is None and msrd is None:
        raise Skip("need results.h5 (aggregates/overall_average) and/or an inverse JSON harmonic fit")

    n_pan = (fl is not None) + (msrd is not None)
    fig = new_fig((11.5, 4.9) if n_pan == 2 else (6.4, 4.9))
    gs = fig.add_gridspec(1, n_pan)
    col, letters = 0, iter("abc")
    if fl is not None:
        _fig3_panel_fft(fig.add_subplot(gs[0, col]), fl, next(letters))
        col += 1
    if msrd is not None:
        _fig3_panel_msrd(fig.add_subplot(gs[0, col]), msrd, fit_info[1], fit_info[0], ctx, next(letters))
    return save(fig, FIG_FILES["fig3"])


# ---------------------------------------------------------------------------
# Figure 4: Case A (MD recovery)
# ---------------------------------------------------------------------------


def fig4_case_a(ctx: Ctx) -> Path:
    ca = ctx.case_a
    if not ca:
        raise Skip("inverse JSON has no 'case_a'")
    a = ctx.args
    r = np.asarray(ca["r_grid"], dtype=np.float64)
    target = _as_complex(ca["chir_target"])
    pred = _as_complex(ca["chir_pred_eval"])
    win = window_of("case_a", ca, {"case_a": tuple(a.case_a_window)})
    hist = np.asarray(ca.get("loss_history") or [], dtype=np.float64)

    init = None
    if ctx.ckpt_path is not None:
        try:
            ia, ik1, ik2 = a.case_a_init
            _, _ri, ci = harmonic_ensemble_spectrum(
                ctx.model(), ctx.topo(), ia, ik1, ik2, a.n_samples, 0, a.temperature_K
            )
            init = {"chir": ci, "r_init": float(rfactor_np(ci, target, r, win[0], win[1]))}
            log(f"  Case A initial-guess R[{win[0]},{win[1]}] = {init['r_init']:.3f}")
        except Exception as e:  # noqa: BLE001
            log(f"  initial-guess curve unavailable ({type(e).__name__}: {e})")

    fig = new_fig((12, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])
    top = gs[0, :].subgridspec(1, 2)
    ax_m = fig.add_subplot(top[0])
    ax_r = fig.add_subplot(top[1])
    curves = [{"r": r, "chir": target, "color": NAVY, "ls": "-", "lw": 2.0, "z": 3}]
    if init is not None:
        curves.append({"r": r, "chir": init["chir"], "color": PURPLE, "ls": ":", "lw": 2.0, "z": 4})
    curves.append({"r": r, "chir": pred, "color": ORANGE, "ls": "--", "lw": 1.7, "z": 5})
    plot_r_bands(ax_m, ax_r, curves, 6.0, window=win)
    ax_m.set_ylabel(YLAB_MAG)
    ax_r.set_ylabel(YLAB_RE)
    ax_m.set_xlabel(XLAB_R)
    ax_r.set_xlabel(XLAB_R)
    ttl(ax_m, r"(a) $|\tilde{\chi}(R)|$: held-out MD target vs harmonic fit")
    ttl(ax_r, r"Re $\tilde{\chi}(R)$ (same curves)")

    ax = fig.add_subplot(gs[1, 0])
    r_eval, r_opt = float(ca["rfactor_eval"]), float(ca["rfactor_opt"])
    if len(hist):
        it = np.arange(len(hist))
        ax.plot(it, hist, color=NAVY, lw=1.6, marker="o", ms=4.5,
                label=rf"$R$-factor, optimisation bank (S = {a.n_samples})")
        ax.set_xlim(-0.5, len(hist) - 0.5)
        ax.annotate(
            f"start {hist[0]:.2f}", xy=(0, hist[0]), xytext=(9, -3), textcoords="offset points",
            va="center", ha="left", fontsize=9,
        )
    ax.axhline(r_eval, color=ORANGE, ls="--", lw=1.6,
               label=rf"Independent evaluation (S = {a.n_eval_samples}): $R_{{\rm eval}}$ = {r_eval:.4f}")
    ax.axhline(r_opt, color=GRAY, ls=":", lw=1.4, label=f"Final optimisation value: {r_opt:.4f}")
    ax.set_yscale("log")
    ys = [r_eval, r_opt] + ([float(hist.max())] if len(hist) else [])
    ax.set_ylim(min(ys) / 2.0, max(ys) * 3.0)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Optimiser iteration")
    ax.set_ylabel(rf"$R$-factor [{win[0]:.1f}, {win[1]:.1f}] Å")
    ttl(ax, "(b) Optimisation trajectory and held-out check")
    ax.legend(loc="upper right", fontsize=8.5)

    ax = fig.add_subplot(gs[1, 1])
    gt = ca.get("ground_truth") or {}
    g1, g2 = gt.get("absorbers_0_9"), gt.get("all_atoms")
    msrds = ca.get("msrds") or {}
    if g1:
        rec = [float(ca["a"]), _msrd(msrds, 1) * 1e3, _msrd(msrds, 2) * 1e3]
        md1 = [g1["a"], g1["sigma2_1"] * 1e3, g1["sigma2_2"] * 1e3]
        series = [("Recovered (harmonic GNN)", ORANGE, rec), ("MD, absorbers", NAVY, md1)]
        if g2:
            series.append(("MD, all atoms", TEAL, [g2["a"], g2["sigma2_1"] * 1e3, g2["sigma2_2"] * 1e3]))
        norm = np.asarray(md1, dtype=np.float64)
        x = np.arange(3)
        w = 0.9 / len(series)
        for i, (lab, col, vals) in enumerate(series):
            vals = np.asarray(vals, dtype=np.float64)
            bars = ax.bar(x + (i - (len(series) - 1) / 2) * w, vals / norm, w * 0.95, color=col, label=lab)
            ax.bar_label(
                bars,
                labels=[f"{v:.3f}" if j == 0 else f"{v:.2f}" for j, v in enumerate(vals)],
                padding=2, fontsize=7.5,
                bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.85},
            )
        ax.axhline(1.0, color=GRAY, ls="--", lw=0.9, zorder=1)
        ax.set_ylim(0, 1.42)
        ax.set_xlim(-0.6, 2.6)
        ax.set_xticks(x)
        ax.set_xticklabels([r"$a$ (Å)", r"$\sigma^2_1$ ($10^{-3}$ Å$^2$)", r"$\sigma^2_2$ ($10^{-3}$ Å$^2$)"])
        ax.set_ylabel("Value / MD (absorbers)")
        ttl(ax, "(c) Recovered vs held-out MD parameters")
        ax.legend(loc="upper center", ncol=len(series), fontsize=8.5, columnspacing=1.2, handlelength=1.2)
    else:
        ms = sorted(int(m) for m in msrds)
        vals = np.array([_msrd(msrds, m) for m in ms]) * 1e3
        bars = ax.bar(np.arange(len(ms)), vals, 0.6, color=ORANGE)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in vals], padding=2, fontsize=8.5)
        ax.set_xticks(np.arange(len(ms)))
        ax.set_xticklabels([f"shell {m}" for m in ms])
        ax.set_ylim(0, vals.max() * 1.25)
        ax.set_ylabel(r"Recovered $\sigma^2_m$ ($10^{-3}$ Å$^2$)")
        ttl(ax, "(c) Recovered shell MSRDs", f"$a$ = {float(ca['a']):.4f} Å (no MD ground truth supplied)")
    ax.grid(axis="x", visible=False)

    handles = [line_handle(NAVY, "-", 2.0, "Held-out MD target")]
    if init is not None:
        ia, ik1, ik2 = a.case_a_init
        handles.append(line_handle(
            PURPLE, ":", 2.0,
            rf"Initial guess ($a$ = {ia:g} Å, $k_1$ = {ik1:g}, $k_2$ = {ik2:g}), $R$ = {init['r_init']:.2f}",
        ))
    handles.append(line_handle(
        ORANGE, "--", 1.7,
        rf"Converged harmonic ensemble (S = {a.n_eval_samples}), $R_{{\rm eval}}$ = {r_eval:.4f}",
    ))
    handles.append(Patch(facecolor=TINT_WARM, edgecolor="none",
                         label=f"Fit window [{win[0]:.1f}, {win[1]:.1f}] Å"))
    fig.legend(handles=handles, loc="outside upper center", ncol=2, columnspacing=2.5, handlelength=2.2)
    return save(fig, FIG_FILES["fig4"])


# ---------------------------------------------------------------------------
# Figure 5: Case B (experimental fit)
# ---------------------------------------------------------------------------


def fig5_case_b(ctx: Ctx) -> Path:
    wins = ctx.b_windows
    if not wins:
        raise Skip("inverse JSON has no 'case_b' window fits")
    a = ctx.args
    K = np.asarray(make_k_grid(), dtype=np.float64)

    exp_path = Path(a.exp_path) if a.exp_path else None

    k2_exp = None
    if exp_path is not None and exp_path.exists():
        try:
            _, chi_exp = load_experimental_spectrum(exp_path, K)
            k2_exp = chi_exp * K**2
        except Exception as e:  # noqa: BLE001
            log(f"  experimental spectrum unreadable ({e}); k-space target curve omitted")
    else:
        reason = f"{exp_path} not found" if exp_path is not None else "no --exp-path provided"
        log(f"  {reason}; k-space target curve omitted (R-space target from JSON)")
    kmask = (K >= 2.0) & (K <= 19.0)

    nrow = len(wins)
    fig = new_fig((12, 3.7 * nrow + 0.1))
    gs = fig.add_gridspec(nrow, 2)
    for row, (key, res) in enumerate(wins):
        win = window_of(key, res, ctx.windows)
        name = WINDOW_TITLES.get(key, f"{key} window")
        la, lb = chr(97 + 2 * row), chr(98 + 2 * row)
        last = row == nrow - 1

        ax = fig.add_subplot(gs[row, 0])
        k2_fit = np.asarray(res["chi_pred_eval"], dtype=np.float64) * K**2
        ax.axvspan(3.0, 18.0, facecolor=TINT_COOL, edgecolor="none", zorder=0)
        if k2_exp is not None:
            ax.plot(K[kmask], k2_exp[kmask], color=NAVY, lw=1.8, zorder=3)
        ax.plot(K[kmask], k2_fit[kmask], color=ORANGE, lw=1.5, ls="--", zorder=4)
        ax.axhline(0.0, color="0.55", lw=0.6, zorder=1)
        ax.set_xlim(2, 19)
        ax.set_ylabel(YLAB_K2CHI)
        if last:
            ax.set_xlabel(XLAB_K)
        sub = f"fit window $R$ = [{win[0]:.1f}, {win[1]:.1f}] Å" if win else None
        ttl(ax, f"({la}) {name}: " + r"$k^2\chi(k)$", sub)

        ax_m, ax_r = stacked(fig, gs[row, 1], [1.35, 1.0])
        r = np.asarray(res["r_grid"], dtype=np.float64)
        curves = [
            {"r": r, "chir": _as_complex(res["chir_target"]), "color": NAVY, "ls": "-", "lw": 1.8},
            {"r": r, "chir": _as_complex(res["chir_pred_eval"]), "color": ORANGE, "ls": "--", "lw": 1.5},
        ]
        plot_r_bands(ax_m, ax_r, curves, 6.0, window=win)
        ax_m.set_ylabel(YLAB_MAG_S)
        ax_r.set_ylabel(YLAB_RE_S)
        if last:
            ax_r.set_xlabel(XLAB_R)
        sub = (
            r"$R_{\rm eval}$ = " + f"{res['rfactor_eval']:.4f}   ·   $a$ = {res['a']:.3f} Å   ·   "
            + r"$\sigma^2_1$ = " + f"{_msrd(res['msrds'], 1):.5f} Å$^2$"
        )
        if "s02" in res and "de0" in res:
            sub += (
                "\n" + r"$S_0^2$ = " + f"{res['s02']:.3f}   ·   "
                + r"$\Delta E_0$ = " + f"{res['de0']:+.2f} eV"
            )
        ttl(ax_m, f"({lb}) {name}: " + r"$\tilde{\chi}(R)$", sub)

    handles = []
    if k2_exp is not None:
        handles.append(line_handle(NAVY, "-", 1.8, f"Experiment ({a.material}, {a.temperature_K:g} K)"))
    else:
        handles.append(line_handle(NAVY, "-", 1.8, r"Experimental target ($R$-space)"))
    handles += [
        line_handle(ORANGE, "--", 1.5, f"Harmonic GNN fit (S = {a.n_eval_samples})"),
        Patch(facecolor=TINT_COOL, edgecolor="none", label=r"$k$-window [3, 18] Å$^{-1}$"),
        Patch(facecolor=TINT_WARM, edgecolor="none", label=r"$R$ fit window"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, columnspacing=2.0)
    return save(fig, FIG_FILES["fig5"])


# ---------------------------------------------------------------------------
# Figure 6: benchmark summary
# ---------------------------------------------------------------------------


def _bar_group(ax, series, group_labels, ymax_pad=1.4):
    n = len(series)
    x = np.arange(len(group_labels))
    width = 0.8 / n
    ymax = 0.0
    for i, (lab, col, vals) in enumerate(series):
        vals = np.asarray(vals, dtype=np.float64)
        if np.any(np.isfinite(vals)):
            ymax = max(ymax, float(np.nanmax(vals)))
        bars = ax.bar(x + (i - (n - 1) / 2) * width, np.nan_to_num(vals), width * 0.94, color=col, label=lab)
        ax.bar_label(
            bars, labels=[f"{v:.4f}" if np.isfinite(v) else "n/a" for v in vals],
            padding=2, fontsize=8.5,
        )
    ax.set_ylim(0, max(ymax, 1e-6) * ymax_pad)
    ax.set_xlim(-0.55, len(group_labels) - 0.45)
    ax.set_xticks(x)
    ax.set_xticklabels(group_labels)
    ax.grid(axis="x", visible=False)


def fig6_benchmark_summary(ctx: Ctx) -> Path:
    ca, wins = ctx.case_a, ctx.b_windows
    if not ca and not wins:
        raise Skip("inverse JSON has neither 'case_a' nor 'case_b'")
    a = ctx.args

    fig = new_fig((11.5, 4.7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.05])

    # (a) R-factors
    ax = fig.add_subplot(gs[0, 0])
    ref = (ctx.case_b or {}).get("reference") if wins else None
    glabels = []
    for key, res in wins:
        w = window_of(key, res, ctx.windows)
        glabels.append(f"[{w[0]:.1f}, {w[1]:.1f}] Å\n({key} window)" if w else f"{key} window")
    if ref and wins:
        series = []
        for i, (rk, rv) in enumerate(ref.items()):
            if isinstance(rv, dict):
                series.append((
                    REF_LABELS.get(rk, f"Ref {rk}"),
                    REF_COLORS[i % len(REF_COLORS)],
                    [_f((rv.get(k) or {}).get("rfactor")) for k, _ in wins],
                ))
        series.append((
            rf"Ours (Harmonic GNN, $S_{{\rm eval}}$ = {a.n_eval_samples})", ORANGE,
            [res["rfactor_eval"] for _, res in wins],
        ))
        _bar_group(ax, series, glabels)
        ttl(ax, f"(a) Experimental {a.material} benchmark")
        ylab = r"R-space $R$-factor (lower is better)"
    else:
        groups = ([("Case A\n(MD, held-out)", ca)] if ca else []) + [
            (gl, res) for gl, (_, res) in zip(glabels, wins)
        ]
        series = [
            (r"Optimisation bank ($R_{\rm opt}$)", GRAY, [float(r["rfactor_opt"]) for _, r in groups]),
            (rf"Independent eval ($R_{{\rm eval}}$, S = {a.n_eval_samples})", ORANGE,
             [float(r["rfactor_eval"]) for _, r in groups]),
        ]
        _bar_group(ax, series, [g for g, _ in groups])
        ttl(ax, "(a) Fit quality: optimisation vs held-out ensemble")
        ylab = r"R-space $R$-factor (lower is better)"
    ax.set_ylabel(ylab)
    ax.legend(loc="upper left", fontsize=8.5)

    # (b) recovered parameters
    sub = gs[1].subgridspec(2, 1, height_ratios=[1.0, 1.25])
    ax_a = fig.add_subplot(sub[0])
    ax_s = fig.add_subplot(sub[1], sharex=ax_a)
    ax_a.tick_params(labelbottom=False)

    cases, xlabels = [], []
    if ca:
        cases.append(ca)
        xlabels.append("Case A\n(MD, held-out)")
    for key, res in wins:
        cases.append(res)
        w = window_of(key, res, ctx.windows)
        xlabels.append(f"Case B\n(exp., [{w[0]:g}, {w[1]:g}] Å)" if w else f"Case B\n({key})")
    gt = ((ca or {}).get("ground_truth") or {}).get("absorbers_0_9")
    n = len(cases)
    xs = np.arange(n)
    a_rec = np.array([c["a"] for c in cases], dtype=np.float64)
    s1 = np.array([_msrd(c["msrds"], 1) for c in cases]) * 1e3
    s2 = np.array([_msrd(c["msrds"], 2) for c in cases]) * 1e3
    label_box = {"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.85}

    a_vals = list(a_rec)
    if a.a_ref is not None:
        a_vals.append(a.a_ref)
        ax_a.axhline(a.a_ref, color=TEAL, ls="--", lw=1.3, zorder=2)
        ax_a.annotate(
            f"Exp. {a.temperature_K:g} K {a.material}: {a.a_ref:.3f} Å", xy=(n - 0.55, a.a_ref),
            xytext=(0, 2), textcoords="offset points", ha="right", va="bottom", fontsize=8.5,
            color=TEAL, bbox=label_box,
        )
    if gt:
        a_vals.append(gt["a"])
        ax_a.axhline(gt["a"], color=NAVY, ls=":", lw=1.5, zorder=2)
        ax_a.annotate(
            f"MD: {gt['a']:.4f} Å", xy=(n - 0.55, gt["a"]), xytext=(0, -2),
            textcoords="offset points", ha="right", va="top", fontsize=8.5, color=NAVY, bbox=label_box,
        )
    ax_a.plot(xs, a_rec, ls="none", marker="o", ms=8, mfc=ORANGE, mec="white", mew=0.8, zorder=5)
    for xv, yv in zip(xs, a_rec):
        ax_a.annotate(
            f"{yv:.3f}", xy=(xv, yv), xytext=(9, 0), textcoords="offset points",
            ha="left", va="center", fontsize=8.5, bbox=label_box, zorder=6,
        )
    ax_a.set_ylim(*lim_from(a_vals, 0.5, 0.5, min_span=0.03))
    ax_a.set_xlim(-0.5, n - 0.5)
    ax_a.set_ylabel(r"$a$ (Å)")
    ttl(ax_a, "(b) Recovered physical parameters")

    s_vals = list(s1) + list(s2)
    handles = [
        Line2D([], [], ls="none", marker="o", ms=7, mfc=ORANGE, mec="white", label=r"Recovered $\sigma^2_1$"),
        Line2D([], [], ls="none", marker="s", ms=7, mfc="white", mec=ORANGE, mew=1.8, label=r"Recovered $\sigma^2_2$"),
    ]
    if a.lit_sigma2_range is not None:
        lo, hi = a.lit_sigma2_range
        ax_s.axhspan(lo, hi, facecolor=TEAL, alpha=0.22, edgecolor="none", zorder=1)
        s_vals += [lo, hi]
        handles.append(Patch(facecolor=TEAL, alpha=0.22, edgecolor="none",
                             label=rf"Lit. $\sigma^2_1$, {a.temperature_K:g} K ({lo:g}–{hi:g})"))
    if gt:
        ax_s.axhline(gt["sigma2_1"] * 1e3, color=NAVY, ls=":", lw=1.5, zorder=2)
        ax_s.axhline(gt["sigma2_2"] * 1e3, color=NAVY, ls="-.", lw=1.5, zorder=2)
        s_vals += [gt["sigma2_1"] * 1e3, gt["sigma2_2"] * 1e3]
        handles[2:2] = [
            line_handle(NAVY, ":", 1.5, r"MD $\sigma^2_1$ (abs.)"),
            line_handle(NAVY, "-.", 1.5, r"MD $\sigma^2_2$ (abs.)"),
        ]
    dx = 0.14
    ax_s.plot(xs - dx, s1, ls="none", marker="o", ms=8, mfc=ORANGE, mec="white", mew=0.8, zorder=5)
    ax_s.plot(xs + dx, s2, ls="none", marker="s", ms=7.5, mfc="white", mec=ORANGE, mew=1.8, zorder=5)
    for xv, yv in zip(xs - dx, s1):
        ax_s.annotate(
            f"{yv:.2f}", xy=(xv, yv), xytext=(-8, 0), textcoords="offset points",
            ha="right", va="center", fontsize=8.5, bbox=label_box, zorder=6,
        )
    for xv, yv in zip(xs + dx, s2):
        ax_s.annotate(
            f"{yv:.2f}", xy=(xv, yv), xytext=(8, 0), textcoords="offset points",
            ha="left", va="center", fontsize=8.5, bbox=label_box, zorder=6,
        )
    ax_s.set_ylim(*lim_from(s_vals, 0.15, 0.15, min_span=1.0))
    ax_s.set_ylabel(r"$\sigma^2$ ($10^{-3}$ Å$^2$)")
    ax_s.set_xticks(xs)
    ax_s.set_xticklabels(xlabels)
    ax_s.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=3,
                fontsize=8.5, columnspacing=1.2, handlelength=1.8)
    return save(fig, FIG_FILES["fig6"])


# ---------------------------------------------------------------------------
# Figure 0: two-stage workflow diagram
# ---------------------------------------------------------------------------


def fig0_workflow(ctx: Ctx) -> Path:
    """Two-stage architecture diagram on an explicit [0, 100] x [0, 56] canvas."""
    a = ctx.args
    tc = ctx.meta.get("train_config") or {}
    feff = a.feff_version

    first = ctx.sources[0] if ctx.sources else None
    if first is not None:
        g = (lambda k: first[k]) if isinstance(first, dict) else (lambda k: getattr(first, k))
        data_name = short_name(Path(g("extxyz")).name)
        n_sites = len(g("site_to_atom"))
        t_src = g("temperature_K")
        t_txt = f"{t_src:g} K" if t_src is not None else f"{a.temperature_K:g} K"
        n_src = len(ctx.sources)
        data_line = f"{n_sites} sites/frame, {t_txt}" + (f" ({n_src} sources)" if n_src > 1 else "")
    else:
        data_name = "MD trajectory (.extxyz)"
        data_line = f"{a.temperature_K:g} K"
    r_cluster = tc.get("r_cluster", 6.0)
    max_nodes = tc.get("max_nodes", 96)
    n_epochs = tc.get("epochs") or len(ctx.meta.get("history") or []) or None
    ckpt_name = short_name(ctx.ckpt_path.name, 28) if ctx.ckpt_path else "gnn.eqx"
    upd = f"update GNN weights ({n_epochs} epochs)" if n_epochs else "update GNN weights"

    fig = plt.figure(figsize=(12.5, 6.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    INK = "#222222"
    CODE_FS, BODY_FS, TITLE_FS = 7.8, 8.6, 9.6

    def band(y0, h, fc, ec, title, subtitle):
        ax.add_patch(
            FancyBboxPatch((1, y0), 98, h, boxstyle="round,pad=0,rounding_size=1.6", fc=fc, ec=ec, lw=1.5, zorder=0)
        )
        ax.text(
            3, y0 + h, title, ha="left", va="center", color="white", fontsize=10, fontweight="bold", zorder=5,
            bbox={"boxstyle": "round,pad=0.38,rounding_size=0.9", "fc": ec, "ec": ec},
        )
        ax.text(3.4, y0 + h - 2.9, subtitle, ha="left", va="center", color=ec, fontsize=8.8, style="italic", zorder=5)

    def card(x, y, w, h, title, lines, ec, fc="white", lw=1.6, title_color=None, step=2.05):
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc=fc, ec=ec, lw=lw, zorder=2)
        )
        n_t = title.count("\n") + 1
        ty = y + h - 1.4 - 0.95 * n_t
        ax.text(
            x + w / 2, ty, title, ha="center", va="center", fontsize=TITLE_FS, fontweight="bold",
            color=title_color or ec, zorder=3, linespacing=1.15,
        )
        top = y + h - 1.4 - 1.9 * n_t - 0.9
        yc = (top + y + 0.7) / 2
        y0 = yc + step * (len(lines) - 1) / 2
        for i, (txt, kind) in enumerate(lines):
            kw = {"c": {"family": "monospace", "fontsize": CODE_FS, "color": "#444444"},
                  "t": {"fontsize": BODY_FS, "color": INK},
                  "s": {"fontsize": 8.0, "color": "#555555", "style": "italic"}}[kind]
            ax.text(x + w / 2, y0 - i * step, txt, ha="center", va="center", zorder=3, **kw)

    def arrow(p0, p1, color=NAVY, lw=1.8, ls="-", ms=15):
        ax.add_patch(
            FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls,
                            shrinkA=0, shrinkB=0, zorder=4, capstyle="butt")
        )

    def u_arrow(x0, y0, x1, y1, ymid, r, color, lw, ls="-", ms=15):
        d = np.sign(ymid - y0)
        sx = np.sign(x1 - x0)
        verts = [(x0, y0), (x0, ymid - d * r), (x0, ymid), (x0 + sx * r, ymid), (x1 - sx * r, ymid),
                 (x1, ymid), (x1, ymid - d * r), (x1, y1)]
        C = MplPath
        codes = [C.MOVETO, C.LINETO, C.CURVE3, C.CURVE3, C.LINETO, C.CURVE3, C.CURVE3, C.LINETO]
        ax.add_patch(
            FancyArrowPatch(path=C(verts, codes), arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls,
                            shrinkA=0, shrinkB=0, zorder=4, fill=True)
        )

    def pill(x, y, w, h, text_lines, ec, fs=8.8, fc="white", color=None):
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}", fc=fc, ec=ec, lw=1.4, zorder=5)
        )
        n = len(text_lines)
        for i, (txt, kw) in enumerate(text_lines):
            ax.text(x + w / 2, y + h / 2 + (n - 1) * 0.95 - i * 1.9, txt, ha="center", va="center",
                    color=color or ec, zorder=6, **{"fontsize": fs, **kw})

    # Stage 1
    band(33.5, 20.8, "#f2f5f9", NAVY, "Stage 1: Offline Training", f"One-time per material: {a.material}")
    y1, h1, w1 = 35.5, 12.0, 18.0
    x1 = [4.0, 27.5, 51.0, 74.5]
    card(x1[0], y1, w1, h1, f"MD + {feff} Data",
         [(data_name, "c"), ("+ results.h5", "c"), (data_line, "t")], NAVY)
    card(x1[1], y1, w1, h1, "PBC Clusters",
         [(rf"$R_{{\mathrm{{cluster}}}}={r_cluster:g}$ Å", "t"), (f"max_nodes = {max_nodes}", "c"), ("data.py", "c")], NAVY)
    card(x1[2], y1, w1, h1, "Smooth Equinox GNN",
         [(r"E(3)-invariant, $C^1$ cutoffs", "t"), (r"$\mathbf{r}\;\mapsto\;k^2\chi(k)$", "t"), ("model.py", "c")],
         NAVY, fc=TINT_COOL, lw=2.2)
    card(x1[3], y1, w1, h1, r"Combined $k+R$ Loss",
         [(r"$\mathcal{L}=\mathrm{MSE}_k+\lambda_R\,\mathrm{MSE}_R$", "t"), ("fft.py, AdamW", "c")], PURPLE)
    for i in range(3):
        arrow((x1[i] + w1, y1 + h1 / 2), (x1[i + 1], y1 + h1 / 2))
    u_arrow(x1[3] + w1 / 2, y1 + h1, x1[2] + w1 / 2, y1 + h1, 51.2, 2.2, NAVY, 1.4, ls=(0, (4, 2.5)), ms=13)
    ax.text((x1[2] + x1[3] + w1) / 2, 52.4, upd, ha="center", va="center",
            fontsize=8.6, style="italic", color=NAVY, zorder=5)

    # Stage 2
    band(1.0, 27.5, "#fdf6f0", ORANGE, "Stage 2: Post-Training Inference & Inverse Design",
         f"Seconds on CPU — no MD or {feff}")
    y2, h2, w2 = 7.5, 12.5, 15.0
    x2 = [3.5, 22.8, 42.1, 61.4]
    card(x2[0], y2, w2, h2, "Physical Parameters\n" + r"$\theta$",
         [(r"$(a,\,k_1,\,k_2,\,S_0^2,\,\Delta E_0)$", "t"), (r"+ fixed CRN draws $\xi$", "t"),
          (rf"($S={a.n_samples}$)", "t")],
         ORANGE)
    card(x2[1], y2, w2, h2, "Harmonic FCC\nEnsemble",
         [(r"$S(\theta)=\sqrt{k_BT}\,H^{+1/2}$", "t"), ("Daleckii–Krein VJP", "t"), ("ensemble.py", "c")], ORANGE)
    card(x2[2], y2, w2, h2, "Frozen GNN",
         [("jax.vmap", "c"), (r"over $S$ clusters", "t"), (r"$\rightarrow\langle k^2\chi(k;\theta)\rangle$", "t")],
         NAVY, fc=TINT_COOL, lw=2.4)
    card(x2[3], y2, w2, h2, "Differentiable\nFFT & Loss",
         [(r"$S_0^2,\,\Delta E_0$ shift", "t"), ("+ Hanning rfft", "t"),
          (r"$\mathcal{R}_R(\tilde{\chi}_{\mathrm{pred}},\tilde{\chi}_{\mathrm{target}})$", "t")], PURPLE)
    for i in range(3):
        arrow((x2[i] + w2, y2 + h2 / 2), (x2[i + 1], y2 + h2 / 2))

    xo, wo = 81.0, 15.5
    card(xo, 6.0, wo, 16.0, "Recovered Outputs",
         [(rf"(validated on $S_{{\mathrm{{eval}}}}={a.n_eval_samples}$)", "s"),
          (r"$\bullet$ Lattice constant $a$", "t"),
          (r"$\bullet$ Force consts $(k_1,\,k_2)$", "t"),
          (r"$\bullet$ Exact MSRDs", "t"),
          (r"$\sigma^2_1\,\ldots\,\sigma^2_4$", "t"),
          (r"$\bullet$ Nuisance $(S_0^2,\,\Delta E_0)$", "t")], TEAL, fc="#eef8f4", lw=1.8, step=1.95)
    arrow((x2[3] + w2, y2 + h2 / 2), (xo, y2 + h2 / 2), color=TEAL, lw=1.8)

    xt = x2[3] + w2 / 2
    pill(xt - 9.0, 23.0, 18.0, 4.2,
         [(r"Target spectrum $\chi_{\mathrm{target}}(k)$", {"fontweight": "bold"}),
          ("(experimental or held-out MD)", {"fontsize": 7.6, "style": "italic"})], PURPLE)
    arrow((xt, 23.0), (xt, y2 + h2), color=PURPLE, lw=1.6, ms=13)

    u_arrow(x2[3] + w2 / 2 - 3, y2, x2[0] + w2 / 2, y2, 4.0, 2.6, ORANGE, 2.8, ms=18)
    ax.text((x2[3] + w2 / 2 - 3 + x2[0] + w2 / 2) / 2, 4.0,
            r"End-to-end autodiff   $\nabla_\theta\,\mathcal{R}_R$   →   L-BFGS-B / Adam",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color=ORANGE, zorder=6,
            bbox={"boxstyle": "round,pad=0.35,rounding_size=0.8", "fc": "#fdf6f0", "ec": "none"})

    # Hand-off
    xh = 54.0
    arrow((xh, y1), (xh, y2 + h2), color=NAVY, lw=2.6, ms=18)
    txt = f"Save & freeze weights ({ckpt_name})"
    pill(xh + 2.0, 29.6, max(24.0, 0.74 * len(txt)), 2.8, [(txt, {"fontweight": "bold"})], NAVY, fs=8.8)

    path = FIG_DIR / FIG_FILES["fig0"]
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    log(f"  wrote {path}")
    return path


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

FIGURES = {
    "fig0": fig0_workflow,
    "fig1": fig1_training_curves,
    "fig2": fig2_forward_model_validation,
    "fig3": fig3_fft_and_msrd_physics,
    "fig4": fig4_case_a,
    "fig5": fig5_case_b,
    "fig6": fig6_benchmark_summary,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", required=True, help="output directory for PNGs")
    p.add_argument("--checkpoint", help="trained .eqx checkpoint (companion .json read automatically)")
    p.add_argument("--sources-yaml", help="YAML with a top-level 'datasets' list (as exafs_inverse.train --config)")
    p.add_argument("--inverse-json", help="JSON from exafs_inverse.inverse --output-json")
    p.add_argument("--exp-path", help="experimental k-chi .dat file (fig5 k-space target curve)")
    p.add_argument("--results-h5", help="results.h5 for the Larch-vs-JAX FFT panel (default: first dataset)")
    p.add_argument("--material", default="Bulk FCC Cu", help="display name (default: 'Bulk FCC Cu')")
    p.add_argument("--feff-version", default="FEFF8", help="label for diagram/legends (default: FEFF8)")
    p.add_argument("--temperature-K", type=float, default=300.0)
    p.add_argument("--n-cells", type=int, default=3, help="harmonic supercell size (default: 3)")
    p.add_argument("--a-ref", type=float, default=None, help="experimental lattice parameter for fig6(b)")
    p.add_argument("--lit-sigma2-range", type=float, nargs=2, metavar=("LO", "HI"), default=None,
                   help="literature sigma^2_1 band in 1e-3 A^2 for fig6(b)")
    p.add_argument("--figures", help="comma-separated subset, e.g. fig0,fig5 (default: all applicable)")
    p.add_argument("--n-samples", type=int, default=64, help="optimisation ensemble size label/initial guess (default 64)")
    p.add_argument("--n-eval-samples", type=int, default=512, help="evaluation ensemble size label (default 512)")
    p.add_argument("--case-a-init", type=float, nargs=3, metavar=("A", "K1", "K2"), default=[3.71, 4.0, 0.5],
                   help="Case A initial guess drawn in fig4 (default: 3.71 4.0 0.5)")
    p.add_argument("--case-a-window", type=float, nargs=2, metavar=("RMIN", "RMAX"), default=[1.0, 4.8],
                   help="Case A fit window in A (used if the JSON has no 'window'; default 1.0 4.8)")
    p.add_argument("--case-b-windows", help="Case B windows 'name=rmin:rmax,...' (default: default=1.0:3.0,extended=1.0:4.8)")
    return p


def main(argv: list[str] | None = None) -> int:
    global FIG_DIR
    args = build_parser().parse_args(argv)
    FIG_DIR = Path(args.out_dir)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    explicit = None
    if args.figures:
        explicit = [s.strip() for s in args.figures.split(",") if s.strip()]
        bad = [s for s in explicit if s not in FIGURES]
        if bad:
            log(f"unknown figure(s): {bad}; choose from {sorted(FIGURES)}")
            return 2
    todo = explicit or list(FIGURES)

    ctx = Ctx(args)
    generated: dict[str, str] = {}
    skipped: dict[str, str] = {}
    failed: dict[str, str] = {}

    for name in todo:
        log(f"[{name}]")
        try:
            generated[name] = str(FIGURES[name](ctx))
        except Skip as e:
            skipped[name] = str(e)
            log(f"  skipped: {e}")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            failed[name] = f"{type(e).__name__}: {e}"

    manifest = {
        "out_dir": str(FIG_DIR.resolve()),
        "generated": generated,
        "skipped": skipped,
        "failed": failed,
    }
    print(json.dumps(manifest, indent=2))

    unmet = [n for n in (explicit or []) if n in skipped]
    return 1 if failed or unmet else 0


if __name__ == "__main__":
    sys.exit(main())
