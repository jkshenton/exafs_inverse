"""Harmonic FCC spring-model force constants (k1, k2, k1_perp, k2_perp) from an MLIP phonon calc.

Runs a janus-core ``Phonons`` calculation on conventional fcc Cu (3x3x3 supercell, the same 108-atom
periodic network that ``exafs_inverse.ensemble.build_fcc_harmonic_topology`` uses) and projects the
full force-constant matrix onto the model Hessian ``k1 H1 + k2 H2 + k1_perp H1p + k2_perp H2p``.
The JSON output feeds ``inverse --k1-prior / --k2-prior`` (eV/A^2, a in A).

Needs ``janus-core`` and an MLIP (``pip install janus-core mace-torch``) but not JAX, so run it from a
separate venv. Example::

    python phonon_prior.py --arch mace_mp --model mh-1 --calc-kwargs "{'head': 'omat_pbe'}" \\
        --device cuda --a 3.615 --temperature 300 --output phonon_prior.json
"""

import argparse
import ast
import json
import tempfile
from pathlib import Path

import numpy as np

SHELLS = {1: 1.0 / np.sqrt(2.0), 2: 1.0, 3: np.sqrt(1.5), 4: np.sqrt(2.0)}  # in units of a
HBAR_SQRT = 6.582119569e-16 * np.sqrt(1.602176634e-19 / (1e-20 * 1.66053906660e-27))  # eV per sqrt(eV/A^2/amu)
KB = 8.617333262e-5


def bond_hessians(rel, a, shells=(1, 2)):
    """Unit-stiffness (parallel, perpendicular) spring Hessians per shell, rel[i, j] = r_j - r_i."""
    n = len(rel)
    dist = np.linalg.norm(rel, axis=-1)
    out = {}
    for m in shells:
        for perp in (False, True):
            H = np.zeros((3 * n, 3 * n))
            ii, jj = np.nonzero(np.triu(np.abs(dist - SHELLS[m] * a) < 1e-4 * a, k=1))
            for i, j in zip(ii, jj):
                u = rel[i, j] / dist[i, j]
                B = np.eye(3) - np.outer(u, u) if perp else np.outer(u, u)
                for p, q, s in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
                    H[3 * p : 3 * p + 3, 3 * q : 3 * q + 3] += s * B
            out[(m, perp)] = H
    return out


def shell_msrds(Phi, rel, a, T, mass, quantum):
    """Per-shell MSRD (A^2) of the force-constant matrix Phi: classical or Bose-Einstein."""
    n = len(rel)
    w, V = np.linalg.eigh(Phi)
    keep = np.arange(len(w)) >= 3  # drop the three translations
    w, V = w[keep], V[:, keep]
    if quantum:
        lam = w / mass  # mass-weighted eigenvalue, eV/(A^2 amu)
        x = HBAR_SQRT * np.sqrt(lam) / (2 * KB * T)
        var = HBAR_SQRT / (2 * np.sqrt(lam) * np.tanh(x)) / mass
    else:
        var = KB * T / w
    C = (V * var) @ V.T
    C = C.reshape(n, 3, n, 3)
    dist = np.linalg.norm(rel[0], axis=-1)
    out = {}
    for m in SHELLS:
        js = np.nonzero(np.abs(dist - SHELLS[m] * a) < 1e-4 * a)[0]
        u = rel[0, js] / dist[js, None]
        M = C[0, :, 0, :][None] + C[js, :, js, :] - C[0, :, js, :] - np.swapaxes(C[0, :, js, :], -1, -2)
        out[m] = float(np.mean(np.einsum("pi,pij,pj->p", u, M, u)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--arch", default="mace_mp")
    p.add_argument("--model", default="mh-1")
    p.add_argument("--calc-kwargs", default="{'head': 'omat_pbe', 'default_dtype': 'float64'}",
                   help="python-literal dict passed to the janus calculator")
    p.add_argument("--device", default="cpu")
    p.add_argument("--element", default="Cu")
    p.add_argument("--a", type=float, default=None,
                   help="fixed lattice parameter in A (e.g. the experimental value); default: relax the cell")
    p.add_argument("--displacement", type=float, default=0.01)
    p.add_argument("--temperature", type=float, default=300.0, help="K, for the MSRD cross-check")
    p.add_argument("--output", type=Path, default=Path("phonon_prior.json"))
    args = p.parse_args()
    calc_kwargs = ast.literal_eval(args.calc_kwargs)

    from ase.build import bulk
    from ase.filters import FrechetCellFilter
    from ase.optimize import LBFGS
    from janus_core.calculations.phonons import Phonons

    atoms = bulk(args.element, "fcc", a=args.a or 3.6, cubic=True)
    workdir = Path(tempfile.mkdtemp(prefix="phonon_prior_"))
    ph = Phonons(
        struct=atoms, arch=args.arch, model=args.model, device=args.device, calc_kwargs=calc_kwargs,
        supercell=3, displacement=args.displacement, write_results=False, write_full=False, hdf5=False,
        file_prefix=workdir / "phonons",
    )
    if args.a is None:
        LBFGS(FrechetCellFilter(ph.struct), logfile=None).run(fmax=1e-5, steps=200)
    a = float(ph.struct.cell[0, 0])
    ph.calc_force_constants(write_force_constants=False)
    phonon = ph.results["phonon"]

    sc = phonon.supercell
    n = len(sc)
    cell = np.asarray(sc.cell)
    frac = np.asarray(sc.scaled_positions)
    d = frac[None] - frac[:, None]
    rel = (d - np.round(d)) @ cell
    Phi = np.asarray(phonon.force_constants).transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    Phi = 0.5 * (Phi + Phi.T)

    basis = bond_hessians(rel, a)
    keys = list(basis)
    G = np.array([[np.sum(basis[x] * basis[y]) for y in keys] for x in keys])
    b = np.array([np.sum(basis[x] * Phi) for x in keys])
    coef = np.linalg.solve(G, b)
    fit = dict(zip(keys, coef))
    resid = np.linalg.norm(Phi - sum(c * basis[k] for k, c in fit.items())) / np.linalg.norm(Phi)

    mass = float(np.asarray(sc.masses)[0])
    H_fit = sum(c * basis[k] for k, c in fit.items())
    result = {
        "a": a,
        "k1": float(fit[(1, False)]),
        "k2": float(fit[(2, False)]),
        "k1_perp": float(fit[(1, True)]),
        "k2_perp": float(fit[(2, True)]),
        "relative_fit_residual": float(resid),
        "units": {"k": "eV/A^2", "a": "A"},
        "temperature_K": args.temperature,
        "msrd_mlip": {
            "classical": shell_msrds(Phi, rel, a, args.temperature, mass, False),
            "quantum": shell_msrds(Phi, rel, a, args.temperature, mass, True),
        },
        "msrd_spring_model": {
            "classical": shell_msrds(H_fit, rel, a, args.temperature, mass, False),
            "quantum": shell_msrds(H_fit, rel, a, args.temperature, mass, True),
        },
        "source": {"arch": args.arch, "model": args.model, "calc_kwargs": calc_kwargs,
                   "displacement": args.displacement, "supercell": 3, "cell_relaxed": args.a is None},
    }
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
