#!/usr/bin/env python3
"""Compare `debye_saxs` with FoXS and with measured SAXS data of six proteins.

Usage:
    pip install diff-biophys biotite hydride scipy matplotlib
    python fetch_data.py
    python benchmark_SAXS.py [--figure saxs_validation.png]

See README.md for the method and for how the files in foxs/ were made.
"""

import argparse
from pathlib import Path

import biotite.structure as struc
import biotite.structure.io.pdb as pdb
import hydride
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from diff_biophys.saxs import RADII, VOLUMES, accessible_area, debye_saxs  # noqa: E402

HERE = Path(__file__).parent
# protein, structure, SASBDB entry, factor from the q unit of the file to 1/Angstrom
PROTEINS = [
    ("Ubiquitin", "1UBQ", "SASDAQ2", 0.1),
    ("Lysozyme", "1AKI", "SASDPT4", 1.0),
    ("Carbonic anhydrase 2", "SASDFP8", "SASDFP8", 0.1),
    ("Serum albumin", "SASDBT4", "SASDBT4", 0.1),
    # Not used to design the hydration shell
    ("Ribonuclease A", "7RSA", "SASDPP4", 1.0),
    ("Xylanase", "2DFC", "SASDPS4", 1.0),
]
Q_MAX = 0.3
Q_FIT = np.linspace(0, Q_MAX, 31)
VOLUME_RANGE = (0.86, 1.16)  # FoXS and CRYSOL also let the data adjust the volumes ...
SHELL_RANGE = (0.0, 0.06)  # ... and the density of the shell (e/A^3)

# International Tables for Crystallography C, table 6.1.1.4: a1-a4, b1-b4, c
CROMER_MANN = {
    "H": (0.493002, 0.322912, 0.140191, 0.040810, 10.5109, 26.1257, 3.14236, 57.7997, 0.003038),
    "C": (2.31000, 1.02000, 1.58860, 0.865000, 20.8439, 10.2075, 0.568700, 51.6512, 0.215600),
    "N": (12.2126, 3.13220, 2.01250, 1.16630, 0.005700, 9.89330, 28.9975, 0.582600, -11.529),
    "O": (3.04850, 2.28680, 1.54630, 0.867000, 13.2771, 5.70110, 0.323900, 32.9089, 0.250800),
    "S": (6.90530, 5.20340, 1.43790, 1.58630, 1.46790, 22.2151, 0.253600, 56.1720, 0.866900),
}
ELEMENTS = list(CROMER_MANN)


def form_factor(element: str, q: np.ndarray) -> np.ndarray:
    """Vacuum form factor f(q) of a neutral atom."""
    p = CROMER_MANN[element]
    return p[8] + sum(
        a * np.exp(-b * (q / (4 * np.pi)) ** 2) for a, b in zip(p[:4], p[4:8], strict=True)
    )


def load_protein(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Coordinates and elements of the amino acids, with hydrogens added by hydride."""
    atoms = pdb.PDBFile.read(path).get_structure(
        model=1, altloc="occupancy", extra_fields=["charge"]
    )
    atoms = atoms[struc.filter_amino_acids(atoms) & ~np.isin(atoms.element, ["H", "D"])]
    atoms.bonds = struc.connect_via_residue_names(atoms)
    atoms, _ = hydride.add_hydrogen(atoms)
    return np.round(atoms.coord.astype(float), 3), atoms.element  # as in a PDB file


def load_data(path: Path, q_factor: float) -> np.ndarray:
    """Rows of q (1/Angstrom), intensity, error, up to Q_MAX."""
    rows = []
    for line in path.read_text(errors="ignore").splitlines():
        try:
            row = [float(x) for x in line.split()[:3]]
        except ValueError:
            continue
        if len(row) == 3 and row[0] > 0 and row[2] > 0:
            rows.append([row[0] * q_factor, *row[1:]])
    data = np.array(rows)
    return data[data[:, 0] <= Q_MAX]


def package_profile(
    coords: np.ndarray,
    elements: np.ndarray,
    q: np.ndarray,
    volume_scale: float = 1.0,
    shell_density: float = 0.0,
) -> np.ndarray:
    """I(q) from `debye_saxs`, one q at a time to limit memory."""
    f = jnp.array(np.stack([form_factor(e, q) for e in elements]))
    kernel = jax.jit(
        lambda x, q_i, f_i, volumes, radii: debye_saxs(
            x,
            q_i,
            f_i,
            volumes,
            volume_scale=volume_scale,
            radii=radii,
            shell_density=shell_density,
        )
    )
    x = jnp.array(coords)
    # The surface is calculated again for each q, so leave it out if it is not needed
    v = jnp.array([VOLUMES[e] for e in elements])
    r = jnp.array([RADII[e] for e in elements]) if shell_density > 0 else None
    return np.array(
        [float(kernel(x, jnp.array(q[i : i + 1]), f[:, i : i + 1], v, r)[0]) for i in range(len(q))]
    )


class PairSums:
    """Sums over pairs for each pair of elements, to try many solvents quickly.

    Used to search for the best solvent, for the wrong structures and for the solvent term of
    FoXS (`width=16`). The other reported numbers come from `debye_saxs`.
    """

    def __init__(self, coords: np.ndarray, elements: np.ndarray, q: np.ndarray, bin_width=0.01):
        area = np.asarray(
            accessible_area(jnp.array(coords), jnp.array([RADII[e] for e in elements]))
        )
        groups = [(coords[elements == e], np.ones((elements == e).sum())) for e in ELEMENTS]
        groups.append((coords[area > 0], area[area > 0]))  # the hydration shell
        n_bins = int(np.linalg.norm(np.ptp(coords, axis=0)) / bin_width) + 3
        sinc = np.sinc(q[:, None] * np.arange(n_bins) * bin_width / np.pi)
        self.q = q
        self.sums = np.zeros((len(q), len(groups), len(groups)))
        for i, (a, weights_a) in enumerate(groups):
            for j, (b, weights_b) in enumerate(groups[i:], start=i):
                histogram = np.zeros(n_bins)
                for start in range(0, len(a), 500):
                    block = a[start : start + 500]
                    weights = (weights_a[start : start + 500, None] * weights_b).ravel()
                    squared = (block**2).sum(1)[:, None] + (b**2).sum(1) - 2 * block @ b.T
                    position = np.sqrt(np.maximum(squared, 0)).ravel() / bin_width
                    index = position.astype(int)
                    upper = weights * (position - index)
                    histogram += np.bincount(index, weights - upper, minlength=n_bins)
                    histogram += np.bincount(index + 1, upper, minlength=n_bins)
                self.sums[:, i, j] = self.sums[:, j, i] = sinc @ histogram

    def profile(
        self, volume_scale: float = 1.0, shell_density: float = 0.0, width: float = 4.0
    ) -> np.ndarray:
        v = np.array([VOLUMES[e] * volume_scale for e in ELEMENTS])[:, None]
        f = np.array([form_factor(e, self.q) for e in ELEMENTS])
        f = f - 0.334 * v * np.exp(-(self.q**2) * v ** (2 / 3) / (width * np.pi))
        water = (form_factor("O", self.q) + 2 * form_factor("H", self.q)) / 10
        f = np.concatenate([f, [3.0 * shell_density * water]])
        return np.einsum("aq,qab,bq->q", f, self.sums, f)


def interpolate(q: np.ndarray, profile: np.ndarray, q_new: np.ndarray) -> np.ndarray:
    return np.exp(CubicSpline(q, np.log(profile))(q_new))


def fit(data: np.ndarray, model: np.ndarray) -> tuple[float, np.ndarray]:
    """Reduced chi-square and fitted curve, after fitting a scale and a constant."""
    _, intensity, error = data.T
    weights = error**-2 / (error**-2).sum()
    centred = model - weights @ model
    slope = (weights @ (centred * intensity)) / (weights @ centred**2)
    fitted = weights @ intensity + slope * centred
    return float((((fitted - intensity) / error) ** 2).sum() / (len(data) - 2)), fitted


def fit_solvent(data: np.ndarray, pairs: PairSums, with_shell: bool) -> tuple[float, float]:
    """Volume scale and shell density with the lowest chi-square."""

    def chi2(x: np.ndarray) -> float:
        profile = pairs.profile(x[0], x[1] / 10 if with_shell else 0.0)
        return fit(data, interpolate(pairs.q, profile, data[:, 0]))[0]

    bounds = [VOLUME_RANGE, tuple(10 * x for x in SHELL_RANGE)]  # similar steps for both
    starts = [(1.0, 0.1), (1.05, 0.3)]
    best = min(
        (
            minimize(
                chi2,
                start,
                method="Nelder-Mead",
                bounds=bounds,
                options={"xatol": 1e-3, "fatol": 1e-3},
            )
            for start in starts
        ),
        key=lambda result: result.fun,
    )
    return float(best.x[0]), float(best.x[1] / 10) if with_shell else 0.0


def compare_with_foxs_sum() -> None:
    """Same atoms, same form factors, no shell: only the pair sum can differ."""
    print("Debye sum against the exact calculation of FoXS (largest relative difference)")
    for structure in ("1UBQ", "1AKI", "SASDFP8"):
        q, reference = np.loadtxt(HERE / "foxs" / f"{structure}_exact.tsv").T
        coords, elements = load_protein(HERE / f"{structure}.pdb")
        v = np.array([VOLUMES[e] for e in elements])[:, None]
        f = np.stack([form_factor(e, q) for e in elements])
        # FoXS uses 16 pi where the Fourier transform of Fraser's Gaussian gives 4 pi
        f -= 0.334 * v * np.exp(-(q**2) * v ** (2 / 3) / (16 * np.pi))
        kernel = jax.jit(debye_saxs)
        x = jnp.array(coords)
        ours = np.array(
            [
                float(kernel(x, jnp.array(q[i : i + 1]), jnp.array(f[:, i : i + 1]))[0])
                for i in range(len(q))
            ]
        )
        package = package_profile(coords, elements, q)
        print(
            f"  {structure:8s} {len(coords):5d} atoms   FoXS solvent term: "
            f"{np.abs(ours / reference - 1).max():.1e}   package solvent term: "
            f"{package[20] / reference[20] - 1:+.1%} at q = {q[20]:.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figure", help="write a figure to this file")
    args = parser.parse_args()

    compare_with_foxs_sum()

    structures = {s: load_protein(HERE / f"{s}.pdb") for _, s, _, _ in PROTEINS}
    pairs = {s: PairSums(*atoms, Q_FIT) for s, atoms in structures.items()}
    curves = []
    print(
        "\nReduced chi-square against measured data, q <= 0.3 1/A (fitted volume scale, shell density)"
    )
    print(
        f"{'':30s}{'default':>8s}{'volumes':>9s}{'':8s}{'+ shell':>8s}{'':16s}{'FoXS':>6s}{'16 pi':>7s}"
    )
    wrong_lines = []
    for name, structure, entry, q_factor in PROTEINS:
        data = load_data(HERE / f"{entry}.dat", q_factor)
        volumes_only = fit_solvent(data, pairs[structure], with_shell=False)
        both = fit_solvent(data, pairs[structure], with_shell=True)
        chi2, fitted = [], None
        for solvent in ((1.0, 0.0), volumes_only, both):
            profile = package_profile(*structures[structure], Q_FIT, *solvent)
            value, fitted = fit(data, interpolate(Q_FIT, profile, data[:, 0]))
            chi2.append(value)
        q_foxs, i_foxs = np.loadtxt(HERE / "foxs" / f"{entry}_fit.tsv").T
        foxs, foxs_curve = fit(data, interpolate(q_foxs, i_foxs, data[:, 0]))
        narrow, _ = fit(data, interpolate(Q_FIT, pairs[structure].profile(width=16), data[:, 0]))
        print(
            f"{name + ' ' + entry:30s}{chi2[0]:8.1f}{chi2[1]:9.1f} ({volumes_only[0]:.2f}) "
            f"{chi2[2]:8.1f} ({both[0]:.2f}, {both[1]:.3f}) {foxs:6.1f}{narrow:7.1f}"
        )
        wrong = []
        for other in pairs:
            if other != structure:
                profile = pairs[other].profile(*fit_solvent(data, pairs[other], with_shell=True))
                wrong.append(f"{other} {fit(data, interpolate(Q_FIT, profile, data[:, 0]))[0]:.0f}")
        wrong_lines.append(f"  {name:22s}{chi2[2]:6.1f}   wrong: {', '.join(wrong)}")
        curves.append((f"{name} ({entry})", data, fitted, foxs_curve, chi2[2], foxs))
    print("\nRight and wrong structures, volumes and shell fitted", *wrong_lines, sep="\n")

    if args.figure:
        draw(curves, args.figure)


def draw(curves: list, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, blue, orange = "#191919", "#666666", "#257de0", "#d9622b"
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": ink})
    fig = plt.figure(figsize=(8.6, 9.8), dpi=200, facecolor="white")
    grid = fig.add_gridspec(len(curves) // 2, 2, hspace=0.25, wspace=0.2)
    for k, (title, data, ours, foxs, chi2, chi2_foxs) in enumerate(curves):
        row, column = k // 2, k % 2
        panel = grid[row, column].subgridspec(2, 1, height_ratios=[3, 1.1], hspace=0.12)
        top = fig.add_subplot(panel[0])
        low = fig.add_subplot(panel[1], sharex=top)
        q, intensity, error = data.T
        unit = ours[0]
        top.plot(q, intensity / unit, ".", color="#b8b8b8", ms=3, label="Measured", zorder=1)
        top.plot(q, foxs / unit, color=orange, lw=2, label="FoXS", zorder=2)
        top.plot(q, ours / unit, color=blue, lw=2, ls=(0, (4, 2)), label="diff-biophys", zorder=3)
        top.set_yscale("log")
        top.set_ylim(ours.min() / unit * 0.5, 1.6)
        top.set_title(title, loc="left", fontsize=10, color=ink)
        top.text(
            0.97, 0.93, f"χ² diff-biophys {chi2:.1f}\nχ² FoXS {chi2_foxs:.1f}",
            transform=top.transAxes, ha="right", va="top", color=ink,
        )  # fmt: skip
        # Mean residual in bins, so that noise does not hide a systematic difference
        edges = np.linspace(0, Q_MAX, 31)
        which = np.digitize(q, edges)
        for curve, colour in ((foxs, orange), (ours, blue)):
            points = []
            for b in np.unique(which):
                m = which == b
                w = error[m] ** -2
                points.append(
                    (
                        q[m].mean(),
                        100 * (w * (curve - intensity)[m]).sum() / (w * intensity[m]).sum(),
                    )
                )
            low.plot(*np.array(points).T, color=colour, lw=1.5)
        low.axhline(0, color=muted, lw=0.8)
        low.set_ylim(-50, 50)
        top.tick_params(labelbottom=False)
        for axis in (top, low):
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(colors=muted)
            axis.set_xlim(0, Q_MAX)
        if column == 0:
            top.set_ylabel("Intensity (relative)")
            low.set_ylabel("Error (%)")
        if row == len(curves) // 2 - 1:
            low.set_xlabel("q (1/Å)")
        if k == 0:
            handles = top.get_legend_handles_labels()
    fig.legend(
        *handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=3,
        frameon=False,
        markerscale=3,
    )
    fig.savefig(path, bbox_inches="tight")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
