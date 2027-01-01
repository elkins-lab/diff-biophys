"""Draw the README figure: measured and calculated N-H couplings for GmR58A.

Usage:
    curl -O https://files.rcsb.org/download/2KUT.pdb
    python examples/readme/make_figure.py 2KUT.pdb docs/images/rdc_fit.png
"""

import sys
from pathlib import Path

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diff_biophys.geometry import get_backbone_coords, get_residue_info, load_pdb_model
from diff_biophys.nmr import (
    calculate_q_factor,
    calculate_rdc_from_tensor,
    fit_saupe_tensor,
    load_rdc_table,
    nh_bond_vectors,
)
from diff_biophys.nmr.constants import D_MAX_NH

INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e4e4e4", "#257de0"


def main(pdb_path: str, out_path: str) -> None:
    model = load_pdb_model(pdb_path)
    nh = nh_bond_vectors(get_backbone_coords(model))
    index = {int(r): i for i, r in enumerate(get_residue_info(model)[0])}
    tables = load_rdc_table(Path(__file__).parent / "rdc_GmR58A.tsv")

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK})
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.1), dpi=200)
    for ax, (name, table) in zip(axes, sorted(tables.items()), strict=True):
        measured = jnp.array(table["rdc"])
        vectors = nh[jnp.array([index[int(r)] for r in table["res_id"]])]
        tensor = fit_saupe_tensor(vectors, measured, d_max=D_MAX_NH)
        calculated = calculate_rdc_from_tensor(vectors, tensor, d_max=D_MAX_NH)
        q = float(calculate_q_factor(calculated, measured))

        limit = 1.12 * float(np.abs(np.concatenate([measured, calculated])).max())
        ax.plot([-limit, limit], [-limit, limit], color="#b0b0b0", lw=1, zorder=1)
        ax.scatter(measured, calculated, s=46, color=BLUE, edgecolor="white", lw=1, zorder=2)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
        ax.locator_params(nbins=5)
        ax.set_title(
            f"RDC list {name[-1]}: Q = {q:.2f}", loc="left", fontsize=12, weight="bold", color=INK
        )
        ax.text(
            0.04, 0.95, f"{len(measured)} couplings", transform=ax.transAxes, va="top", color=MUTED
        )
        ax.set_xlabel("Measured (Hz)", color=MUTED)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        ax.spines[:].set_visible(False)
        print(f"{name}: n = {len(measured)}, Q = {q:.3f}")
    axes[0].set_ylabel("Calculated (Hz)", color=MUTED)
    fig.tight_layout(w_pad=2)
    fig.savefig(out_path, facecolor="white", bbox_inches="tight", pad_inches=0.15)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
