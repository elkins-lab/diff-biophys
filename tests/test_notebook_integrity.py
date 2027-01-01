"""Checks of the example notebooks: valid files, working links, and right results."""

import asyncio
import json
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = ROOT / "examples" / "interactive_tutorials"

# On Windows the default Proactor event loop does not support the add_reader
# family of methods that zmq (and therefore nbclient) requires.  Switch to the
# Selector policy before any notebook execution so that kernel communication
# works reliably and does not produce spurious timeouts.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# JAX's first import triggers XLA compilation and device detection.  On
# Windows CI with a cold XLA cache this can take well over 60 seconds.
# This limit per cell gives a generous margin without masking genuine hangs.
_NOTEBOOK_TIMEOUT = 600


def test_example_notebooks_are_valid_json() -> None:
    """Notebook JSON corruption should be caught before release."""
    notebooks = sorted((ROOT / "examples").rglob("*.ipynb"))
    assert notebooks, "No example notebooks found"

    for notebook in notebooks:
        with notebook.open(encoding="utf-8") as handle:
            json.load(handle)


@pytest.mark.parametrize("path", sorted(TUTORIALS.glob("*.ipynb")), ids=lambda path: path.stem)
def test_tutorial_links_and_pin(path: Path) -> None:
    """Colab must open this notebook from the current repository, with a fixed package version."""
    text = path.read_text(encoding="utf-8")
    assert f"github/elkins-lab/diff-biophys/blob/main/{path.relative_to(ROOT).as_posix()}" in text
    assert "github/elkins/" not in text
    assert re.search(r"%pip install -q diff-biophys==\d+\.\d+\.\d+ ", text)


# What each tutorial must get right. Running without errors, or a low loss, is not enough:
# the result is compared with the known answer.
RESULTS = {
    "01_hello_gradient_descent": [
        "assert max(abs(A_fit - A_true), abs(B_fit - B_true), abs(C_fit - C_true)) < 0.1",
        "assert np.allclose(params, exact, atol=0.01), (params, exact)",
    ],
    "02_nmr_fundamentals": [
        "assert np.abs(turn_path[-1] - [-57, -47]).max() < 8, turn_path[-1]",
        "assert turn_losses[-1] < 0.01 and strand_losses[-1] > 1",
        "assert np.abs(strand_path[-1] - [-57, -47]).max() > 60, strand_path[-1]",
    ],
    "03_cd_spectroscopy": [
        "assert gradient_error < 1e-4, gradient_error",
        "assert net_gradient < 1e-6, net_gradient",
        # The text says that this sign is wrong. Update the notebook when the kernel is fixed.
        "assert spectrum[193 - 180] < 0",
    ],
    "04_protein_folding_nerf": [
        "assert rmsd(final) < 0.8 < 2.0 < rmsd(stuck), (rmsd(final), rmsd(stuck))",
        "assert final_losses[-1] < 3 and stuck_losses[-1] > 10",
    ],
    "05_hybrid_refinement_pdb": [
        "assert rmsd(rescued) < 1.2, rmsd(rescued)",
        "assert rmsd(trapped) > 2 * rmsd(rescued), rmsd(trapped)",
        "assert q_factor(rescued, rdc_b) < 0.3 < q_factor(trapped, rdc_b)",
    ],
    "diff_biophys_showcase": [
        "assert max(abs(size - 1) for size in sizes_by_third) < 0.04, sizes_by_third",
        "assert chi2(refined) < 5 and chi2(too_large) > 500",
    ],
    "structure_refinement": [
        "assert fsc_refined.min() > 0.99, fsc_refined",
        "assert map_correlation(refined_map, target_map) < 0.9",
        "assert map_correlation(scaled_map, target_map) > 0.95",
    ],
}


def test_every_tutorial_has_a_result_check() -> None:
    assert set(RESULTS) == {path.stem for path in TUTORIALS.glob("*.ipynb")}
    # The weekly workflow lists the notebooks by name
    workflow = (ROOT / ".github/workflows/notebooks.yml").read_text(encoding="utf-8")
    assert all(f"- {name}\n" in workflow for name in RESULTS)


@pytest.mark.slow
@pytest.mark.parametrize("name", RESULTS)
def test_tutorial_reaches_the_right_result(name: str, tmp_path: Path) -> None:
    """Run a tutorial from start to end and compare its result with the known answer.

    Tests the installed diff-biophys. With NOTEBOOKS_FROM_PYPI=1, the notebook installs the
    version that it pins instead, as it does for users. This replaces the installed version.
    """
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    nb = nbformat.read(TUTORIALS / f"{name}.ipynb", as_version=4)
    if os.environ.get("NOTEBOOKS_FROM_PYPI") != "1":
        for cell in nb.cells:
            cell.source = re.sub(r"(%pip install -q) diff-biophys==\S+", r"\1", cell.source)
    nb.cells += [nbformat.v4.new_code_cell(check) for check in RESULTS[name]]
    # Run in an empty folder: notebooks write files, and must not import the checkout by accident
    nbclient.NotebookClient(
        nb,
        timeout=_NOTEBOOK_TIMEOUT,
        kernel_name="python3",
        resources={"metadata": {"path": str(tmp_path)}},
    ).execute()
