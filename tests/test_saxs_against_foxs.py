"""The Debye sum against the exact calculation of FoXS, for ubiquitin with hydrogens."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from diff_biophys.saxs.kernels import VOLUMES, debye_saxs

ROOT = Path(__file__).parents[1]

# International Tables for Crystallography C, table 6.1.1.4: a1-a4, b1-b4, c
CROMER_MANN = {
    "H": (0.493002, 0.322912, 0.140191, 0.040810, 10.5109, 26.1257, 3.14236, 57.7997, 0.003038),
    "C": (2.31000, 1.02000, 1.58860, 0.865000, 20.8439, 10.2075, 0.568700, 51.6512, 0.215600),
    "N": (12.2126, 3.13220, 2.01250, 1.16630, 0.005700, 9.89330, 28.9975, 0.582600, -11.529),
    "O": (3.04850, 2.28680, 1.54630, 0.867000, 13.2771, 5.70110, 0.323900, 32.9089, 0.250800),
    "S": (6.90530, 5.20340, 1.43790, 1.58630, 1.46790, 22.2151, 0.253600, 56.1720, 0.866900),
}


def _ubiquitin(q):
    table = np.loadtxt(ROOT / "tests/data/1UBQ_hydrogens.tsv", dtype=str)
    s2 = (q / (4 * np.pi)) ** 2
    factors = {
        e: p[8] + sum(a * np.exp(-b * s2) for a, b in zip(p[:4], p[4:8], strict=True))
        for e, p in CROMER_MANN.items()
    }
    volumes = np.array([VOLUMES[e] for e in table[:, 0]])
    return table[:, 1:].astype(float), np.array([factors[e] for e in table[:, 0]]), volumes


def _reference():
    return np.loadtxt(ROOT / "benchmarks/SAXS/foxs/1UBQ_exact.tsv")[::5].T


def test_debye_sum_matches_foxs():
    """With the solvent term of FoXS (16 pi instead of 4 pi), only the pair sum can differ."""
    q, reference = _reference()
    coords, factors, volumes = _ubiquitin(q)
    decay = np.exp(-(q**2) * volumes[:, None] ** (2 / 3) / (16 * np.pi))
    intensity = debye_saxs(
        jnp.array(coords), jnp.array(q), jnp.array(factors - 0.334 * volumes[:, None] * decay)
    )
    np.testing.assert_allclose(intensity, reference, rtol=1e-4)


def test_excluded_volume_matches_foxs_at_zero_angle():
    """At q = 0 the decay does not matter, so the volumes and the density must agree."""
    q, reference = _reference()
    coords, factors, volumes = _ubiquitin(q)
    intensity = debye_saxs(
        jnp.array(coords), jnp.array(q[:1]), jnp.array(factors[:, :1]), volumes=jnp.array(volumes)
    )
    np.testing.assert_allclose(intensity, reference[:1], rtol=1e-4)
