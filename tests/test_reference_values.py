"""Check kernels against references that do not come from this package."""

import jax.numpy as jnp
import numpy as np
import pytest

from diff_biophys.cd import simulate_cd_matrix
from diff_biophys.nmr import (
    calculate_rdc,
    calculate_rdc_from_tensor,
    calculate_ring_current_shift,
    make_rdc_refinement_fns,
)
from diff_biophys.nmr.constants import D_MAX_NH, RING_B_FACTOR_C
from diff_biophys.saxs.kernels import VOLUMES, debye_saxs


@pytest.mark.parametrize("element", ["H", "C", "N", "O", "S", "P"])
def test_excluded_volume_is_transform_of_fraser_gaussian(element):
    """The solvent term is the Fourier transform of Fraser's real-space Gaussian."""
    v = VOLUMES[element]
    q = np.linspace(0.05, 1.0, 12)
    r = np.linspace(0.0, 12.0 * v ** (1 / 3), 20001)
    density = np.exp(-np.pi * r**2 / v ** (2 / 3))
    integrand = 4 * np.pi * r**2 * density * np.sinc(np.outer(q, r) / np.pi)
    dr = r[1] - r[0]
    expected = 0.334 * (integrand.sum(axis=1) - 0.5 * integrand[:, -1]) * dr

    f_vac = 20.0  # large enough to keep the effective form factor positive
    intensity = debye_saxs(
        jnp.zeros((1, 3)), jnp.array(q), jnp.full((1, len(q)), f_vac), volumes=jnp.array([v])
    )
    np.testing.assert_allclose(f_vac - np.sqrt(np.array(intensity)), expected, atol=2e-4)


def test_volumes_match_measured_protein_volume():
    """An average protein displaces about 1.21 A^3 per dalton (0.73 cm^3/g)."""
    composition = {"C": 4.94, "H": 7.76, "N": 1.36, "O": 1.48, "S": 0.04}  # per residue
    masses = {"C": 12.011, "H": 1.008, "N": 14.007, "O": 15.999, "S": 32.06}
    volume = sum(n * VOLUMES[e] for e, n in composition.items())
    mass = sum(n * masses[e] for e, n in composition.items())
    np.testing.assert_allclose(volume / mass, 1.21, rtol=0.05)


@pytest.mark.parametrize("b_factor", [None, RING_B_FACTOR_C])
def test_ring_current_matches_synth_nmr(b_factor):
    reference = pytest.importorskip("synth_nmr.chemical_shifts")._calculate_ring_current_shift
    points = np.array([[0.0, 0.0, 3.5], [5.0, 0.0, 0.0], [2.0, 1.0, 3.0]])
    ring = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.2]])
    kwargs = {} if b_factor is None else {"b_factor": b_factor}
    expected = [reference(p, ring, **kwargs) for p in points]
    shifts = calculate_ring_current_shift(
        jnp.array(points), jnp.zeros(3), jnp.array([0.0, 0.0, 1.0]), 1.2, **kwargs
    )
    np.testing.assert_allclose(shifts, expected, rtol=1e-4)


def test_ring_current_above_phe():
    """3.5 A above a Phe ring: -2 * 1.2 * 11 / 3.5^3 = -0.616 ppm."""
    shift = calculate_ring_current_shift(
        jnp.array([[0.0, 0.0, 3.5]]), jnp.zeros(3), jnp.array([0.0, 0.0, 1.0]), 1.2
    )
    np.testing.assert_allclose(shift, [-0.61574], rtol=1e-4)


def test_d_max_from_physical_constants():
    mu_0, h = 1.25663706e-6, 6.62607015e-34
    gamma_h, gamma_n = 2.6752218e8, -2.7126e7
    d_max = -mu_0 * gamma_h * gamma_n * h / (8 * np.pi**3 * (1.04e-10) ** 3)
    np.testing.assert_allclose(D_MAX_NH, d_max, rtol=0.01)


def test_refinement_default_recovers_physical_tensor():
    """With default arguments, RDCs of a few Hz give an alignment of about 1e-3."""
    from diff_biophys.nmr import nh_bond_vectors

    n = 30
    coords = jnp.array(np.random.default_rng(0).normal(size=(3 * n, 3)), dtype=jnp.float32)
    true = np.array([[-3e-4, 1e-4, 0.0], [1e-4, -7e-4, 2e-4], [0.0, 2e-4, 1e-3]])
    nh = np.array(nh_bond_vectors(coords))
    rdcs = 21655.7 * np.einsum("ni,ij,nj->n", nh, true, nh)
    ids = np.arange(n)
    _, q_eval_fn, make_tensor_fn, _ = make_rdc_refinement_fns(ids, rdcs, ids)
    np.testing.assert_allclose(make_tensor_fn(coords), true, atol=1e-5)
    assert float(q_eval_fn(coords)) < 1e-3


def test_rhombicity_convention_matches_tensor():
    """R = (2/3)(Axx - Ayy)/Azz and Da = d_max Szz / 2, as the docstring says."""
    sxx, syy, szz = -3e-4, -7e-4, 1e-3
    vectors = np.random.default_rng(0).normal(size=(50, 3))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    from_tensor = calculate_rdc_from_tensor(
        jnp.array(vectors), jnp.diag(jnp.array([sxx, syy, szz])), d_max=D_MAX_NH
    )
    from_da_r = calculate_rdc(jnp.array(vectors), D_MAX_NH * szz / 2, 2 / 3 * (sxx - syy) / szz)
    np.testing.assert_allclose(from_da_r, from_tensor, atol=1e-3)


def test_cd_warns_that_it_is_experimental():
    with pytest.warns(UserWarning, match="experimental"):
        simulate_cd_matrix(jnp.eye(3), jnp.eye(3), jnp.array([200.0]))
