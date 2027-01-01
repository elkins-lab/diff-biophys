"""Hydration shell, accessible area and volume scale of `debye_saxs`."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diff_biophys.saxs import RADII, VOLUMES, accessible_area, debye_saxs

Q = jnp.linspace(0.0, 0.3, 7)
ELECTRONS = {"H": 1.0, "C": 6.0, "N": 7.0, "O": 8.0, "S": 16.0}


@pytest.fixture(scope="module")
def ubiquitin():
    table = np.loadtxt(Path(__file__).parent / "data/1UBQ_hydrogens.tsv", dtype=str)
    elements = table[:, 0]
    return {
        "coords": jnp.array(table[:, 1:].astype(float)),
        "form_factors": jnp.array([[ELECTRONS[e]] * len(Q) for e in elements]),
        "volumes": jnp.array([VOLUMES[e] for e in elements]),
        "radii": jnp.array([RADII[e] for e in elements]),
    }


def _rotation(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return jnp.array(q * np.sign(np.linalg.det(q)))


def test_isolated_atom_has_the_area_of_a_sphere():
    area = accessible_area(jnp.zeros((1, 3)), jnp.array([1.7]))
    np.testing.assert_allclose(area, [4 * np.pi * 3.1**2], rtol=1e-5)


def test_two_atoms_match_the_spherical_cap():
    """A neighbour at distance d covers a cap of height R - d/2 on each of two equal spheres."""
    distance, radius = 3.0, 3.1
    coords = jnp.array([[0.0, 0.0, 0.0], [0.6 * distance, 0.0, 0.8 * distance]])
    exact = 4 * np.pi * radius**2 - 2 * np.pi * radius * (radius - distance / 2)
    area = accessible_area(coords, jnp.array([1.7, 1.7]), smoothing=0.01)
    # 200 test points: the edge of the cap is only known to a few points
    np.testing.assert_allclose(area, [exact, exact], rtol=0.03)


def test_area_of_ubiquitin(ubiquitin):
    """Against the Shrake-Rupley area of Biotite (1000 points): 4871 A^2."""
    sharp = accessible_area(ubiquitin["coords"], ubiquitin["radii"], smoothing=0.02)
    np.testing.assert_allclose(jnp.sum(sharp), 4871, rtol=0.01)
    default = accessible_area(ubiquitin["coords"], ubiquitin["radii"])
    np.testing.assert_allclose(jnp.sum(default), 0.92 * 4871, rtol=0.02)
    assert np.corrcoef(sharp, default)[0, 1] > 0.99


def test_hydrogens_do_not_change_the_area(ubiquitin):
    heavy = np.array(ubiquitin["radii"]) > 0
    area = accessible_area(ubiquitin["coords"], ubiquitin["radii"])
    alone = accessible_area(ubiquitin["coords"][heavy], ubiquitin["radii"][heavy])
    np.testing.assert_allclose(area[heavy], alone, rtol=1e-3, atol=1e-3)
    assert not np.any(area[~heavy])


def test_shell_adds_the_electrons_of_the_layer():
    """One atom at q = 0: f - rho V + density * 3 A * area, squared."""
    intensity = debye_saxs(
        jnp.zeros((1, 3)),
        jnp.array([0.0]),
        jnp.array([[6.0]]),
        volumes=jnp.array([16.44]),
        volume_scale=1.1,
        radii=jnp.array([1.7]),
        shell_density=0.03,
    )
    expected = (6 - 0.334 * 1.1 * 16.44 + 0.03 * 3 * 4 * np.pi * 3.1**2) ** 2
    # The tabulated form factors of water add up to 9.9993 electrons, not 10
    np.testing.assert_allclose(intensity, [expected], rtol=5e-4)


def test_defaults_do_not_change_the_profile(ubiquitin):
    x, f, v, r = ubiquitin.values()
    plain = debye_saxs(x, Q, f, volumes=v)
    np.testing.assert_allclose(debye_saxs(x, Q, f, v, 0.334, 1.0, None, 0.5), plain, rtol=1e-6)
    np.testing.assert_allclose(debye_saxs(x, Q, f, v, radii=r, shell_density=0.0), plain, rtol=1e-6)
    scaled = debye_saxs(x, Q, f, volumes=1.07 * v)
    np.testing.assert_allclose(debye_saxs(x, Q, f, v, volume_scale=1.07), scaled, rtol=1e-5)


def test_shell_makes_the_molecule_larger(ubiquitin):
    """The shell is at the surface, so the normalised curve falls faster at low q."""
    x, f, v, r = ubiquitin.values()
    bare = debye_saxs(x, Q, f, volumes=v)
    shell = debye_saxs(x, Q, f, volumes=v, radii=r, shell_density=0.02)
    assert shell[1] / shell[0] < bare[1] / bare[0]


def test_profile_and_gradient_do_not_depend_on_the_orientation(ubiquitin):
    x, f, v, r = ubiquitin.values()

    def loss(c):
        curve = debye_saxs(c, Q, f, volumes=v, radii=r, shell_density=0.02)
        return jnp.sum(jnp.log(curve))

    value, gradient = jax.value_and_grad(loss)(x)
    rotation = _rotation(0)
    value_rotated, gradient_rotated = jax.value_and_grad(loss)(x @ rotation)
    np.testing.assert_allclose(value_rotated, value, rtol=1e-3)
    error = jnp.linalg.norm(gradient_rotated @ rotation.T - gradient)
    assert error < 0.05 * jnp.linalg.norm(gradient)


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    x = jnp.array(rng.uniform(0, 6, size=(12, 3)))
    direction = jnp.array(rng.normal(size=(12, 3)))
    radii = jnp.full(12, 1.7)
    weights = jnp.array(rng.uniform(size=12))

    def total(t):
        return jnp.sum(weights * accessible_area(x + t * direction, radii))

    step = 1e-2
    numerical = (total(step) - total(-step)) / (2 * step)
    np.testing.assert_allclose(jax.grad(total)(0.0), numerical, rtol=0.02)


def test_gradients_of_the_solvent_and_of_difficult_coordinates_are_finite():
    """Coincident atoms, a hydrogen and an isolated atom."""
    x = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [50.0, 0.0, 0.0]])
    radii, volumes = jnp.array([1.7, 1.7, 0.0, 1.5]), jnp.array([16.44, 16.44, 5.15, 9.13])

    def loss(x, scale, density):
        curve = debye_saxs(x, Q, jnp.ones((4, len(Q))), volumes, 0.334, scale, radii, density)
        return jnp.sum(curve)

    for gradient in jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(x, 1.0, 0.01):
        assert np.all(np.isfinite(gradient))
        assert np.any(gradient != 0)


def test_works_with_vmap_and_numpy(ubiquitin):
    x, f, v, r = (np.asarray(a)[:200] for a in ubiquitin.values())
    q = np.asarray(Q)
    one = debye_saxs(x, q, f, volumes=v, radii=r)
    batch = jax.vmap(lambda c: debye_saxs(c, q, f, volumes=v, radii=r))(jnp.stack([x, x + 1.0]))
    np.testing.assert_allclose(batch, [one, one], rtol=1e-3)
