"""Gradients must be finite, and correct, where the naive derivative is NaN."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diff_biophys.cryo_em import compute_fsc
from diff_biophys.geometry import kabsch_alignment
from diff_biophys.nmr import (
    calculate_q_factor,
    calculate_rdc_from_tensor,
    make_ca_shift_loss,
    make_rdc_refinement_fns,
    nh_bond_vectors,
)
from diff_biophys.nmr.chemical_shifts import RANDOM_COIL_CA, predict_ca_shifts

TETRAHEDRON = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float32)
LINE = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]], dtype=np.float32)
GENERIC = np.random.default_rng(1).normal(size=(6, 3)).astype(np.float32)


def test_q_factor_gradient_at_perfect_fit():
    rdcs = jnp.array([1.0, -2.0, 3.0])
    np.testing.assert_array_equal(jax.grad(calculate_q_factor)(rdcs, rdcs), 0.0)
    # Away from the perfect fit the gradient is the usual unit-norm one, over |D_exp|
    grad = jax.grad(calculate_q_factor)(rdcs + jnp.array([0.1, 0.0, 0.0]), rdcs)
    np.testing.assert_allclose(grad, [1 / np.sqrt(14), 0, 0], rtol=1e-4)


def test_ca_shift_gradient_at_perfect_fit():
    phi, psi = jnp.array([-1.0, -2.0]), jnp.array([-0.7, 2.0])
    names = ["ALA", "GLY"]
    exact = predict_ca_shifts(phi, psi, jnp.array([RANDOM_COIL_CA[n] for n in names]))
    ids = np.array([1, 2])
    loss_fn, _ = make_ca_shift_loss(ids, np.array(exact), ids, names)
    assert float(loss_fn(phi, psi)) == 0.0
    np.testing.assert_array_equal(jax.grad(loss_fn, argnums=(0, 1))(phi, psi), 0.0)


def test_refitted_q_gradient_near_perfect_fit():
    coords = jnp.array(np.random.default_rng(0).normal(size=(60, 3)), dtype=jnp.float32)
    tensor = jnp.diag(jnp.array([-3e-4, -7e-4, 1e-3]))
    rdcs = calculate_rdc_from_tensor(nh_bond_vectors(coords), tensor, d_max=21700.0)
    ids = np.arange(20)
    _, q_eval_fn, _, _ = make_rdc_refinement_fns(ids, np.array(rdcs), ids)
    assert np.all(np.isfinite(jax.grad(q_eval_fn)(coords)))


def _msd(P, Q):
    R, t = kabsch_alignment(P, Q)
    return jnp.mean(jnp.sum((P @ R.T + t - Q) ** 2, axis=-1))


@pytest.mark.parametrize("points", [TETRAHEDRON, LINE, GENERIC], ids=["tetra", "line", "generic"])
@pytest.mark.parametrize("mirror", [False, True])
def test_kabsch_msd_gradient(points, mirror):
    """At the optimal R, d(MSD)/dP = 2/N (P_aligned - Q) R (envelope theorem)."""
    Q = points * np.array([-1.0 if mirror else 1.0, 1.0, 1.0], dtype=np.float32)
    P = jnp.array(1.1 * points)
    R, t = kabsch_alignment(P, jnp.array(Q))
    expected = 2 / len(points) * (P @ R.T + t - Q) @ R
    np.testing.assert_allclose(jax.grad(_msd)(P, jnp.array(Q)), expected, atol=1e-5)
    second = jax.jacfwd(jax.grad(_msd))(P, jnp.array(Q))
    assert np.all(np.isfinite(second))


@pytest.mark.parametrize("points", [TETRAHEDRON, GENERIC], ids=["tetra", "generic"])
@pytest.mark.parametrize("mirror", [False, True])
def test_kabsch_rotation_derivative_matches_finite_difference(points, mirror):
    if mirror and points is TETRAHEDRON:
        pytest.skip("the best rotation is not unique")
    direction = np.random.default_rng(2).normal(size=points.shape).astype(np.float32)
    P, Q = (
        jnp.array(points),
        jnp.array(points[:, ::-1] * (1 if mirror else -1) + 0.1 * GENERIC[: len(points)]),
    )
    eps = 1e-2

    def rotation(p):
        return kabsch_alignment(p, Q)[0]

    _, tangent = jax.jvp(rotation, (P,), (jnp.array(direction),))
    numeric = (rotation(P + eps * direction) - rotation(P - eps * direction)) / (2 * eps)
    np.testing.assert_allclose(tangent, numeric, atol=5e-3)
    # Reverse mode agrees with forward mode
    weights = jnp.array(np.random.default_rng(3).normal(size=(3, 3)), dtype=jnp.float32)
    grad = jax.grad(lambda p: jnp.sum(rotation(p) * weights))(P)
    np.testing.assert_allclose(jnp.sum(grad * direction), jnp.sum(tangent * weights), rtol=1e-3)


def test_fsc_gradient_with_empty_map():
    data = jnp.array(np.random.default_rng(0).normal(size=(8, 8, 8)), dtype=jnp.float32)
    zero = jnp.zeros_like(data)
    grads = jax.grad(lambda a, b: jnp.sum(compute_fsc(a, b, (1.0, 1.0, 1.0))[1]), argnums=(0, 1))
    for g in grads(zero, data):
        assert np.all(np.isfinite(g))


def test_fsc_of_large_values_does_not_overflow():
    data = np.random.default_rng(0).normal(size=(64, 64, 64)) * 1e6
    volume = jnp.array(data, dtype=jnp.float32)
    np.testing.assert_allclose(compute_fsc(volume, volume, (1.0, 1.0, 1.0))[1], 1.0, rtol=1e-4)
