"""Cα shift predictions must not depend on how an angle is wrapped."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diff_biophys.nmr.chemical_shifts import OFFSET_SHEET, predict_ca_shifts


def _offset(phi_deg, psi_deg):
    phi = jnp.atleast_1d(jnp.radians(jnp.asarray(phi_deg, dtype=jnp.float32)))
    psi = jnp.atleast_1d(jnp.radians(jnp.asarray(psi_deg, dtype=jnp.float32)))
    return np.array(predict_ca_shifts(phi, psi, jnp.zeros_like(phi)))


@pytest.mark.parametrize("turns", [(-1, 0), (1, 0), (0, -1), (0, 1), (2, -3)])
def test_full_turns_do_not_change_the_shift(turns):
    phi, psi = np.meshgrid(np.arange(-175, 180, 25.0), np.arange(-175, 180, 25.0))
    phi, psi = phi.ravel(), psi.ravel()
    np.testing.assert_allclose(
        _offset(phi + 360 * turns[0], psi + 360 * turns[1]), _offset(phi, psi), atol=1e-4
    )


def test_sheet_offset_is_continuous_across_180_degrees():
    """Beta residues often have psi near 180 degrees, on either side of the jump."""
    below, above = _offset([-120.0, -120.0], [179.9, -179.9])
    np.testing.assert_allclose(below, above, atol=5e-3)
    assert above < -0.3
    # The same distance from the sheet centre (psi = 2.35 rad) gives the same offset
    centre = np.degrees(2.35)
    np.testing.assert_allclose(
        _offset(-120.0, centre + 50 - 360), _offset(-120.0, centre - 50), atol=1e-4
    )
    np.testing.assert_allclose(_offset(np.degrees(-2.09), centre), OFFSET_SHEET / 2, atol=1e-3)


def test_gradient_across_180_degrees():
    """psi = -170 degrees is past the sheet centre, so lowering psi lowers the shift."""

    def shift(psi):
        return predict_ca_shifts(jnp.array([-2.09]), psi[None], jnp.zeros(1))[0]

    wrapped = jax.grad(shift)(jnp.radians(-170.0))
    unwrapped = jax.grad(shift)(jnp.radians(190.0))
    assert wrapped > 0.1
    np.testing.assert_allclose(wrapped, unwrapped, rtol=1e-4)
