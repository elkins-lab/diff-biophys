from typing import cast

import jax.numpy as jnp
from jax import jit

from diff_biophys.nmr.constants import RING_B_FACTOR_H


@jit
def calculate_ring_current_shift(
    coords: jnp.ndarray,
    ring_center: jnp.ndarray,
    ring_normal: jnp.ndarray,
    intensity: float,
    b_factor: float = RING_B_FACTOR_H,
) -> jnp.ndarray:
    """
    Calculate chemical shift changes due to aromatic ring currents using
    the point-dipole approximation.

    delta = intensity * b_factor * (1 - 3*cos^2(theta)) / r^3

    Args:
        coords: (N, 3) coordinates of the nuclei being shielded.
        ring_center: (3,) coordinates of the aromatic ring center.
        ring_normal: (3,) unit vector normal to the ring plane.
        intensity: Relative ring intensity, e.g. ``RING_INTENSITIES["PHE"]``.
        b_factor: Scaling constant in ppm·Å³. The default, 11.0, is for protons;
            use ``RING_B_FACTOR_C`` (2.0) for carbons.

    Returns:
        jnp.ndarray: (N,) chemical shift changes in ppm (negative above the ring).
    """
    # 1. Displacement vectors from ring center
    r_vec = coords - ring_center

    # 2. Distances
    r = jnp.linalg.norm(r_vec, axis=-1)

    # 3. cos(theta) where theta is the angle between r_vec and the ring normal
    # cos(theta) = (r_vec . normal) / (|r_vec| * |normal|)
    # Assume ring_normal is already a unit vector
    cos_theta = jnp.sum(r_vec * ring_normal, axis=-1) / (r + 1e-10)

    # 4. Point-dipole geometric term, scaled to ppm
    # delta = intensity * b_factor * (1 - 3 * cos^2(theta)) / r^3
    geometric = (1.0 - 3.0 * cos_theta**2) / (r**3 + 1e-10)
    return cast(jnp.ndarray, intensity * b_factor * geometric)
