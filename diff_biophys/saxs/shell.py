"""Differentiable solvent-accessible surface area, used for the hydration shell."""

from typing import cast

import jax
import jax.numpy as jnp
import numpy as np

# Van der Waals radii (A) of heavy atoms. Hydrogens have radius 0: they are part of the heavy
# atom they are bonded to, and do not get a surface of their own.
RADII = {"H": 0.0, "C": 1.7, "N": 1.55, "O": 1.52, "S": 1.8, "P": 1.8}

_N_POINTS = 200  # test points per atom
_N_NEIGHBOURS = 100  # more than the heavy atoms of a protein that can cover one atom


def _unit_sphere(n_points: int) -> np.ndarray:
    """Evenly spread points on a sphere of radius 1 (Fibonacci lattice)."""
    k = np.arange(n_points) + 0.5
    polar, azimuth = np.arccos(1 - 2 * k / n_points), np.pi * (1 + 5**0.5) * k
    return np.stack(
        [np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar), np.cos(polar)], axis=1
    )


def accessible_area(
    coords: jnp.ndarray,
    radii: jnp.ndarray,
    probe_radius: float = 1.4,
    smoothing: float = 0.2,
) -> jnp.ndarray:
    """Solvent-accessible surface area of each atom, differentiable in the coordinates.

    A test point on the surface of an atom counts as exposed if no neighbour covers it. Here
    this is a smooth function of the distance, so that the area has a useful gradient.

    With the default smoothing, the area of a protein is about 8% too small, and the gradient
    changes by about 3% when the molecule is rotated. A smaller value gives a more accurate
    area, but a gradient that depends on the orientation (over 20% at 0.1 A).

    Args:
        coords: (N, 3) atomic coordinates in Å.
        radii: (N,) van der Waals radii in Å, see ``RADII``. Atoms with radius 0, such as
            hydrogens, are ignored and get area 0.
        probe_radius: Radius of a water molecule in Å.
        smoothing: Width of the transition from covered to exposed, in Å.

    Returns:
        jnp.ndarray: Areas in Å², shape (N,).
    """
    coords = jnp.asarray(coords)
    radii = jnp.asarray(radii)
    n_atoms = coords.shape[0]
    is_atom = radii > 0
    expanded = jnp.where(is_atom, radii + probe_radius, 0.0)
    sphere = jnp.asarray(_unit_sphere(_N_POINTS), dtype=coords.dtype)

    # Neighbours with the smallest gap between the surfaces. The choice has no gradient.
    fixed = jax.lax.stop_gradient(coords)
    norms = jnp.sum(fixed**2, axis=1)
    distance = jnp.sqrt(jnp.maximum(norms[:, None] + norms[None, :] - 2 * fixed @ fixed.T, 0.0))
    gap = jnp.where(is_atom[None, :], distance - expanded[None, :], jnp.inf)
    gap = jnp.where(jnp.eye(n_atoms, dtype=bool), jnp.inf, gap)
    negative_gap, neighbours = jax.lax.top_k(-gap, min(_N_NEIGHBOURS, n_atoms))
    is_neighbour = jnp.isfinite(negative_gap)

    # Signed distance from each test point to the surface of each neighbour, for small values
    offset = coords[:, None, :] - coords[neighbours]
    other = jnp.where(is_neighbour, expanded[neighbours], 1.0)
    squared = (
        jnp.sum(offset**2, axis=-1)[:, None, :]
        + expanded[:, None, None] ** 2
        + 2 * expanded[:, None, None] * jnp.einsum("pd,ikd->ipk", sphere, offset)
    )
    outside = (squared - other[:, None, :] ** 2) / (2 * other[:, None, :])
    log_exposed = jnp.where(is_neighbour[:, None, :], jax.nn.log_sigmoid(outside / smoothing), 0.0)
    exposed = jnp.exp(jnp.sum(log_exposed, axis=-1))

    return cast(jnp.ndarray, 4 * jnp.pi * expanded**2 * jnp.mean(exposed, axis=1))
