from typing import cast

import jax
import jax.numpy as jnp
from jax import jit


@jax.custom_jvp
def _optimal_rotation(H: jnp.ndarray) -> jnp.ndarray:
    """Rotation R that maximises trace(R H), for a 3x3 covariance matrix H."""
    U, _, Vt = jnp.linalg.svd(H)
    d = jnp.linalg.det(jnp.dot(Vt.T, U.T))
    step = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, jnp.where(d > 0, 1.0, -1.0)]])
    return cast(jnp.ndarray, jnp.dot(Vt.T, jnp.dot(step, U.T)))


@_optimal_rotation.defjvp
def _optimal_rotation_jvp(
    primals: tuple[jnp.ndarray], tangents: tuple[jnp.ndarray]
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Differentiate R directly, because the SVD derivative is NaN for equal singular values.

    H^T = R P with P symmetric, so with dR = R [w]x, the antisymmetric part of R^T dH^T
    gives (trace(P) I - P) w = a. That system is singular only when the best rotation is
    not unique (e.g. collinear points). The pseudo-inverse then leaves out the undefined
    direction.
    """
    (H,), (dH,) = primals, tangents
    R = _optimal_rotation(H)
    P = R.T @ H.T
    P = 0.5 * (P + P.T)
    B = R.T @ dH.T
    a = jnp.array([B[2, 1] - B[1, 2], B[0, 2] - B[2, 0], B[1, 0] - B[0, 1]])
    w = jnp.linalg.pinv(jnp.trace(P) * jnp.eye(3, dtype=P.dtype) - P) @ a
    zero = jnp.zeros_like(w[0])
    W = jnp.array([[zero, -w[2], w[1]], [w[2], zero, -w[0]], [-w[1], w[0], zero]])
    return R, R @ W


@jit
def kabsch_alignment(P: jnp.ndarray, Q: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Optimal superposition of P onto Q using Kabsch algorithm in JAX.

    Args:
        P: (N, 3) mobile coordinates
        Q: (N, 3) reference coordinates

    Returns:
        tuple[jnp.ndarray, jnp.ndarray]: (3x3 rotation matrix, 3-element translation vector)
    """
    p_center = jnp.mean(P, axis=0)
    q_center = jnp.mean(Q, axis=0)

    P_c = P - p_center
    Q_c = Q - q_center

    H = jnp.dot(P_c.T, Q_c)

    R = _optimal_rotation(H)
    t = q_center - jnp.dot(R, p_center)

    return R, t
