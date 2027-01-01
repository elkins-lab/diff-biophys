from typing import Any, cast

import jax.numpy as jnp
from jax import vmap

from diff_biophys.saxs.shell import accessible_area

# Displaced solvent volumes (A^3) from Fraser et al. (1978), as used by CRYSOL and FoXS.
# Phosphorus is the FoXS value. For a whole protein, hydrogens included, these add up to
# about 1.2 A^3 per dalton, close to the measured partial specific volume.
VOLUMES = {
    "H": 5.15,
    "C": 16.44,
    "N": 2.49,
    "O": 9.13,
    "S": 19.86,
    "P": 5.73,
}

_SHELL_THICKNESS = 3.0  # A
# International Tables for Crystallography C, table 6.1.1.4: a1-a4, b1-b4, c
_OXYGEN = ((3.0485, 2.2868, 1.5463, 0.867), (13.2771, 5.7011, 0.3239, 32.9089), 0.2508)
_HYDROGEN = (
    (0.493002, 0.322912, 0.140191, 0.04081),
    (10.5109, 26.1257, 3.14236, 57.7997),
    0.003038,
)


def _water_form_factor(q: jnp.ndarray) -> jnp.ndarray:
    """Form factor of a water molecule, normalised to one electron at q = 0."""
    s_squared = (q / (4 * jnp.pi)) ** 2

    def f(coefficients: Any) -> Any:
        a, b, c = coefficients
        return c + sum(a_i * jnp.exp(-b_i * s_squared) for a_i, b_i in zip(a, b, strict=True))

    return cast(jnp.ndarray, (f(_OXYGEN) + 2 * f(_HYDROGEN)) / 10.0)


def debye_saxs(
    coords: jnp.ndarray,
    q_values: jnp.ndarray,
    form_factors: jnp.ndarray,
    volumes: jnp.ndarray | None = None,
    solvent_density: float = 0.334,
    volume_scale: float | jnp.ndarray = 1.0,
    radii: jnp.ndarray | None = None,
    shell_density: float | jnp.ndarray = 0.01,
) -> jnp.ndarray:
    """
    Differentiable Debye Formula in JAX with optional solvent subtraction and hydration shell.

    Note: This function is NOT decorated with ``@jit`` because the
    ``volumes`` and ``radii`` arguments may be ``None`` (a Python sentinel that is
    resolved at trace time, not at runtime).  JIT-compile the *call site*
    instead, e.g.::

        jitted_debye = jax.jit(lambda c: debye_saxs(c, q, ff, volumes=vols))

    Args:
        coords: (N, 3) atomic coordinates in Ångströms.
        q_values: (M,) scattering vector magnitudes (Å⁻¹).
        form_factors: (N, M) q-dependent vacuum atomic form factors.
        volumes: (N,) atomic volumes (Å³) for excluded-volume correction.
            Pass ``None`` (default) to skip solvent subtraction.
        solvent_density: Bulk solvent electron density (e/Å³).
            Default 0.334 e/Å³ for water.
        volume_scale: Factor for all ``volumes``. Fit it to measured data, usually within
            0.86 to 1.16. It has no effect without ``volumes``.
        radii: (N,) van der Waals radii (Å) of the atoms, see ``shell.RADII``. Pass ``None``
            (default) for no hydration shell. Give hydrogens radius 0.
        shell_density: Electron density of the hydration shell above that of the bulk
            solvent (e/Å³), in a layer of 3 Å. Fit it to measured data, usually within 0 to
            0.06. It has no effect without ``radii``. The scattering of the layer is placed
            at the centres of the exposed atoms, as in FoXS, so the fitted value is not a
            measurement of the density.

    Returns:
        jnp.ndarray: Scattering intensities I(q), shape (M,).
    """
    q_values, form_factors = jnp.asarray(q_values), jnp.asarray(form_factors)

    # 1. Pairwise distances (N, N)
    sq_norms = jnp.sum(coords**2, axis=-1)
    dist_sq = sq_norms[:, None] + sq_norms[None, :] - 2 * jnp.dot(coords, coords.T)
    dist = jnp.sqrt(jnp.maximum(dist_sq, 0.0) + 1e-12)

    # 2. Effective form factors with optional solvent correction.
    # When volumes=None we use a zero-volume array so the code path is
    # identical (JIT-safe) and the correction term vanishes.
    if volumes is None:
        f_eff = form_factors
    else:
        # Fraser et al. (1978) model the displaced solvent as a real-space Gaussian,
        # exp(−π r² / V^(2/3)), which integrates to V. Its Fourier transform gives
        # f_eff(q) = f_vac(q) - ρ_sol · V · exp(−q² V^(2/3) / (4π))
        # The width is V^(1/3), not the radius of a sphere of volume V.
        volumes = volume_scale * jnp.asarray(volumes)
        width_sq = volumes ** (2.0 / 3.0)
        decay = jnp.exp(-(q_values[None, :] ** 2) * width_sq[:, None] / (4.0 * jnp.pi))
        f_eff = form_factors - (solvent_density * volumes[:, None] * decay)

    if radii is not None:
        # Electrons of the layer next to each atom, in excess of the bulk solvent
        electrons = shell_density * _SHELL_THICKNESS * accessible_area(coords, radii)
        f_eff = f_eff + electrons[:, None] * _water_form_factor(q_values)[None, :]

    # 3. Debye sum: I(q) = Σ_i Σ_j f_i(q) f_j(q) sinc(q r_ij)
    def compute_intensity(q_idx: Any) -> Any:
        q = q_values[q_idx]

        f_q = f_eff[:, q_idx]
        f_prod = f_q[:, None] * f_q[None, :]
        qr = q * dist
        # Taylor expansion for qr→0; standard formula elsewhere.
        # The epsilon is in the denominator only, *not* inside sin(), to
        # avoid introducing a phase error at large qr.
        sinc_qr = jnp.where(
            qr < 1e-4,
            1.0 - (qr**2) / 6.0,
            jnp.sin(qr) / (qr + 1e-10),
        )
        return jnp.sum(f_prod * sinc_qr)

    return cast(jnp.ndarray, vmap(compute_intensity)(jnp.arange(len(q_values))))
