"""Numerical helpers shared by the kernels."""

from __future__ import annotations

from typing import cast

import jax.numpy as jnp
import numpy as np


def safe_sqrt(x: jnp.ndarray) -> jnp.ndarray:
    """Square root with a gradient of 0, not infinity, at x = 0."""
    positive = x > 0.0
    return cast(jnp.ndarray, jnp.where(positive, jnp.sqrt(jnp.where(positive, x, 1.0)), 0.0))


def index_by_residue_id(struct_res_ids: np.ndarray) -> dict[int, int]:
    """Map each residue ID to its position, refusing IDs that appear twice."""
    index = {int(rid): i for i, rid in enumerate(struct_res_ids)}
    if len(index) != len(struct_res_ids):
        raise ValueError(
            "struct_res_ids contains duplicate residue IDs, so experimental data cannot be "
            "matched to a single residue. For a structure with several chains, select one "
            "with get_residue_info(struct, chain_id=...)."
        )
    return index
