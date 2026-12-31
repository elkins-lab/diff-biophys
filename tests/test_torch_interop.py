import pytest

try:
    import jax.numpy as jnp
    import torch

    from diff_biophys.torch_interop import HAS_TORCH, jax_to_torch
except ImportError:
    HAS_TORCH = False


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_jax_to_torch_biophysics_kernel() -> None:
    """Verify gradient flow through a real biophysics kernel (SAXS)."""
    from diff_biophys.saxs.kernels import debye_saxs

    # 1. Define JAX kernel call
    q_values = jnp.array([0.1, 0.2], dtype=jnp.float32)
    ff = jnp.ones((2, 2), dtype=jnp.float32)

    def saxs_loss(coords: jnp.ndarray) -> jnp.ndarray:
        iq = debye_saxs(coords, q_values, ff)
        return jnp.sum(iq)

    # 2. Wrap for Torch
    torch_saxs = jax_to_torch(saxs_loss)

    # 3. Use in Torch
    # Atoms at (0,0,0) and (1,0,0).
    coords_torch = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], requires_grad=True)
    loss = torch_saxs(coords_torch)

    assert loss.dim() == 0
    loss.backward()

    assert coords_torch.grad is not None
    assert torch.all(torch.isfinite(coords_torch.grad))
    assert not torch.all(coords_torch.grad == 0)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
@pytest.mark.parametrize("reduce", ["sum", "mean"])
@pytest.mark.parametrize("layout", ["contiguous", "strided", "transposed", "expanded"])
def test_jax_to_torch_non_contiguous(layout: str, reduce: str) -> None:
    """Reductions send back expanded gradients, and inputs may be views."""
    base = torch.arange(1.0, 13.0).reshape(3, 4)
    x = {
        "contiguous": base,
        "strided": base[:, ::2],
        "transposed": base.T,
        "expanded": base[:1].expand(3, 4),
    }[layout].requires_grad_()

    y = jax_to_torch(lambda a: a**2)(x)
    getattr(y, reduce)().backward()

    scale = 1.0 if reduce == "sum" else 1.0 / x.numel()
    torch.testing.assert_close(y.detach(), x.detach() ** 2)
    torch.testing.assert_close(x.grad, 2 * x.detach() * scale)
