"""GPyTorch kernels over geodesic feature embeddings.

The geodesic feature embedding maps a spatial location q to a vector

    ψ(q)_ℓ = d_g(q, z_ℓ),   ℓ = 1, …, M

where {z_ℓ} are M anchor points placed via k-means on the grid.
The kernel then acts on ψ(q) rather than on q directly, so that the
covariance structure respects the topology of the environment.

Three kernel types are implemented via composition with GPyTorch built-ins:

* ``GeodesicMatern52Kernel``  — Matérn 5/2 over ψ(q) features
* ``GeodesicMatern32Kernel``  — Matérn 3/2 over ψ(q) features (ablation)
* ``GeodesicRBFKernel``        — squared-exponential over ψ(q) (ablation)
* ``EuclideanRBFKernel``        — plain RBF over (x, y) (non-geodesic baseline)

All implementations delegate to GPyTorch built-ins so they correctly handle
full matrix, diagonal-only, and lazy-tensor evaluation modes.

References
----------
Stein, *Interpolation of Spatial Data*, Springer (1999), Chapter 2.
"""
from __future__ import annotations

from gpytorch.kernels import Kernel, MaternKernel, RBFKernel, ScaleKernel


def get_kernel(
    kernel_name: str,
    embedding: str = "geodesic",
) -> Kernel:
    """Factory: return a ScaleKernel wrapping a standard GPyTorch kernel.

    Parameters
    ----------
    kernel_name : str  one of ``"matern52"``, ``"matern32"``, ``"rbf"``
    embedding : str    ``"geodesic"`` or ``"euclidean"``
                       (controls feature preprocessing, not the kernel itself)

    Returns
    -------
    gpytorch.kernels.ScaleKernel wrapping the chosen inner kernel.
    Both lengthscale and outputscale are trainable.
    """
    nu_map = {"matern52": 2.5, "matern32": 1.5}

    if kernel_name in nu_map:
        inner: Kernel = MaternKernel(nu=nu_map[kernel_name])
    elif kernel_name == "rbf":
        inner = RBFKernel()
    else:
        raise ValueError(
            f"Unknown kernel {kernel_name!r}. Choose from 'matern52', 'matern32', 'rbf'."
        )

    return ScaleKernel(inner)


# ---------------------------------------------------------------------------
# Convenience aliases kept for import compatibility
# ---------------------------------------------------------------------------

GeodesicMatern52Kernel = lambda: get_kernel("matern52", "geodesic")  # noqa: E731
GeodesicMatern32Kernel = lambda: get_kernel("matern32", "geodesic")  # noqa: E731
GeodesicRBFKernel = lambda: get_kernel("rbf", "geodesic")            # noqa: E731
EuclideanRBFKernel = lambda: get_kernel("rbf", "euclidean")          # noqa: E731
