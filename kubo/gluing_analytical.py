"""
Gluing module for analytical (residue-based) Green's function kernels.

This module provides gluing functionality that works with AnalyticalKernel
objects, enabling analytical z-integration in the Kubo-Streda formulas.

The key advantage: since G(z) = sum_i R_i * exp(i*k_i*z), integrals over z
and z' can be computed analytically rather than numerically.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass
from typing import Callable

from .greens_residue import AnalyticalKernel, PoleData, compute_analytical_kernel
from .config import PhysicsConfig

ArrayC = NDArray[np.complex128]
BulkHamiltonian = Callable[[float, float, float], np.ndarray]


# ----------------------------------------------------------------------
# region Data structures
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class AnalyticalGluingData:
    """
    Precomputed data for analytical gluing of two bulk Green's functions.

    Contains the pole structure and residues for both left and right bulks,
    plus the interface Green's function G(0,0).

    Attributes
    ----------
    kernel_L : AnalyticalKernel
        Left bulk Green's function (z < 0)
    kernel_R : AnalyticalKernel
        Right bulk Green's function (z > 0)
    G00 : ArrayC
        Interface Green's function G(z=0, z'=0)
    inv_GL00 : ArrayC
        Inverse of G_L(0,0)
    inv_GR00 : ArrayC
        Inverse of G_R(0,0)
    F_coeffs_L : list[tuple[complex, ArrayC]]
        (k_i, coefficient) pairs for F_L(z) = -G_L(z,0) @ inv(G_L(0,0))
    Fbar_coeffs_L : list[tuple[complex, ArrayC]]
        (k_i, coefficient) pairs for Fbar_L(z') = -inv(G_L(0,0)) @ G_L(0,z')
    F_coeffs_R : list[tuple[complex, ArrayC]]
        (k_i, coefficient) pairs for F_R(z)
    Fbar_coeffs_R : list[tuple[complex, ArrayC]]
        (k_i, coefficient) pairs for Fbar_R(z')
    """
    kernel_L: AnalyticalKernel
    kernel_R: AnalyticalKernel
    G00: ArrayC
    inv_GL00: ArrayC
    inv_GR00: ArrayC
    F_coeffs_L: list[tuple[complex, ArrayC]]
    Fbar_coeffs_L: list[tuple[complex, ArrayC]]
    F_coeffs_R: list[tuple[complex, ArrayC]]
    Fbar_coeffs_R: list[tuple[complex, ArrayC]]
    dim: int


# endregion
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# region Helper functions
# ----------------------------------------------------------------------

def _evaluate_exponential_sum(
    coeffs: list[tuple[complex, ArrayC]],
    z: float,
) -> ArrayC:
    """
    Evaluate sum_i C_i * exp(i * k_i * z) for given coefficients.

    Parameters
    ----------
    coeffs : list of (k_i, C_i) tuples
        Pole positions and coefficient matrices
    z : float
        Position to evaluate at

    Returns
    -------
    result : ArrayC
        Sum of exponential terms
    """
    if len(coeffs) == 0:
        raise ValueError("Empty coefficient list")

    dim = coeffs[0][1].shape[0]
    result = np.zeros((dim, dim), dtype=np.complex128)

    for k_i, C_i in coeffs:
        result += C_i * np.exp(1j * k_i * z)

    return result


def _compute_log_derivative_at_interface(
    kernel: AnalyticalKernel,
    side: str,  # "left" or "right"
    mass: float,
) -> ArrayC:
    """
    Compute the log-derivative matrix L = (1/2m) * F'(0±) analytically.

    For F(z) = -G(z,0) @ inv(G(0,0)) = sum_i C_i exp(i*k_i*z)
    We have F'(z) = sum_i (i*k_i) * C_i exp(i*k_i*z)
    At z=0: F'(0) = sum_i (i*k_i) * C_i

    Parameters
    ----------
    kernel : AnalyticalKernel
        Bulk kernel for left or right side
    side : str
        "left" for z < 0, "right" for z > 0
    mass : float
        Effective mass

    Returns
    -------
    L : ArrayC
        Log-derivative matrix
    """
    G00 = kernel.evaluate(0.0)
    inv_G00 = np.linalg.inv(G00)

    # F(z) = -G(z,0) @ inv(G(0,0))
    # G(z,0) for z on the appropriate side uses the appropriate poles

    # For left side (z < 0 approaching 0 from below): use lower half-plane poles
    # For right side (z > 0 approaching 0 from above): use upper half-plane poles
    if side == "left":
        poles = kernel.lower_poles
        # Derivative approaching from z=0⁻
        sign = -1j  # lower half-plane contribution
    else:  # right
        poles = kernel.upper_poles
        sign = 1j  # upper half-plane contribution

    # G(z,0) = sign * sum_i R_i exp(i*k_i*z) for appropriate poles
    # F(z) = -G(z,0) @ inv(G00) = -sign * sum_i R_i @ inv(G00) exp(i*k_i*z)
    # F'(z) = -sign * sum_i (i*k_i) R_i @ inv(G00) exp(i*k_i*z)
    # F'(0) = -sign * sum_i (i*k_i) R_i @ inv(G00)

    F_deriv = np.zeros((kernel.dim, kernel.dim), dtype=np.complex128)
    for pole in poles:
        F_deriv += (-sign) * (1j * pole.kz) * pole.residue @ inv_G00

    L = F_deriv / (2.0 * mass)
    return L


# endregion
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# region Gluing precomputation
# ----------------------------------------------------------------------

def precompute_analytical_gluing(
    kernel_L: AnalyticalKernel,
    kernel_R: AnalyticalKernel,
    H_int: ArrayC,
    m_L: float,
    m_R: float,
) -> AnalyticalGluingData:
    """
    Precompute analytical gluing data from left and right bulk kernels.

    Parameters
    ----------
    kernel_L : AnalyticalKernel
        Left bulk Green's function
    kernel_R : AnalyticalKernel
        Right bulk Green's function
    H_int : ArrayC
        Interface Hamiltonian (d x d matrix)
    m_L, m_R : float
        Effective masses on left and right

    Returns
    -------
    gluing : AnalyticalGluingData
        Precomputed gluing data
    """
    dim = kernel_L.dim
    if kernel_R.dim != dim:
        raise ValueError(f"Dimension mismatch: left={kernel_L.dim}, right={kernel_R.dim}")
    if H_int.shape != (dim, dim):
        raise ValueError(f"H_int shape {H_int.shape} doesn't match dim={dim}")

    # G(0,0) for each bulk
    GL00 = kernel_L.evaluate(0.0)
    GR00 = kernel_R.evaluate(0.0)
    inv_GL00 = np.linalg.inv(GL00)
    inv_GR00 = np.linalg.inv(GR00)

    # Log-derivative matrices
    L_L = _compute_log_derivative_at_interface(kernel_L, "left", m_L)
    L_R = _compute_log_derivative_at_interface(kernel_R, "right", m_R)

    # Interface Green's function
    G00 = np.linalg.inv(-H_int + L_R - L_L)

    # F(z) coefficients: F(z) = -G(z,0) @ inv(G(0,0))
    # For z < 0: G_L(z,0) = -i * sum_{Im(k)<0} R_i exp(i*k_i*z)
    # F_L(z) = -G_L(z,0) @ inv(GL00) = i * sum_{Im(k)<0} R_i @ inv(GL00) exp(i*k_i*z)

    F_coeffs_L = []
    for pole in kernel_L.lower_poles:
        coeff = (-1j) * (-1) * pole.residue @ inv_GL00  # -G(z,0)@inv with lower HP sign
        F_coeffs_L.append((pole.kz, coeff))

    F_coeffs_R = []
    for pole in kernel_R.upper_poles:
        coeff = (1j) * (-1) * pole.residue @ inv_GR00  # -G(z,0)@inv with upper HP sign
        F_coeffs_R.append((pole.kz, coeff))

    # Fbar(z') coefficients: Fbar(z') = -inv(G(0,0)) @ G(0,z')
    # G(0,z') = G(-z', 0)^T (by symmetry for time-reversal invariant systems)
    # More generally: G(0,z') for z' < 0 uses G_L at delta_z = -z' > 0 → upper HP
    # This needs careful treatment based on the sign of z'

    # For z' < 0: G_L(0,z') with z' < 0 means delta_z = 0 - z' = -z' > 0 → upper HP
    Fbar_coeffs_L = []
    for pole in kernel_L.upper_poles:
        # G(0,z') for z' < 0: delta = -z' > 0, use upper poles
        # But we need exp(i*k_i*(-z')) for the z' dependence
        # Fbar(z') = -inv(GL00) @ G_L(0,z')
        # G_L(0, z') = i * sum_{upper} R_i exp(i*k_i*(0-z')) = i * sum R_i exp(-i*k_i*z')
        # So Fbar(z') = -inv(GL00) @ [i * sum R_i exp(-i*k_i*z')]
        #             = sum (-i * inv(GL00) @ R_i) exp(-i*k_i*z')
        coeff = -1j * inv_GL00 @ pole.residue
        # Note: the exponent is -i*k_i*z', equivalent to i*(-k_i)*z'
        # We store (-conj(k_i), coeff) since exp(-i*k*z') = exp(i*(-k)*z')
        Fbar_coeffs_L.append((-pole.kz, coeff))

    # For z' > 0: G_R(0,z') with z' > 0 means delta_z = 0 - z' = -z' < 0 → lower HP
    Fbar_coeffs_R = []
    for pole in kernel_R.lower_poles:
        coeff = 1j * inv_GR00 @ pole.residue  # sign from lower HP
        Fbar_coeffs_R.append((-pole.kz, coeff))

    return AnalyticalGluingData(
        kernel_L=kernel_L,
        kernel_R=kernel_R,
        G00=G00,
        inv_GL00=inv_GL00,
        inv_GR00=inv_GR00,
        F_coeffs_L=F_coeffs_L,
        Fbar_coeffs_L=Fbar_coeffs_L,
        F_coeffs_R=F_coeffs_R,
        Fbar_coeffs_R=Fbar_coeffs_R,
        dim=dim,
    )


# endregion
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# region Evaluation functions
# ----------------------------------------------------------------------

def evaluate_F(
    gluing: AnalyticalGluingData,
    z: float,
) -> ArrayC:
    """
    Evaluate F(z) at a single z point.

    F(z) = -G(z,0) @ inv(G(0,0)) for the appropriate side.

    Parameters
    ----------
    gluing : AnalyticalGluingData
        Precomputed gluing data
    z : float
        Position

    Returns
    -------
    F_z : ArrayC
        F matrix at z
    """
    if z < 0:
        return _evaluate_exponential_sum(gluing.F_coeffs_L, z)
    elif z > 0:
        return _evaluate_exponential_sum(gluing.F_coeffs_R, z)
    else:
        # At z=0, F(0) = -I
        return -np.eye(gluing.dim, dtype=np.complex128)


def evaluate_Fbar(
    gluing: AnalyticalGluingData,
    zp: float,
) -> ArrayC:
    """
    Evaluate Fbar(z') at a single z' point.

    Fbar(z') = -inv(G(0,0)) @ G(0,z') for the appropriate side.

    Parameters
    ----------
    gluing : AnalyticalGluingData
        Precomputed gluing data
    zp : float
        Position z'

    Returns
    -------
    Fbar_zp : ArrayC
        Fbar matrix at z'
    """
    if zp < 0:
        return _evaluate_exponential_sum(gluing.Fbar_coeffs_L, zp)
    elif zp > 0:
        return _evaluate_exponential_sum(gluing.Fbar_coeffs_R, zp)
    else:
        # At z'=0, Fbar(0) = -I
        return -np.eye(gluing.dim, dtype=np.complex128)


def evaluate_glued_greens(
    gluing: AnalyticalGluingData,
    z: float,
    zp: float,
) -> ArrayC:
    """
    Evaluate the glued Green's function G(z, z') at a single (z, z') point.

    G(z, z') = F(z) @ G00 @ Fbar(z')
               + Θ(-z) Θ(-z') G_L_bar(z, z')
               + Θ(z) Θ(z') G_R_bar(z, z')

    Parameters
    ----------
    gluing : AnalyticalGluingData
        Precomputed gluing data
    z, zp : float
        Positions

    Returns
    -------
    G : ArrayC
        Glued Green's function at (z, z')
    """
    # Core term: F(z) @ G00 @ Fbar(z')
    F_z = evaluate_F(gluing, z)
    Fbar_zp = evaluate_Fbar(gluing, zp)
    core = F_z @ gluing.G00 @ Fbar_zp

    # Same-side barred contributions
    # G_L_bar = G_L(z-z') - G_L(z,0) @ inv(G_L00) @ G_L(0,z')
    # G_R_bar = G_R(z-z') - G_R(z,0) @ inv(G_R00) @ G_R(0,z')

    if z < 0 and zp < 0:
        # Both on left
        delta_z = z - zp
        G_L_delta = gluing.kernel_L.evaluate(delta_z)
        G_L_z0 = gluing.kernel_L.evaluate(z)
        G_L_0zp = gluing.kernel_L.evaluate(-zp)  # G(0,z') = G(-z') by translation
        G_L_bar = G_L_delta - G_L_z0 @ gluing.inv_GL00 @ G_L_0zp
        return core + G_L_bar

    elif z > 0 and zp > 0:
        # Both on right
        delta_z = z - zp
        G_R_delta = gluing.kernel_R.evaluate(delta_z)
        G_R_z0 = gluing.kernel_R.evaluate(z)
        G_R_0zp = gluing.kernel_R.evaluate(-zp)
        G_R_bar = G_R_delta - G_R_z0 @ gluing.inv_GR00 @ G_R_0zp
        return core + G_R_bar

    else:
        # Opposite sides: only core term
        return core


def evaluate_glued_greens_grid(
    gluing: AnalyticalGluingData,
    z_grid: NDArray[np.float64],
    zp_grid: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], ArrayC]:
    """
    Evaluate glued Green's function on a (z, z') grid.

    Parameters
    ----------
    gluing : AnalyticalGluingData
        Precomputed gluing data
    z_grid : NDArray
        z coordinates
    zp_grid : NDArray, optional
        z' coordinates. If None, uses z_grid.

    Returns
    -------
    z : NDArray
        z grid
    zp : NDArray
        z' grid
    G : ArrayC
        Shape (len(z), len(zp), dim, dim)
    """
    if zp_grid is None:
        zp_grid = z_grid

    z = np.asarray(z_grid, dtype=float)
    zp = np.asarray(zp_grid, dtype=float)

    G = np.zeros((len(z), len(zp), gluing.dim, gluing.dim), dtype=np.complex128)

    for i, zi in enumerate(z):
        for j, zpj in enumerate(zp):
            G[i, j] = evaluate_glued_greens(gluing, zi, zpj)

    return z, zp, G


# endregion
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# region Analytical z-integration for Kubo formulas
# ----------------------------------------------------------------------

def integrate_zp_analytical(
    gluing: AnalyticalGluingData,
    z: float,
    integrand_func: Callable[[ArrayC], ArrayC],
) -> ArrayC:
    """
    Analytically integrate over z' for a given z.

    For integrands of the form Tr[A @ G(z,z') @ B @ G(z',z)],
    the z' integration can be done analytically using the exponential structure.

    This is a placeholder for the full analytical integration.
    The actual implementation depends on the specific Kubo formula structure.

    Parameters
    ----------
    gluing : AnalyticalGluingData
        Precomputed gluing data
    z : float
        Fixed z coordinate
    integrand_func : callable
        Function that takes G(z, z') and returns the integrand contribution

    Returns
    -------
    result : ArrayC
        Integrated result

    Notes
    -----
    For the exponential structure G(z,z') = sum_ij C_ij exp(i*k_i*z + i*k_j*z'),
    integrals like ∫dz' exp(i*k*z') from -∞ to 0 give 1/(i*k) for Im(k) > 0.

    This enables closed-form evaluation of the Kubo integrals.
    """
    # TODO: Implement full analytical z' integration
    # This requires expanding the Kubo formula in terms of pole contributions
    raise NotImplementedError(
        "Analytical z' integration requires formula-specific implementation. "
        "See the docstring for the general approach."
    )


# endregion
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# region Convenience constructors
# ----------------------------------------------------------------------

def build_analytical_gluing(
    omega: float,
    kx: float,
    ky: float,
    H_L: BulkHamiltonian,
    H_R: BulkHamiltonian,
    H_int: ArrayC,
    physics: PhysicsConfig,
    m_L: float,
    m_R: float,
    max_degree: int = 2,
) -> AnalyticalGluingData:
    """
    Build analytical gluing data from Hamiltonians.

    Convenience function that computes both bulk kernels and gluing in one call.

    Parameters
    ----------
    omega : float
        Frequency
    kx, ky : float
        In-plane momenta
    H_L, H_R : BulkHamiltonian
        Left and right bulk Hamiltonians
    H_int : ArrayC
        Interface Hamiltonian
    physics : PhysicsConfig
        Physics configuration
    m_L, m_R : float
        Effective masses
    max_degree : int
        Maximum polynomial degree of H in kz

    Returns
    -------
    gluing : AnalyticalGluingData
        Complete analytical gluing data
    """
    kernel_L = compute_analytical_kernel(omega, kx, ky, H_L, physics, max_degree)
    kernel_R = compute_analytical_kernel(omega, kx, ky, H_R, physics, max_degree)

    return precompute_analytical_gluing(kernel_L, kernel_R, H_int, m_L, m_R)


# endregion
# ----------------------------------------------------------------------
