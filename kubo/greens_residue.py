"""
Residue-based analytical computation of real-space Green's functions.

Instead of FFT, we use contour integration (Jordan's lemma + residue theorem)
to compute G(z) analytically. This:
1. Eliminates FFT grid artifacts (wrap-around, aliasing)
2. Provides G(z) in closed form: sum of exponentials
3. Enables analytical z-integration in Kubo formulas

For a Hamiltonian H(k_z) that is polynomial in k_z (degree p), the Green's
function G(k_z) = [(ω+iη)I - H(k_z)]^{-1} has poles where det[(ω+iη)I - H(k_z)] = 0.
This is a polynomial equation of degree d*p in k_z, where d is the matrix dimension.

For the orbitronic model (d=3, p=2): 6 poles
For the toy model (d=2, p=2): 4 poles
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from numpy.polynomial import polynomial as P
from typing import Callable, NamedTuple
from dataclasses import dataclass

from .config import PhysicsConfig

# Type aliases
ArrayC = NDArray[np.complex128]
BulkHamiltonian = Callable[[float, float, float], np.ndarray]


# ----------------------------------------------------------------------
# region Data structures
# ----------------------------------------------------------------------

class PoleData(NamedTuple):
    """Data for a single pole of the Green's function."""
    kz: complex           # Pole location in k_z
    residue: ArrayC       # Residue matrix (d x d)
    half_plane: str       # "upper" if Im(kz) > 0, "lower" if Im(kz) < 0


@dataclass(frozen=True)
class AnalyticalKernel:
    """
    Analytical representation of the real-space bulk Green's function.

    G(z) = sum_i R_i * exp(i * k_i * z)  for appropriate poles

    For z > 0: sum over poles with Im(k_i) > 0 (upper half-plane)
    For z < 0: sum over poles with Im(k_i) < 0 (lower half-plane)

    Attributes
    ----------
    poles : list[PoleData]
        List of poles with their residues
    omega : float
        Frequency at which the kernel was computed
    kx, ky : float
        In-plane momenta
    dim : int
        Matrix dimension (e.g., 3 for orbitronic)
    """
    poles: list[PoleData]
    omega: float
    kx: float
    ky: float
    dim: int

    @property
    def upper_poles(self) -> list[PoleData]:
        """Poles in upper half-plane (Im(kz) > 0), used for z > 0."""
        return [p for p in self.poles if p.half_plane == "upper"]

    @property
    def lower_poles(self) -> list[PoleData]:
        """Poles in lower half-plane (Im(kz) < 0), used for z < 0."""
        return [p for p in self.poles if p.half_plane == "lower"]

    def evaluate(self, z: float | NDArray[np.float64]) -> ArrayC:
        """
        Evaluate G(z) at one or more z values.

        Parameters
        ----------
        z : float or array
            Real-space coordinate(s)

        Returns
        -------
        G_z : ArrayC
            Shape (dim, dim) if z is scalar, (len(z), dim, dim) if z is array
        """
        z = np.atleast_1d(np.asarray(z, dtype=float))
        result = np.zeros((z.size, self.dim, self.dim), dtype=np.complex128)

        for i, zi in enumerate(z):
            if zi > 0:
                # Close contour in upper half-plane
                # G(z) = 2πi * sum of residues (with 1/2π from FT normalization)
                for pole in self.upper_poles:
                    result[i] += 1j * pole.residue * np.exp(1j * pole.kz * zi)
            elif zi < 0:
                # Close contour in lower half-plane (opposite orientation)
                for pole in self.lower_poles:
                    result[i] += -1j * pole.residue * np.exp(1j * pole.kz * zi)
            else:  # zi == 0
                # At z=0, need to handle carefully: average of limits or direct sum
                # Use half from each half-plane
                for pole in self.upper_poles:
                    result[i] += 0.5j * pole.residue
                for pole in self.lower_poles:
                    result[i] += -0.5j * pole.residue

        if result.shape[0] == 1:
            return result[0]
        return result

    def evaluate_on_grid(self, z_grid: NDArray[np.float64]) -> ArrayC:
        """
        Evaluate G(z) on a grid, returning shape (N, dim, dim).

        This is the interface expected by gluing routines.
        """
        return self.evaluate(z_grid)


# endregion
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# region Hamiltonian polynomial extraction
# ----------------------------------------------------------------------

def extract_hamiltonian_kz_coefficients(
    H: BulkHamiltonian,
    kx: float,
    ky: float,
    max_degree: int = 2,
    probe_points: int | None = None,
) -> list[ArrayC]:
    """
    Extract the polynomial coefficients of H(kx, ky, kz) in kz.

    Assumes H(kz) = A_0 + A_1 * kz + A_2 * kz^2 + ... + A_p * kz^p

    Uses numerical evaluation at several kz points and polynomial fitting.

    Parameters
    ----------
    H : BulkHamiltonian
        Function H(kx, ky, kz) -> (d, d) matrix
    kx, ky : float
        Fixed in-plane momenta
    max_degree : int
        Maximum expected polynomial degree in kz (default 2 for quadratic)
    probe_points : int, optional
        Number of kz points for fitting. Default is max_degree + 3 for robustness.

    Returns
    -------
    coeffs : list[ArrayC]
        [A_0, A_1, ..., A_p] where H(kz) = sum_i A_i * kz^i
        Each A_i has shape (d, d)
    """
    if probe_points is None:
        probe_points = max_degree + 3

    # Probe at several kz values (avoid 0 to get better conditioning)
    kz_probe = np.linspace(-2.0, 2.0, probe_points)

    # Evaluate H at each probe point
    H_samples = np.array([H(kx, ky, kz) for kz in kz_probe])  # (n_probe, d, d)
    d = H_samples.shape[1]

    # Fit polynomial to each matrix element
    coeffs = [np.zeros((d, d), dtype=np.complex128) for _ in range(max_degree + 1)]

    for i in range(d):
        for j in range(d):
            h_ij = H_samples[:, i, j]
            # Fit polynomial: h_ij(kz) = c_0 + c_1*kz + c_2*kz^2 + ...
            poly_coeffs = np.polyfit(kz_probe, h_ij, max_degree)
            # np.polyfit returns highest degree first, reverse it
            poly_coeffs = poly_coeffs[::-1]
            for deg, c in enumerate(poly_coeffs):
                coeffs[deg][i, j] = c

    return coeffs


def build_resolvent_matrix_polynomial(
    H_coeffs: list[ArrayC],
    omega: float,
    eta: float,
) -> list[ArrayC]:
    """
    Build the polynomial coefficients of M(kz) = (ω + iη)I - H(kz).

    If H(kz) = A_0 + A_1*kz + A_2*kz^2, then
    M(kz) = [(ω+iη)I - A_0] - A_1*kz - A_2*kz^2

    Parameters
    ----------
    H_coeffs : list[ArrayC]
        Polynomial coefficients of H(kz): [A_0, A_1, A_2, ...]
    omega : float
        Frequency
    eta : float
        Broadening parameter

    Returns
    -------
    M_coeffs : list[ArrayC]
        Polynomial coefficients of M(kz): [M_0, M_1, M_2, ...]
    """
    d = H_coeffs[0].shape[0]
    z_plus = omega + 1j * eta

    M_coeffs = []
    for deg, A in enumerate(H_coeffs):
        if deg == 0:
            M_coeffs.append(z_plus * np.eye(d, dtype=np.complex128) - A)
        else:
            M_coeffs.append(-A)

    return M_coeffs


# endregion
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# region Characteristic polynomial and pole finding
# ----------------------------------------------------------------------

def matrix_polynomial_determinant_coefficients(
    M_coeffs: list[ArrayC],
) -> NDArray[np.complex128]:
    """
    Compute the coefficients of det(M(kz)) as a polynomial in kz.

    For a d×d matrix polynomial M(kz) of degree p, det(M(kz)) is a
    polynomial of degree at most d*p in kz.

    Uses numerical evaluation and polynomial fitting.

    Parameters
    ----------
    M_coeffs : list[ArrayC]
        Polynomial coefficients [M_0, M_1, ..., M_p] of M(kz)

    Returns
    -------
    det_coeffs : NDArray
        Polynomial coefficients [c_0, c_1, ..., c_{d*p}] where
        det(M(kz)) = c_0 + c_1*kz + ... + c_{d*p}*kz^{d*p}
    """
    d = M_coeffs[0].shape[0]
    p = len(M_coeffs) - 1  # polynomial degree of M
    det_degree = d * p

    # Sample det(M(kz)) at enough points
    n_samples = det_degree + 5  # extra for robustness
    kz_samples = np.linspace(-3.0, 3.0, n_samples)

    det_samples = np.zeros(n_samples, dtype=np.complex128)
    for i, kz in enumerate(kz_samples):
        M_at_kz = sum(c * (kz ** deg) for deg, c in enumerate(M_coeffs))
        det_samples[i] = np.linalg.det(M_at_kz)

    # Fit polynomial
    det_coeffs = np.polyfit(kz_samples, det_samples, det_degree)
    # Reverse to get [c_0, c_1, ...] order
    det_coeffs = det_coeffs[::-1]

    return det_coeffs


def find_poles(
    det_coeffs: NDArray[np.complex128],
    tol: float = 1e-10,
) -> NDArray[np.complex128]:
    """
    Find the poles (roots of the characteristic polynomial).

    Parameters
    ----------
    det_coeffs : NDArray
        Polynomial coefficients [c_0, c_1, ..., c_n] (ascending order)
    tol : float
        Tolerance for considering a root as real (|Im| < tol)

    Returns
    -------
    poles : NDArray[complex]
        Array of pole locations in the complex kz plane
    """
    # numpy.roots expects descending order
    coeffs_descending = det_coeffs[::-1]
    poles = np.roots(coeffs_descending)

    return poles


def classify_poles(
    poles: NDArray[np.complex128],
    tol: float = 1e-12,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]]:
    """
    Classify poles into upper half-plane, lower half-plane, and real axis.

    Parameters
    ----------
    poles : NDArray[complex]
        Pole locations
    tol : float
        Tolerance for real axis classification

    Returns
    -------
    upper : NDArray
        Poles with Im(k) > tol
    lower : NDArray
        Poles with Im(k) < -tol
    real : NDArray
        Poles with |Im(k)| <= tol (should be empty if η > 0)
    """
    im = np.imag(poles)
    upper = poles[im > tol]
    lower = poles[im < -tol]
    real = poles[np.abs(im) <= tol]

    return upper, lower, real


# endregion
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# region Residue computation
# ----------------------------------------------------------------------

def compute_residue_at_pole(
    M_coeffs: list[ArrayC],
    pole: complex,
    det_coeffs: NDArray[np.complex128],
) -> ArrayC:
    """
    Compute the residue of G(kz) = M(kz)^{-1} at a simple pole.

    For a simple pole at kz = k_0:
        Res[G, k_0] = adj(M(k_0)) / (d/dkz det(M))|_{kz=k_0}

    where adj(M) is the adjugate (transpose of cofactor matrix).

    Parameters
    ----------
    M_coeffs : list[ArrayC]
        Polynomial coefficients of M(kz)
    pole : complex
        Pole location
    det_coeffs : NDArray
        Coefficients of det(M(kz))

    Returns
    -------
    residue : ArrayC
        Residue matrix (d x d)
    """
    # Evaluate M at the pole
    M_at_pole = sum(c * (pole ** deg) for deg, c in enumerate(M_coeffs))

    # Compute adjugate (for d×d matrix)
    d = M_at_pole.shape[0]
    adj_M = _adjugate(M_at_pole)

    # Derivative of det(M) = sum_i i * c_i * kz^{i-1}
    det_deriv_coeffs = np.array([
        i * det_coeffs[i] for i in range(1, len(det_coeffs))
    ])

    # Evaluate derivative at pole
    det_deriv_at_pole = sum(
        c * (pole ** i) for i, c in enumerate(det_deriv_coeffs)
    )

    if np.abs(det_deriv_at_pole) < 1e-14:
        raise ValueError(
            f"Derivative of determinant is near zero at pole {pole}. "
            "This may indicate a higher-order pole or numerical issues."
        )

    residue = adj_M / det_deriv_at_pole
    return residue


def _adjugate(M: ArrayC) -> ArrayC:
    """
    Compute the adjugate (classical adjoint) of a square matrix.

    adj(M)_{ij} = (-1)^{i+j} * det(M_{ji})

    where M_{ji} is the (j,i) minor (matrix with row j and column i removed).
    """
    d = M.shape[0]
    if d == 1:
        return np.array([[1.0]], dtype=np.complex128)

    adj = np.zeros((d, d), dtype=np.complex128)
    for i in range(d):
        for j in range(d):
            # Minor M_{ji}: remove row j, column i
            minor = np.delete(np.delete(M, j, axis=0), i, axis=1)
            adj[i, j] = ((-1) ** (i + j)) * np.linalg.det(minor)

    return adj


# endregion
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# region Main interface
# ----------------------------------------------------------------------

def compute_analytical_kernel(
    omega: float,
    kx: float,
    ky: float,
    H: BulkHamiltonian,
    physics: PhysicsConfig,
    max_degree: int = 2,
) -> AnalyticalKernel:
    """
    Compute the analytical real-space Green's function kernel.

    This is the main entry point for residue-based computation.

    Parameters
    ----------
    omega : float
        Frequency
    kx, ky : float
        In-plane momenta
    H : BulkHamiltonian
        Bulk Hamiltonian function H(kx, ky, kz) -> (d, d) matrix
    physics : PhysicsConfig
        Physics configuration (for η broadening)
    max_degree : int
        Maximum polynomial degree of H in kz (default 2)

    Returns
    -------
    kernel : AnalyticalKernel
        Analytical kernel with poles and residues
    """
    # Step 1: Extract H(kz) polynomial coefficients
    H_coeffs = extract_hamiltonian_kz_coefficients(H, kx, ky, max_degree)
    dim = H_coeffs[0].shape[0]

    # Step 2: Build resolvent M(kz) = (ω+iη)I - H(kz)
    M_coeffs = build_resolvent_matrix_polynomial(H_coeffs, omega, physics.eta)

    # Step 3: Get characteristic polynomial det(M(kz))
    det_coeffs = matrix_polynomial_determinant_coefficients(M_coeffs)

    # Step 4: Find poles
    poles = find_poles(det_coeffs)
    upper, lower, real_poles = classify_poles(poles)

    if len(real_poles) > 0:
        import warnings
        warnings.warn(
            f"Found {len(real_poles)} poles on the real axis. "
            "This may indicate η is too small or numerical precision issues.",
            RuntimeWarning
        )

    # Step 5: Compute residues at each pole
    pole_data = []

    for kz_pole in upper:
        residue = compute_residue_at_pole(M_coeffs, kz_pole, det_coeffs)
        pole_data.append(PoleData(kz=kz_pole, residue=residue, half_plane="upper"))

    for kz_pole in lower:
        residue = compute_residue_at_pole(M_coeffs, kz_pole, det_coeffs)
        pole_data.append(PoleData(kz=kz_pole, residue=residue, half_plane="lower"))

    return AnalyticalKernel(
        poles=pole_data,
        omega=omega,
        kx=kx,
        ky=ky,
        dim=dim,
    )


def analytical_kernel_to_grid(
    kernel: AnalyticalKernel,
    z_grid: NDArray[np.float64],
) -> ArrayC:
    """
    Evaluate analytical kernel on a z grid.

    Convenience function for compatibility with FFT-based code.

    Parameters
    ----------
    kernel : AnalyticalKernel
        Analytical kernel from compute_analytical_kernel
    z_grid : NDArray
        Real-space z coordinates

    Returns
    -------
    G_z : ArrayC
        Shape (len(z_grid), dim, dim)
    """
    return kernel.evaluate(z_grid)


# endregion
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# region Validation utilities
# ----------------------------------------------------------------------

def validate_against_fft(
    kernel: AnalyticalKernel,
    H: BulkHamiltonian,
    physics: PhysicsConfig,
    z_test: NDArray[np.float64],
    kz_grid: NDArray[np.float64],
    rtol: float = 1e-3,
    atol: float = 1e-6,
) -> dict:
    """
    Validate analytical kernel against FFT-based computation.

    Parameters
    ----------
    kernel : AnalyticalKernel
        Analytical kernel to validate
    H : BulkHamiltonian
        Hamiltonian function
    physics : PhysicsConfig
        Physics configuration
    z_test : NDArray
        z values to test
    kz_grid : NDArray
        kz grid for FFT comparison
    rtol, atol : float
        Relative and absolute tolerances

    Returns
    -------
    result : dict
        Validation results including max errors
    """
    from .greens import kspace_greens_retarded_on_kz_grid
    from .config import GridConfig

    # Compute analytical values
    G_analytical = kernel.evaluate(z_test)

    # Compute FFT-based values (rough comparison)
    nz = len(kz_grid)
    z_max = np.max(np.abs(z_test)) * 1.5

    # This is a simplified comparison - full validation would use
    # the same grid infrastructure
    G_kz = kspace_greens_retarded_on_kz_grid(
        kernel.omega, kernel.kx, kernel.ky, kz_grid, H, physics
    )

    # Manual FFT for comparison
    dkz = kz_grid[1] - kz_grid[0]
    G_fft = np.zeros((len(z_test), kernel.dim, kernel.dim), dtype=np.complex128)
    for i, z in enumerate(z_test):
        for j, kz in enumerate(kz_grid):
            G_fft[i] += G_kz[j] * np.exp(1j * kz * z) * dkz / (2 * np.pi)

    # Compute errors
    diff = np.abs(G_analytical - G_fft)
    max_abs_error = np.max(diff)
    max_rel_error = np.max(diff / (np.abs(G_fft) + 1e-10))

    passed = max_abs_error < atol or max_rel_error < rtol

    return {
        "passed": passed,
        "max_abs_error": max_abs_error,
        "max_rel_error": max_rel_error,
        "n_poles": len(kernel.poles),
        "n_upper": len(kernel.upper_poles),
        "n_lower": len(kernel.lower_poles),
    }


# endregion
# ----------------------------------------------------------------------
