"""
Tests for residue-based analytical Green's function computation.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from kubo.greens_residue import (
    extract_hamiltonian_kz_coefficients,
    build_resolvent_matrix_polynomial,
    matrix_polynomial_determinant_coefficients,
    find_poles,
    classify_poles,
    compute_residue_at_pole,
    compute_analytical_kernel,
    analytical_kernel_to_grid,
    _adjugate,
)
from kubo.config import PhysicsConfig
from kubo.models.toy import ToyBulk, ToyBulkParams
from kubo.models.orbitronic import OrbitronicBulk, OrbitronicBulkParams


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------

@pytest.fixture
def toy_hamiltonian():
    """Simple 2x2 toy model: H(k) = k^2/(2m) I + Δ σ_z"""
    bulk = ToyBulk.from_params(ToyBulkParams(mass=1.0, gap=0.5))
    return lambda kx, ky, kz: bulk.hamiltonian([kx, ky, kz])


@pytest.fixture
def orbitronic_hamiltonian():
    """3x3 orbitronic model"""
    bulk = OrbitronicBulk.from_params(OrbitronicBulkParams(
        mass=1.0,
        gamma=0.3,
        J=0.0,  # No exchange for simplicity
        magnetisation=[0.0, 0.0, 0.0],
    ))
    return lambda kx, ky, kz: bulk.hamiltonian([kx, ky, kz])


@pytest.fixture
def physics():
    return PhysicsConfig(eta=0.1, mu=0.0, temperature=0.0)


# ----------------------------------------------------------------------
# Test polynomial extraction
# ----------------------------------------------------------------------

class TestPolynomialExtraction:
    def test_toy_model_quadratic_in_kz(self, toy_hamiltonian):
        """Toy model should be exactly quadratic in kz."""
        coeffs = extract_hamiltonian_kz_coefficients(
            toy_hamiltonian, kx=0.5, ky=0.3, max_degree=2
        )

        assert len(coeffs) == 3  # A_0, A_1, A_2
        assert coeffs[0].shape == (2, 2)

        # A_1 should be zero (no linear kz term)
        assert_allclose(coeffs[1], 0.0, atol=1e-10)

        # A_2 should be (1/2m) * I = 0.5 * I for m=1
        expected_A2 = 0.5 * np.eye(2)
        assert_allclose(coeffs[2], expected_A2, atol=1e-10)

    def test_orbitronic_model_quadratic_in_kz(self, orbitronic_hamiltonian):
        """Orbitronic model should also be quadratic in kz."""
        coeffs = extract_hamiltonian_kz_coefficients(
            orbitronic_hamiltonian, kx=0.5, ky=0.3, max_degree=2
        )

        assert len(coeffs) == 3
        assert coeffs[0].shape == (3, 3)

    def test_reconstruction_matches_original(self, toy_hamiltonian):
        """Polynomial should reconstruct the Hamiltonian exactly."""
        kx, ky = 0.5, 0.3
        coeffs = extract_hamiltonian_kz_coefficients(
            toy_hamiltonian, kx, ky, max_degree=2
        )

        # Test at several kz values
        for kz in [-1.0, 0.0, 0.5, 1.5]:
            H_original = toy_hamiltonian(kx, ky, kz)
            H_reconstructed = sum(c * (kz ** i) for i, c in enumerate(coeffs))
            assert_allclose(H_reconstructed, H_original, atol=1e-10)


# ----------------------------------------------------------------------
# Test pole finding
# ----------------------------------------------------------------------

class TestPoleFinding:
    def test_toy_model_has_four_poles(self, toy_hamiltonian, physics):
        """2x2 model with quadratic kz should have 4 poles."""
        coeffs = extract_hamiltonian_kz_coefficients(
            toy_hamiltonian, kx=0.0, ky=0.0, max_degree=2
        )
        M_coeffs = build_resolvent_matrix_polynomial(coeffs, omega=0.0, eta=physics.eta)
        det_coeffs = matrix_polynomial_determinant_coefficients(M_coeffs)
        poles = find_poles(det_coeffs)

        assert len(poles) == 4

    def test_orbitronic_model_has_six_poles(self, orbitronic_hamiltonian, physics):
        """3x3 model with quadratic kz should have 6 poles."""
        coeffs = extract_hamiltonian_kz_coefficients(
            orbitronic_hamiltonian, kx=0.0, ky=0.0, max_degree=2
        )
        M_coeffs = build_resolvent_matrix_polynomial(coeffs, omega=0.0, eta=physics.eta)
        det_coeffs = matrix_polynomial_determinant_coefficients(M_coeffs)
        poles = find_poles(det_coeffs)

        assert len(poles) == 6

    def test_no_real_poles_with_finite_eta(self, toy_hamiltonian, physics):
        """With η > 0, no poles should lie on the real axis."""
        coeffs = extract_hamiltonian_kz_coefficients(
            toy_hamiltonian, kx=0.0, ky=0.0, max_degree=2
        )
        M_coeffs = build_resolvent_matrix_polynomial(coeffs, omega=0.0, eta=physics.eta)
        det_coeffs = matrix_polynomial_determinant_coefficients(M_coeffs)
        poles = find_poles(det_coeffs)

        upper, lower, real = classify_poles(poles, tol=1e-8)
        assert len(real) == 0
        assert len(upper) + len(lower) == len(poles)

    def test_poles_symmetric_under_conjugation(self, toy_hamiltonian, physics):
        """For Hermitian H, poles should come in conjugate pairs."""
        coeffs = extract_hamiltonian_kz_coefficients(
            toy_hamiltonian, kx=0.0, ky=0.0, max_degree=2
        )
        M_coeffs = build_resolvent_matrix_polynomial(coeffs, omega=0.0, eta=physics.eta)
        det_coeffs = matrix_polynomial_determinant_coefficients(M_coeffs)
        poles = find_poles(det_coeffs)

        # Each pole should have its complex conjugate also in the list
        for pole in poles:
            conj = np.conj(pole)
            distances = np.abs(poles - conj)
            assert np.min(distances) < 1e-8, f"No conjugate found for pole {pole}"


# ----------------------------------------------------------------------
# Test adjugate computation
# ----------------------------------------------------------------------

class TestAdjugate:
    def test_adjugate_2x2(self):
        """Test adjugate for 2x2 matrix."""
        M = np.array([[1, 2], [3, 4]], dtype=complex)
        adj = _adjugate(M)

        # For 2x2: adj([[a,b],[c,d]]) = [[d,-b],[-c,a]]
        expected = np.array([[4, -2], [-3, 1]], dtype=complex)
        assert_allclose(adj, expected)

    def test_adjugate_identity_property(self):
        """adj(M) @ M = det(M) * I"""
        M = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 10]], dtype=complex)
        adj = _adjugate(M)
        det = np.linalg.det(M)

        result = adj @ M
        expected = det * np.eye(3)
        assert_allclose(result, expected, atol=1e-10)


# ----------------------------------------------------------------------
# Test residue computation
# ----------------------------------------------------------------------

class TestResidueComputation:
    def test_residue_sum_rule(self, toy_hamiltonian, physics):
        """
        Sum of residues should relate to G(z) behavior.
        Specifically, for z→0⁺ and z→0⁻, we can check consistency.
        """
        kernel = compute_analytical_kernel(
            omega=0.0, kx=0.0, ky=0.0,
            H=toy_hamiltonian, physics=physics, max_degree=2
        )

        # Sum of upper residues (times i) should equal G(0⁺) contribution
        # Sum of lower residues (times -i) should equal G(0⁻) contribution
        upper_sum = sum(1j * p.residue for p in kernel.upper_poles)
        lower_sum = sum(-1j * p.residue for p in kernel.lower_poles)

        # At z=0, these should combine to give G(0)
        G_at_zero = kernel.evaluate(0.0)

        # The value at z=0 should be (upper_sum + lower_sum)/2 by symmetry
        expected_G0 = 0.5 * (upper_sum + lower_sum)
        assert_allclose(G_at_zero, expected_G0, atol=1e-10)


# ----------------------------------------------------------------------
# Test full kernel computation
# ----------------------------------------------------------------------

class TestAnalyticalKernel:
    def test_kernel_creation_toy(self, toy_hamiltonian, physics):
        """Test kernel creation for toy model."""
        kernel = compute_analytical_kernel(
            omega=0.0, kx=0.0, ky=0.0,
            H=toy_hamiltonian, physics=physics, max_degree=2
        )

        assert kernel.dim == 2
        assert len(kernel.poles) == 4
        assert len(kernel.upper_poles) == 2
        assert len(kernel.lower_poles) == 2

    def test_kernel_creation_orbitronic(self, orbitronic_hamiltonian, physics):
        """Test kernel creation for orbitronic model."""
        kernel = compute_analytical_kernel(
            omega=0.0, kx=0.0, ky=0.0,
            H=orbitronic_hamiltonian, physics=physics, max_degree=2
        )

        assert kernel.dim == 3
        assert len(kernel.poles) == 6
        assert len(kernel.upper_poles) == 3
        assert len(kernel.lower_poles) == 3

    def test_kernel_decay_at_large_z(self, toy_hamiltonian, physics):
        """G(z) should decay exponentially for large |z|."""
        kernel = compute_analytical_kernel(
            omega=0.0, kx=0.0, ky=0.0,
            H=toy_hamiltonian, physics=physics, max_degree=2
        )

        z_small = 1.0
        z_large = 10.0

        G_small = kernel.evaluate(z_small)
        G_large = kernel.evaluate(z_large)

        # G(z) should decay: |G(10)| << |G(1)|
        norm_small = np.linalg.norm(G_small)
        norm_large = np.linalg.norm(G_large)

        assert norm_large < 0.1 * norm_small

    def test_kernel_continuity_across_zero(self, toy_hamiltonian, physics):
        """G(z) should be continuous at z=0."""
        kernel = compute_analytical_kernel(
            omega=0.0, kx=0.0, ky=0.0,
            H=toy_hamiltonian, physics=physics, max_degree=2
        )

        eps = 1e-6
        G_plus = kernel.evaluate(eps)
        G_minus = kernel.evaluate(-eps)
        G_zero = kernel.evaluate(0.0)

        # G should be approximately continuous
        assert_allclose(G_plus, G_zero, rtol=1e-3)
        assert_allclose(G_minus, G_zero, rtol=1e-3)

    def test_grid_evaluation(self, toy_hamiltonian, physics):
        """Test evaluation on a grid."""
        kernel = compute_analytical_kernel(
            omega=0.0, kx=0.0, ky=0.0,
            H=toy_hamiltonian, physics=physics, max_degree=2
        )

        z_grid = np.linspace(-5, 5, 101)
        G_grid = analytical_kernel_to_grid(kernel, z_grid)

        assert G_grid.shape == (101, 2, 2)
        assert np.all(np.isfinite(G_grid))


# ----------------------------------------------------------------------
# Test comparison with direct k-space integration (validation)
# ----------------------------------------------------------------------

class TestValidation:
    def test_matches_direct_integration_toy(self, toy_hamiltonian, physics):
        """
        Compare analytical result with numerical k-space integration.
        This is a more stringent test.
        """
        kernel = compute_analytical_kernel(
            omega=0.0, kx=0.0, ky=0.0,
            H=toy_hamiltonian, physics=physics, max_degree=2
        )

        # Numerical integration for comparison
        kz_grid = np.linspace(-10, 10, 2001)
        dkz = kz_grid[1] - kz_grid[0]

        # Compute G(kz) on grid
        G_kz = []
        for kz in kz_grid:
            H_k = toy_hamiltonian(0.0, 0.0, kz)
            M = (physics.eta * 1j) * np.eye(2) - H_k
            G_kz.append(np.linalg.inv(M))
        G_kz = np.array(G_kz)

        # Test at a few z values
        for z in [0.5, 1.0, 2.0]:
            # Numerical integration
            G_numerical = np.sum(
                G_kz * np.exp(1j * kz_grid[:, None, None] * z),
                axis=0
            ) * dkz / (2 * np.pi)

            # Analytical result
            G_analytical = kernel.evaluate(z)

            assert_allclose(G_analytical, G_numerical, rtol=0.05, atol=1e-4)

    def test_matches_direct_integration_orbitronic(self, orbitronic_hamiltonian, physics):
        """Compare analytical result with numerical integration for orbitronic."""
        kernel = compute_analytical_kernel(
            omega=0.0, kx=0.0, ky=0.0,
            H=orbitronic_hamiltonian, physics=physics, max_degree=2
        )

        kz_grid = np.linspace(-10, 10, 2001)
        dkz = kz_grid[1] - kz_grid[0]

        G_kz = []
        for kz in kz_grid:
            H_k = orbitronic_hamiltonian(0.0, 0.0, kz)
            M = (physics.eta * 1j) * np.eye(3) - H_k
            G_kz.append(np.linalg.inv(M))
        G_kz = np.array(G_kz)

        for z in [0.5, 1.0, 2.0]:
            G_numerical = np.sum(
                G_kz * np.exp(1j * kz_grid[:, None, None] * z),
                axis=0
            ) * dkz / (2 * np.pi)

            G_analytical = kernel.evaluate(z)

            assert_allclose(G_analytical, G_numerical, rtol=0.05, atol=1e-4)
