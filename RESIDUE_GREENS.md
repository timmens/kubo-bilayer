# Residue-Based Analytical Green's Functions

This document describes the `feature/residue-greens` branch, which introduces an alternative method for computing real-space Green's functions using contour integration instead of FFT.

## Motivation

When planning the implementation of Kubo-Streda integrals, we assessed the computational cost of the four remaining integration variables:

| Integral | Expected Cost | Notes |
|----------|---------------|-------|
| **k_parallel** | Heavy | Must resolve Fermi surface features; each point requires Green's function computation |
| **omega** | Moderate | Fermi-sea term; smoothness depends on η broadening |
| **k_phase (φ)** | Light | 32-64 points typically sufficient |
| **z'** | Potentially heavy | Double integral over real space if done numerically |

The **z' integral** was identified as a potential bottleneck: the glued Green's function G(z, z') lives on an (N_z × N_z') grid, and numerical integration would scale as O(N_z²) per (ω, k_∥) point.

## The Analytical Alternative

A suggestion from a former supervisor: if the Green's function is known in closed form, the z' integral can be evaluated **analytically**. This motivates replacing the FFT-based construction with a residue-theorem approach.

### How It Works

For a bulk Hamiltonian H(k_z) that is polynomial in k_z (typically quadratic), the retarded Green's function

```
G^R(ω, k_∥; k_z) = [(ω + iη)I - H(k_z)]^{-1}
```

has poles where det[(ω + iη)I - H(k_z)] = 0. This is a polynomial equation in k_z.

The real-space Green's function is obtained via Fourier transform:

```
G(z) = ∫ dk_z/(2π) G(k_z) e^{ik_z z}
```

Using **Jordan's lemma** and the **residue theorem**:
- For z > 0: close the contour in the upper half-plane, pick up poles with Im(k_z) > 0
- For z < 0: close in the lower half-plane, pick up poles with Im(k_z) < 0

Result: **G(z) is a sum of exponentials**

```
G(z) = Σᵢ Rᵢ exp(ikᵢz)
```

where kᵢ are the poles and Rᵢ are the residue matrices.

### Polynomial Degree

For a d×d Hamiltonian with k_z appearing up to degree p:

| Model | Dimension (d) | k_z degree (p) | Polynomial degree (d×p) |
|-------|---------------|----------------|-------------------------|
| Toy | 2×2 | 2 | 4 poles |
| Orbitronic | 3×3 | 2 | 6 poles |

## Trade-off Analysis

### Is solving a 6th-order polynomial reasonable?

**Yes.** Here's the comparison:

| Approach | Cost per (ω, k_∥) | z' integral |
|----------|-------------------|-------------|
| **FFT** | O(N_z log N_z) ≈ 10,000 ops for N_z=1024 | Numerical: O(N_z) or O(N_z²) |
| **Residue** | O(n³) ≈ 216 ops for n=6 roots | **Analytical**: eliminated entirely |

The root-finding via `numpy.roots` uses the companion matrix eigenvalue method—essentially free for degree 6.

### Advantages of Residue Approach

1. **Eliminates z' numerical integration** — The exponential structure enables closed-form integrals
2. **No FFT artifacts** — No wrap-around, aliasing, or grid-dependent errors
3. **Exact for any z** — No interpolation needed; evaluate anywhere
4. **Physical insight** — Poles correspond to propagating/evanescent modes

### Potential Concerns

1. **Root-finding stability** — Near-degenerate poles can cause precision loss (detectable, manageable)
2. **Real-axis poles** — Should not occur if η > 0; code warns if detected
3. **Higher-order Hamiltonians** — If H(k_z) has k_z³ or higher, polynomial degree increases
4. **Implementation complexity** — More mathematical machinery than straightforward FFT

## What Was Implemented

### `kubo/greens_residue.py`

Core module for residue-based computation:

```python
from kubo.greens_residue import compute_analytical_kernel

# Compute kernel (finds poles + residues)
kernel = compute_analytical_kernel(
    omega=0.0, kx=0.0, ky=0.0,
    H=bulk_hamiltonian,
    physics=PhysicsConfig(eta=0.1),
    max_degree=2
)

# Evaluate at any z—no grid needed
G_at_5 = kernel.evaluate(z=5.0)
G_on_grid = kernel.evaluate(z_array)

# Inspect pole structure
print(f"Found {len(kernel.poles)} poles")
print(f"  Upper half-plane: {len(kernel.upper_poles)}")
print(f"  Lower half-plane: {len(kernel.lower_poles)}")
```

Key functions:
- `extract_hamiltonian_kz_coefficients()` — Fit H(k_z) = A₀ + A₁k_z + A₂k_z²
- `find_poles()` — Root-finding via `numpy.roots`
- `compute_residue_at_pole()` — Res[G, kᵢ] = adj(M(kᵢ)) / det'(M)|_{kᵢ}
- `AnalyticalKernel` — Dataclass with `.evaluate(z)` method

### `kubo/gluing_analytical.py`

Gluing for analytical kernels:

```python
from kubo.gluing_analytical import build_analytical_gluing, evaluate_glued_greens

# Build glued system
gluing = build_analytical_gluing(
    omega=0.0, kx=0.0, ky=0.0,
    H_L=left_hamiltonian,
    H_R=right_hamiltonian,
    H_int=interface_matrix,
    physics=physics,
    m_L=1.0, m_R=1.0
)

# Evaluate G(z, z') at any point
G = evaluate_glued_greens(gluing, z=1.0, zp=-2.0)
```

The gluing data stores exponential-sum representations of F(z) and F̄(z'), enabling future analytical z' integration.

### `tests/test_greens_residue.py`

Comprehensive test suite:
- Polynomial extraction accuracy
- Correct pole counts (4 for toy, 6 for orbitronic)
- No real-axis poles with finite η
- Conjugate-pair symmetry of poles
- Validation against direct numerical k-space integration
- Decay behavior at large |z|
- Continuity at z = 0

Run with:
```bash
pytest tests/test_greens_residue.py -v
```

## Future Work

The `integrate_zp_analytical()` function in `gluing_analytical.py` is a placeholder documenting the approach for analytical z' integration. The specific implementation depends on the Kubo formula structure:

For integrals of the form:
```
∫dz' Tr[A · G(z,z') · B · G(z',z)]
```

With G as a sum of exponentials, this becomes:
```
∫dz' Σᵢⱼ Tr[A·Rᵢ·B·Rⱼ] exp(i(kᵢ-kⱼ*)z') × (z-dependent terms)
```

The z' integral of exp(ikz') from -∞ to 0 (or 0 to ∞) yields 1/(ik) for appropriate half-plane poles—completely analytical.

## Files Changed

```
kubo/
├── __init__.py              # Updated imports
├── greens_residue.py        # NEW: Core residue computation
├── gluing_analytical.py     # NEW: Analytical gluing
tests/
├── test_greens_residue.py   # NEW: Test suite
```

## References

- Jordan's lemma: contour integration for Fourier-type integrals
- Residue theorem: ∮ f(z)dz = 2πi Σ Res[f, zᵢ]
- Companion matrix method: eigenvalues = polynomial roots
