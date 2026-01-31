from __future__ import annotations

"""
kubo: Numerical Kubo observable computation.

Main modules:
- config: configs and dataclasses
- grids: k, z, omega grids
- greens: Green's-function kernels and FFT to real space
- greens_residue: Analytical Green's functions via residue theorem (no FFT)
- gluing: interface / bilayer gluing (FFT-based)
- gluing_analytical: interface gluing for analytical kernels
- functional_trace: assembling trace and integrals over k_parallel and z
- streda: break down in sigma_I^A and sigma_II^A etc.
- integrate: numerical integration helpers
- io: saving / loading results
- logging_utils: logging helpers
- models: concrete Hamiltonians (toy, orbitronic, ...) and operators (velocity, angular momentum current, ...)
"""

from . import (  # noqa: F401
    config,
    grids,
    greens,
    greens_residue,
    gluing,
    gluing_analytical,
    streda,
    integrate,
    io,
    logging_utils,
    models,
)

from .config import GridConfig, PhysicsConfig, ModelConfig, KuboConfig  # noqa: F401

__all__ = [
    "config",
    "grids",
    "greens",
    "greens_residue",
    "gluing",
    "gluing_analytical",
    "streda",
    "integrate",
    "io",
    "logging_utils",
    "models",
    "GridConfig",
    "PhysicsConfig",
    "ModelConfig",
    "KuboConfig",
]
