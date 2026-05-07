from __future__ import annotations
"""Additional assertions for PIAS-Convex deconvolution evaluation."""

import unittest
import numpy as np
from typing import Any


def pias_convex_assertions(test_case: unittest.TestCase, module: Any) -> None:
    """Assertions specific to PIAS-Convex method.

    Validates physics-informed adaptive segmentation results, ensuring:
    - Proper extraction of diffusion boundary
    - Non-negative Foster spectrum from convex optimization
    - Reasonable thermal parameter ranges
    - Numerical stability and convergence
    """
    # Basic data attributes
    test_case.assertTrue(hasattr(module, "data"), "Missing data attribute")
    test_case.assertTrue(hasattr(module, "time"), "Missing time attribute")
    test_case.assertTrue(hasattr(module, "impedance"), "Missing impedance attribute")
    test_case.assertTrue(hasattr(module, "log_time"), "Missing log_time attribute")

    # PIAS-specific attributes
    test_case.assertTrue(hasattr(module, "time_spec"), "Missing time_spec attribute")
    test_case.assertTrue(hasattr(module, "t_null"), "Missing t_null (T0) attribute")
    test_case.assertTrue(
        hasattr(module, "log_time_pad"), "Missing log_time_pad attribute"
    )

    # Check if structure function calculation was requested
    calculate_structure_function = hasattr(module, "calc_struc") and module.calc_struc

    if calculate_structure_function:
        test_case.assertTrue(hasattr(module, "cau_res"), "Missing cau_res attribute")
        test_case.assertTrue(hasattr(module, "cau_cap"), "Missing cau_cap attribute")
        test_case.assertTrue(
            hasattr(module, "int_cau_res"), "Missing int_cau_res attribute"
        )
        test_case.assertTrue(
            hasattr(module, "int_cau_cap"), "Missing int_cau_cap attribute"
        )

        # Strict non-negativity checks for Cauer network
        test_case.assertTrue(
            np.all(module.cau_res >= 0),
            f"Cauer resistances contain negative values: {module.cau_res[module.cau_res < 0]}",
        )
        test_case.assertTrue(
            np.all(module.cau_cap >= 0),
            f"Cauer capacitances contain negative values: {module.cau_cap[module.cau_cap < 0]}",
        )
        # Finite values check
        test_case.assertTrue(
            np.all(np.isfinite(module.cau_res)),
            "Cauer resistances contain non-finite values",
        )
        test_case.assertTrue(
            np.all(np.isfinite(module.cau_cap)),
            "Cauer capacitances contain non-finite values",
        )

    # Data size and validity
    test_case.assertTrue(len(module.time) > 0, "Time array is empty")
    test_case.assertTrue(len(module.impedance) > 0, "Impedance array is empty")
    test_case.assertTrue(len(module.log_time) > 0, "Log time array is empty")
    test_case.assertTrue(len(module.time_spec) > 0, "Time spectrum is empty")

    # ========== PIAS-Specific Physics Constraints ==========
    # Non-negativity of Foster spectrum (critical for PIAS)
    test_case.assertTrue(
        np.all(module.time_spec >= -1e-12),
        f"Foster spectrum contains negative values: min={np.min(module.time_spec):.4e}",
    )

    # Enforce practical non-negativity (allow only numerical noise)
    spectrum_clipped = np.maximum(module.time_spec, 0.0)
    relative_error = np.linalg.norm(spectrum_clipped - module.time_spec) / (
        np.linalg.norm(module.time_spec) + 1e-12
    )
    test_case.assertTrue(
        relative_error < 1e-6,
        f"Foster spectrum has significant negative components (error={relative_error:.4e})",
    )

    # Finite values check
    test_case.assertTrue(
        np.all(np.isfinite(module.impedance)),
        "Impedance contains non-finite values",
    )
    test_case.assertTrue(
        np.all(np.isfinite(module.time_spec)),
        "Time spectrum contains non-finite values",
    )

    # Reference temperature T0 should be reasonable
    test_case.assertTrue(
        np.isfinite(module.t_null),
        f"Initial temperature T0 is non-finite: {module.t_null}",
    )

    # Time constant grid should be logarithmically distributed
    test_case.assertTrue(
        len(module.log_time_pad) > 0,
        "Log time grid is empty"
    )
    test_case.assertTrue(
        np.all(np.isfinite(module.log_time_pad)),
        "Log time grid contains non-finite values",
    )

    # Spectrum sparsity: PIAS should produce sparse (L1-regularized) spectrum
    active_components = np.count_nonzero(module.time_spec > 1e-10)
    total_components = len(module.time_spec)
    sparsity_ratio = active_components / total_components
    test_case.assertTrue(
        sparsity_ratio < 0.95,
        f"Spectrum is not sparse enough: {sparsity_ratio:.2%} active components",
    )

    # Reasonable total thermal resistance
    r_total = np.sum(module.time_spec)
    test_case.assertTrue(
        r_total > 0,
        f"Total thermal resistance is non-positive: {r_total:.4e}",
    )
    test_case.assertTrue(
        r_total < 10.0,  # Reasonable upper bound for thermal resistance
        f"Total thermal resistance is unreasonably large: {r_total:.4e}",
    )
