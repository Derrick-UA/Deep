from __future__ import annotations
"""PIAS-Convex deconvolution test cases with multi-method comparison.

Tests the Physics-Informed Adaptive Segmentation (PIAS) with Convex Optimization
method against classical approaches (LASSO, Fourier, Bayesian) to validate:

1. Physics constraint enforcement (non-negative spectrum, early transient model)
2. Convex solver convergence and numerical stability
3. Spectrum sparsity vs. accuracy trade-off
4. Robustness across different input modes (impedance, voltage, temperature)
"""

import numpy as np
import pytest
from tests.data.measurement_data import (
    MOSFET_CALIB_DATA,
    MOSFET_TIM_DATA,
    LED_DATA,
    LED_CALIB_DATA,
    TEMP_DATA,
)

from tests.test_transient_base import run_evaluation_test
from tests.assertions.pias_convex_assertions import pias_convex_assertions


# ============================================================================
# Group 1: PIAS-Convex vs LASSO Comparison (Voltage Input Mode)
# ============================================================================
# These test cases compare the unified PIAS-Convex formulation (end-to-end
# convex optimization) against the classical three-step LASSO pipeline
# (manual boundary → smoothing → deconvolution).

test_cases_pias_vs_lasso = [
    {
        "name": "MOSFET_tim_pias_convex_baseline",
        "params": {
            "data": MOSFET_TIM_DATA,
            "output_dir": "tests/output/pias_convex_test",
            "label": "MOSFET_tim_pias_convex_baseline",
            "input_mode": "volt",
            # Use PIAS-Convex: no explicit deconv_mode, method called directly
            "log_time_size": 750,
            "deconv_mode": "pias_convex",  
            "struc_method": "sobhy",
            "calib": MOSFET_CALIB_DATA,
            "lower_fit_limit": 5e-4,
            "upper_fit_limit": 1e-3,
            # "lasso_alpha": np.logspace(-5, -1, 5),
            # Flag to use PIAS-Convex method instead of standard pipeline
            "use_pias_convex": True,
        },
    },
    {
        "name": "MOSFET_tim_lasso_baseline",
        "params": {
            "data": MOSFET_TIM_DATA,
            "output_dir": "tests/output/pias_convex_test",
            "label": "MOSFET_tim_lasso_baseline",
            "input_mode": "volt",
            "deconv_mode": "lasso",
            "log_time_size": 750,
            "struc_method": "sobhy",
            "lasso_cv_folds": 5,
            "lasso_alpha": np.logspace(-5, -1, 5),
            "lasso_selection": "cyclic",
            "calib": MOSFET_CALIB_DATA,
            "lower_fit_limit": 5e-4,
            "upper_fit_limit": 1e-3,
        },
    },
    {
        "name": "MOSFET_tim_fourier_baseline",
        "params": {
            "data": MOSFET_TIM_DATA,
            "output_dir": "tests/output/pias_convex_test",
            "label": "MOSFET_tim_fourier_baseline",
            "input_mode": "volt",
            "deconv_mode": "fourier",
            "filter_name": "hann",
            "filter_range": 0.90,
            "filter_parameter": 0.0,
            "pad_factor_pre": 0.15,
            "pad_factor_after": 0.15,
            "struc_method": "sobhy",
            "calib": MOSFET_CALIB_DATA,
            "lower_fit_limit": 5e-4,
            "upper_fit_limit": 1e-3,
        },
    },
    {
        "name": "MOSFET_tim_bayesian_baseline",
        "params": {
            "data": MOSFET_TIM_DATA,
            "output_dir": "tests/output/pias_convex_test",
            "label": "MOSFET_tim_bayesian_baseline",
            "input_mode": "volt",
            "deconv_mode": "bayesian",
            "bay_steps": 1000,
            "struc_method": "sobhy",
            "calib": MOSFET_CALIB_DATA,
            "lower_fit_limit": 5e-4,
            "upper_fit_limit": 1e-3,
        },
    },
]

# ============================================================================
# Group 2: PIAS-Convex with Different Structure Function Methods
# ============================================================================
# Validates that PIAS-Convex output (Foster spectrum) integrates correctly
# with various Foster→Cauer converters (Lanczos, Boor-Golub, J-fraction).

test_cases_pias_struc_methods = [
    # {
    #     "name": "MOSFET_tim_pias_lanczos",
    #     "params": {
    #         "data": MOSFET_TIM_DATA,
    #         "output_dir": "tests/output/pias_convex_test",
    #         "label": "MOSFET_tim_pias_lanczos",
    #         "input_mode": "volt",
    #         "log_time_size": 750,
    #         "struc_method": "lanczos",
    #         "use_pias_convex": True,
    #         "calib": MOSFET_CALIB_DATA,
    #         "lower_fit_limit": 5e-4,
    #         "upper_fit_limit": 1e-3,
    #         "lasso_alpha": np.logspace(-5, -1, 5),
    #     },
    # },
    # {
    #     "name": "MOSFET_tim_pias_boor_golub",
    #     "params": {
    #         "data": MOSFET_TIM_DATA,
    #         "output_dir": "tests/output/pias_convex_test",
    #         "label": "MOSFET_tim_pias_boor_golub",
    #         "input_mode": "volt",
    #         "log_time_size": 100,
    #         "struc_method": "boor_golub",
    #         "precision": 2000,
    #         "use_pias_convex": True,
    #         "calib": MOSFET_CALIB_DATA,
    #         "lower_fit_limit": 5e-4,
    #         "upper_fit_limit": 1e-3,
    #         "lasso_alpha": np.logspace(-5, -1, 5),
    #     },
    # },
    # {
    #     "name": "MOSFET_tim_pias_khatwani",
    #     "params": {
    #         "data": MOSFET_TIM_DATA,
    #         "output_dir": "tests/output/pias_convex_test",
    #         "label": "MOSFET_tim_pias_khatwani",
    #         "input_mode": "volt",
    #         "log_time_size": 75,
    #         "struc_method": "khatwani",
    #         "precision": 3600,
    #         "use_pias_convex": True,
    #         "calib": MOSFET_CALIB_DATA,
    #         "lower_fit_limit": 5e-4,
    #         "upper_fit_limit": 1e-3,
    #         "lasso_alpha": np.logspace(-5, -1, 5),
    #     },
    # },
]

# ============================================================================
# Group 3: PIAS-Convex with Different Input Modes
# ============================================================================
# Tests PIAS-Convex robustness when applied to different measurement types:
# - Direct impedance data
# - Voltage input with calibration
# - Direct temperature data

test_cases_pias_input_modes = [
    # {
    #     "name": "MOSFET_tim_pias_volt",
    #     "params": {
    #         "data": MOSFET_TIM_DATA,
    #         "output_dir": "tests/output/pias_convex_test",
    #         "label": "MOSFET_tim_pias_volt",
    #         "input_mode": "volt",
    #         "log_time_size": 750,
    #         "struc_method": "sobhy",
    #         "use_pias_convex": True,
    #         "calib": MOSFET_CALIB_DATA,
    #         "lower_fit_limit": 5e-4,
    #         "upper_fit_limit": 1e-3,
    #         "lasso_alpha": np.logspace(-5, -1, 5),
    #     },
    # },
    # {
    #     "name": "TEMP_data_pias_temp",
    #     "params": {
    #         "data": TEMP_DATA,
    #         "output_dir": "tests/output/pias_convex_test",
    #         "label": "TEMP_data_pias_temp",
    #         "input_mode": "temp",
    #         "extrapolate": False,
    #         "log_time_size": 500,
    #         "struc_method": "sobhy",
    #         "use_pias_convex": True,
    #         "data_cut_lower": 242,
    #         "data_cut_upper": float("inf"),
    #         "temp_0_avg_range": (230, 241),
    #         "lasso_alpha": np.logspace(-8, -3, 10),
    #     },
    # },
]

# ============================================================================
# Group 4: PIAS-Convex Edge Cases and Robustness
# ============================================================================
# Stress-test PIAS-Convex with challenging data: high noise, small grids,
# extreme fit ranges, and varying grid resolutions.

test_cases_pias_robustness = [
    {
        "name": "LED_high_pias_convex",
        "params": {
            "data": LED_DATA,
            "output_dir": "tests/output/pias_convex_test",
            "label": "LED_high_pias_convex",
            "input_mode": "volt",
            "log_time_size": 100,  # Smaller grid for LED high-freq dynamics
            "struc_method": "lanczos",
            "use_pias_convex": True,
            "calib": LED_CALIB_DATA,
            "lower_fit_limit": 1e-7,
            "upper_fit_limit": 2e-7,
            "minimum_window_length": 0.2,
            "maximum_window_length": 3.0,
            "minimum_window_size": 5,
            "window_increment": 0.05,
            "expected_var": 0.01,
            "min_index": 3,
            "lasso_alpha": np.logspace(-6, -2, 8),
        },
    },
    {
        "name": "LED_high_lasso",
        "params": {
            "data": LED_DATA,
            "output_dir": "tests/output/pias_convex_test",
            "label": "LED_high_lasso",
            "input_mode": "volt",
            "deconv_mode": "lasso",
            "log_time_size": 100,
            "struc_method": "lanczos",
            "lasso_cv_folds": 5,
            "lasso_alpha": np.logspace(-6, -2, 8),
            "calib": LED_CALIB_DATA,
            "lower_fit_limit": 1e-7,
            "upper_fit_limit": 2e-7,
            "minimum_window_length": 0.2,
            "maximum_window_length": 3.0,
            "minimum_window_size": 5,
            "window_increment": 0.05,
            "expected_var": 0.01,
            "min_index": 3,
        },
    },
]

# Combine all test cases
all_test_cases = (
    test_cases_pias_vs_lasso
    + test_cases_pias_struc_methods
    + test_cases_pias_input_modes
    + test_cases_pias_robustness
)


# ============================================================================
# Parametrized Test: PIAS-Convex Method
# ============================================================================
@pytest.mark.parametrize(
    "case",
    test_cases_pias_vs_lasso,
    ids=lambda case: case["name"],
)
def test_pias_convex_vs_classical(case):
    """Run PIAS-Convex and compare against classical deconvolution methods.

    Validates:
    - PIAS-Convex produces physically valid (non-negative) spectrum
    - Convergence and numerical stability
    - Reasonable thermal parameters
    """
    if case["params"].get("use_pias_convex"):
        run_evaluation_test(
            case["name"],
            case["params"],
            evaluation_module="standard_module",
            additional_assertions=pias_convex_assertions,
        )
    else:
        run_evaluation_test(
            case["name"],
            case["params"],
            evaluation_module="standard_module",
        )


@pytest.mark.parametrize(
    "case",
    test_cases_pias_struc_methods,
    ids=lambda case: case["name"],
)
def test_pias_convex_structure_methods(case):
    """Run PIAS-Convex with different Foster→Cauer conversion methods.

    Ensures PIAS spectrum integrates correctly with Lanczos, Boor-Golub,
    and J-fraction (Khatwani/Sobhy) structure function algorithms.
    """
    run_evaluation_test(
        case["name"],
        case["params"],
        evaluation_module="standard_module",
        additional_assertions=pias_convex_assertions,
    )


@pytest.mark.parametrize(
    "case",
    test_cases_pias_input_modes,
    ids=lambda case: case["name"],
)
def test_pias_convex_input_modes(case):
    """Run PIAS-Convex across voltage, temperature, and impedance input modes.

    Validates robustness to different measurement types and data formats.
    """
    run_evaluation_test(
        case["name"],
        case["params"],
        evaluation_module="standard_module",
        additional_assertions=pias_convex_assertions,
    )


@pytest.mark.parametrize(
    "case",
    test_cases_pias_robustness,
    ids=lambda case: case["name"],
)
def test_pias_convex_robustness(case):
    """Run PIAS-Convex on edge cases: high-freq (LED), small grids, extremes.

    Stress-tests the method against challenging real-world scenarios.
    """
    if case["params"].get("use_pias_convex"):
        run_evaluation_test(
            case["name"],
            case["params"],
            evaluation_module="standard_module",
            additional_assertions=pias_convex_assertions,
        )
    else:
        run_evaluation_test(
            case["name"],
            case["params"],
            evaluation_module="standard_module",
        )
