"""Comparison module elastic/lasso/bayesian."""""

import numpy as np
import pytest
# from tests.data.measurement_data import (
#     MOSFET_CALIB_DATA,
#     MOSFET_DRY_DATA,
#     LED_DATA,
#     LED_CALIB_DATA,
#     MOSFET_TIM_DATA,
#     TEMP_DATA,
# )
from tests.test_transient_base import run_evaluation_test
from tests.assertions.comparison_assertions import comparison_assertions

test_cases_comparison = [
         {
        "name": "MOSFET_bayesian",
        "params": {
            # "data": MOSFET_TIM_DATA,
            "output_dir": "output/comparsion_improve",
            "label": "MOSFET_bayesian",
            "deconv_mode": ["bayesian"],
            "iterable_keywords": ["deconv_mode"],
            "bay_steps": 1000,
            "struc_method": "sobhy",
            "evaluation_type": "standard",
            "lower_fit_limit": 5e-4,
            "upper_fit_limit": 1e-3,
            "theo_inverse_specs": {
            "theo_time": [3e-7, 200],
            "theo_time_size": 10000,
            "theo_delta": 0.5 * (2 * np.pi / 360),
            "theo_resistances": [10, 10, 10, 10, 10],
            "theo_capacitances": [1e-4, 1e-1, 1e-4, 1e-3, 1e0],
            "theo_resistances": [10, 10, 10, 10, 10],
            }
        },
    },

    {
        "name": "MOSFET_lasso",
        "params": {
            # "data": MOSFET_TIM_DATA,
            "output_dir": "output/comparsion_improve",
            "label": "MOSFET_lasso",
            # "input_mode": "volt",
            "deconv_mode": ["lasso"],
            "iterable_keywords": ["deconv_mode"],
            # "l1_ratio": 0.5,
            "log_time_size": 750,
            "lasso_cv_folds": 5,
            "lasso_alpha": np.logspace(-5, -1, 5),
            "struc_method": "sobhy",
            "lower_fit_limit": 5e-4,
            "upper_fit_limit": 1e-3,
            "lasso_selection": "cyclic",
            # "calib": MOSFET_CALIB_DATA,
            "evaluation_type": "standard",
            "theo_inverse_specs": {
            "theo_time": [3e-7, 200],
            "theo_time_size": 10000,
            "theo_delta": 0.5 * (2 * np.pi / 360),
            "theo_resistances": [10, 10, 10, 10, 10],
            "theo_capacitances": [1e-4, 1e-1, 1e-4, 1e-3, 1e0],
            }
       },
    },

     {
        "name": "MOSFET_elastic",
        "params": {
            # "data": MOSFET_TIM_DATA,
            "output_dir": "output/comparsion_improve",
            "label": "MOSFET_elastic",
            # "input_mode": "volt",
            "deconv_mode": ["lasso"],
            "iterable_keywords": ["deconv_mode"],
            "l1_ratio": 0.5,
            "log_time_size": 750,
            "lasso_cv_folds": 5,
            "lasso_alpha": np.logspace(-5, -1, 5),
            "struc_method": "sobhy",
            "lower_fit_limit": 5e-4,
            "upper_fit_limit": 1e-3,
            "lasso_selection": "cyclic",
            "evaluation_type": "standard",
            # "calib": MOSFET_CALIB_DATA,
            "theo_inverse_specs": {
            "theo_time": [3e-7, 200],
            "theo_time_size": 10000,
            "theo_delta": 0.5 * (2 * np.pi / 360),
            "theo_resistances": [10, 10, 10, 10, 10],
            "theo_capacitances": [1e-4, 1e-1, 1e-4, 1e-3, 1e0],
            },
       },
    },
]
@pytest.mark.parametrize(
    "case",
    test_cases_comparison,
    ids=lambda case: case["name"],
)
def test_comparison_module(case):
    """Run comparison_module for each parameter set."""
    run_evaluation_test(
        case["name"],
        case["params"],
        evaluation_module="comparison_module",
        additional_assertions=comparison_assertions,
    )