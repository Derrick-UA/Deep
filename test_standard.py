from __future__ import annotations
"""Standard module parameterized cases."""

import numpy as np
import pytest
from tests.data.measurement_data import (
    MOSFET_CALIB_DATA,
    MOSFET_DRY_DATA,
    LED_DATA,
    LED_CALIB_DATA,
    MOSFET_TIM_DATA,
    TEMP_DATA,
)

from tests.test_transient_base import run_evaluation_test
from tests.assertions.standard_assertions import standard_assertions

test_cases_basic = [
    {   
       "name": "MOSFET_fft",
       "params": { 
            "output_dir": "output/standard_test",
            "data": MOSFET_TIM_DATA,
           "label": "MOSFET_fft",
            "deconv_mode": "fourier",
            "input_mode": "volt",
            "filter_name": "hann",
            "filter_range": 0.90,
            "filter_parameter": 0.0,
            "pad_factor_pre": 0.15,
            "pad_factor_after": 0.15,
            "calib": MOSFET_CALIB_DATA,
            "lower_fit_limit": 5e-4,
            "upper_fit_limit": 1e-3,
        },
    },
    
    # {
    #     "name": "MOSFET_elastic",
    #     "params": {
    #         "data": MOSFET_TIM_DATA,
    #         "output_dir": "output/standard_test",
    #         "label": "MOSFET_elastic",
    #         "input_mode": "volt",
    #         "deconv_mode": "elastic_net",
    #         "l1_ratio":0.9,
    #         "log_time_size": 750,
    #         "lasso_cv_folds": 5,
    #         "lasso_alpha": np.logspace(-5, -1, 5),
    #         "struc_method": "sobhy",
    #         "lasso_selection": "cyclic",
    #         "calib": MOSFET_CALIB_DATA,
    #         "lower_fit_limit": 5e-4,
    #         "upper_fit_limit": 1e-3,
    #     },
    # },

    #  {
    #     "name": "MOSFET_lasso",
    #     "params": {
    #         "data": MOSFET_TIM_DATA,
    #         "output_dir": "output/standard_test",
    #         "label": "MOSFET_lasso",
    #         "input_mode": "volt",
    #         "deconv_mode": "lasso",
    #         "log_time_size": 750,
    #         "lasso_cv_folds": 5,
    #         "lasso_alpha": np.logspace(-5, -1, 5),
    #         "struc_method": "sobhy",
    #         "lasso_selection": "cyclic",
    #         "calib": MOSFET_CALIB_DATA,
    #         "lower_fit_limit": 5e-4,
    #         "upper_fit_limit": 1e-3,
    #     },
    # },

    #  {
    #     "name": "MOSFET_bayesian",
    #     "params": {
    #         "data": MOSFET_TIM_DATA,
    #         "output_dir": "output/standard_test",
    #         "label": "MOSFET_bayesian",
    #         "input_mode": "volt",
    #         "deconv_mode": "bayesian",
    #         "bay_steps": 10000,
    #         "struc_method": "sobhy",
    #         "lasso_selection": "cyclic",
    #         "calib": MOSFET_CALIB_DATA,
    #         "lower_fit_limit": 5e-4,
    #         "upper_fit_limit": 1e-3,
    #     },
    # },



    # {
    #     "name": "MOSFET_adaptive",
    #     "params": {
    #         "data": MOSFET_TIM_DATA,
    #         "output_dir": "output/standard_test",
    #         "label": "MOSFET_adaptive",
    #         "input_mode": "volt",
    #         "deconv_mode": "adaptive",
    #         "log_time_size": 75,
    #         "bay_steps": 10,
    #         "struc_method": "sobhy",
    #         "lasso_cv_folds": 5,
    #         "lasso_alpha": np.logspace(-8, -3, 10),
    #         "lasso_selection": "cyclic",
    #         "calib": MOSFET_CALIB_DATA,
    #         "lower_fit_limit": 5e-4,
    #         "upper_fit_limit": 1e-3,
    #     },
    # },


]
@pytest.mark.parametrize(
    "case",
    test_cases_basic,
    ids=lambda case: case["name"],
)
def test_standard_module(case):
    """Run standard_module for each parameter set."""
    run_evaluation_test(
        case["name"],
        case["params"],
        evaluation_module="standard_module",
        additional_assertions=standard_assertions,
    )
