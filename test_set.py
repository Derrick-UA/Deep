import numpy as np
import os
import pytest
from tests.test_transient_base import run_evaluation_test
from tests.assertions.standard_set_assertions import standard_set_assertions
from tests.assertions.comparison_assertions import comparison_assertions
# 使用 os.path.dirname 获取相对路径，保证测试可以跨目录执行
DATA_PATH = os.path.join(os.path.dirname(__file__), "VS", "rth_fit.txt")
def load_and_process_impedance_data(filepath):
    """Load impedance data and convert time to seconds. Also converts cooling curve to heating curve."""
    # Data columns: Time (us) | impedance (k/w)
    data = np.genfromtxt(filepath, skip_header=1)
    
    # Convert Time from microseconds (us) to seconds (s)
    data[:, 0] = data[:, 0] * 1e-6
    
    # The given data is a cooling curve (decreases over time).
    # PyRth's standard modules expect a heating impedance curve (starts at 0 and increases).
    # Z_heat(t) = Z_cool(0) - Z_cool(t)
    z_cool_0 = data[0, 1]
    data[:, 1] = z_cool_0 - data[:, 1]
    
    return data

IMPEDANCE_DATA = load_and_process_impedance_data(DATA_PATH)

test_cases_set = [
    {
        "name": "bayesian_evaluation_set_bay_step",
        "params": {
            "data": IMPEDANCE_DATA,
            "output_dir": "output/set_test",
            "label": "bayesian_evaluation_set_bay_step",
            "input_mode": "impedance",
            "deconv_mode": "bayesian",
            "struc_method": "sobhy",
            "log_time_size": 250,
            "repetitions": 100,
            "bay_steps": [50,100, 500,1000, 5000,10000],
            "iterable_keywords": ["bay_steps"],
            "evaluation_type": "bootstrap_standard",
            "lower_fit_limit": [5e-4, 5.5e-4, 6e-4],
            "extrapolation": True,
            "upper_fit_limit": 1e-3,
            
        },
    }
    # {
    #     "name": "bootstrap_evaluation_set_from_data",
    #    "params": {
    #          "data": IMPEDANCE_DATA,
    #         "output_dir": "output/log_time_test",
    #         "label": "bootstrap_evaluation_set_from_data",
    #         "repetitions": 10,
    #         "deconv_mode": "bayesian",
    #         "iterable_keywords": ["log_time_size"],
    #         "log_time_size": [75,100,250,500],
    #         "bay_steps": 1000,
    #         "evaluation_type": "bootstrap_standard",
    #         "bootstrap_mode": "from_data",
    #         "input_mode": "impedance",
    #         # "calib": MOSFET_CALIB_DATA,
    #         "lower_fit_limit": 5e-4,
    #         "upper_fit_limit": 1e-3,
    #     },
    # },
   
]


@pytest.mark.parametrize(
    "case",
    test_cases_set,
    ids=lambda case: case["name"],
)
def test_standard_module_set(case):
    """Run standard_module_set for each parameter set."""
    run_evaluation_test(
        case["name"],
        case["params"],
        evaluation_module="standard_module_set",
        # evaluation_module="comparison_module",
        additional_assertions=standard_set_assertions,
        # additional_module="comparison_assertions",
    )