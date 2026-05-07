"""standard module 对比不同去卷积模式的效果."""
import numpy as np
import os
import pytest
from tests.test_transient_base import run_evaluation_test
from tests.assertions.standard_set_assertions import standard_set_assertions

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
        # {
        # "name": "evaluation_deconv_mode",
        # "params": {
        #     "data": IMPEDANCE_DATA,
        #     "output_dir": "output/set_test",
        #     "label": "deconv_mode",
        #     "input_mode": "impedance",
        #     "struc_method": "sobhy",
        #     "calc_struc": True,
        #     "is_heating": True,
        #     "iterable_keywords": ["deconv_mode"]
        #     {"deconv_mode":"bayesian",
        #      "bay_steps": 1000,
        #      "log_time_size": 250, },
        #     {"deconv_mode": "lasso",
        #     "log_time_size": 75,
        #     "lasso_cv_folds": 5,  
        #     "lasso_alpha": np.logspace(-4, -1, 10),
        #     "lasso_selection": "cyclic",
        #     "lasso_precompute": True, },
        #     {  "deconv_mode": "adaptive",
        #      "bay_steps": 10,
        #      "log_time_size": 75,
        #     "lasso_cv_folds": 5,
        #     "lasso_alpha": np.logspace(-4, -1, 10),
        #     "lasso_selection": "cyclic",
        #     "lasso_precompute": True,}, 
        #   },
        # },
# {
#         "name": "deconv_fourier",
#         "params": {
#             "data": IMPEDANCE_DATA,
#             "output_dir": "output/comparison_deconv/fourier",
#             "label": "deconv_fourier",
#             "input_mode": "impedance",
#             "deconv_mode": "fourier",
#             "iterable_keywords": ["deconv_mode"],
#             "struc_method": "sobhy",
#             "evaluation_type": "standard",
            
#             "repetitions": 2000,
#             "filter_name": "hann",
#             "filter_range": 0.5,
#             "filter_parameter": 0.0,
#             "pad_factor_pre": 0.15,
#             "pad_factor_after": 0.15,
#         },
#     },

    # {
    #     "name": "deconv_bayesian",
    #     "params": {
    #         "data": IMPEDANCE_DATA,
    #         "output_dir": "output/comparison_deconv/bayesian",
    #         "label": "deconv_bayesian",
    #         "input_mode": "impedance",
    #         "deconv_mode": ["bayesian"],
    #         "iterable_keywords": ["deconv_mode"],
    #         "struc_method": "sobhy",
    #         "evaluation_type": "bootstrap_standard",
    #         "calc_struc": True,
    #         "is_heating": True,
    #         "repetitions": 2000,
    #         "bay_steps": 1000,
    #         "log_time_size": 250,
    #     },
    # },

    # {
    #     "name": "deconv_lasso",
    #     "params": {
    #         "data": IMPEDANCE_DATA,
    #         "output_dir": "output/comparison_deconv/lasso",
    #         "label": "deconv_lasso",
    #         "input_mode": "impedance",
    #         "deconv_mode": ["lasso"],
    #         "iterable_keywords": ["deconv_mode"],
    #         "struc_method": "sobhy",
    #         "evaluation_type": "bootstrap_standard",
    #         "calc_struc": True,
    #         "is_heating": True,
    #         "repetitions": 2000,
    #         "log_time_size": 75,
    #         "lasso_cv_folds": 5,
    #         "lasso_alpha": np.logspace(-4, -1, 10),
    #         "lasso_selection": "cyclic",
    #         "lasso_precompute": True,
    #     },
    # },
    
    {
        "name": "deconv_elastic",
        "params": {
            "data": IMPEDANCE_DATA,
            "output_dir": "output/comparison_deconv/elastic",
            "label": "deconv_elastic",
            "input_mode": "impedance",
            "deconv_mode": ["elastic_net"],
            "iterable_keywords": ["deconv_mode"],
            "struc_method": "sobhy",
            "evaluation_type": "bootstrap_standard",
            "calc_struc": True,
            "is_heating": True,
            "l1_ratio": [0.1,1.0,0.1],
            "repetitions": 2000,
            "log_time_size": 75,
            "lasso_cv_folds": 5,
            "lasso_alpha": np.logspace(-4, -1, 10),
            "lasso_selection": "cyclic",
            "lasso_precompute": True,
        },
    },
    
    
    # {
    #     "name": "deconv_adaptive",
    #     "params": {
    #         "data": IMPEDANCE_DATA,
    #         "output_dir": "output/comparison_deconv/adaptive",
    #         "label": "deconv_adaptive",
    #         "input_mode": "impedance",
    #         "deconv_mode": ["adaptive"],
    #         "iterable_keywords": ["deconv_mode"],
    #         "struc_method": "sobhy",
    #         "evaluation_type": "bootstrap_standard",
    #         "calc_struc": True,
    #         "is_heating": True,
    #         "repetitions":2000,
    #         "log_time_size":75,
    #         "bay_steps": 10,
    #         "lasso_cv_folds": 5,
    #         "lasso_alpha": np.logspace(-5, -3, 10),
    #         "lasso_selection": "cyclic",
    #         "lasso_precompute": True,
    #         # "warm_start": True,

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
        additional_assertions=standard_set_assertions,
    )