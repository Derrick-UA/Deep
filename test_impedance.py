import pytest
import os
import numpy as np
from tests.test_transient_base import run_evaluation_test
from tests.assertions.standard_assertions import standard_assertions

# 使用 os.path.dirname 获取相对路径，保证测试可以跨目录执行
DATA_PATH = os.path.join(os.path.dirname(__file__), "VS", "rth.txt")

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

# 标准结构函数计算流程参数
test_cases_basic = [
    # {
    #     "name": "impedance_bayesian_test",
    #     "params": {
    #         "data": IMPEDANCE_DATA,
    #         "output_dir": "output/impedance_standard_test",
    #         "label": "impedance_bayesian_test",
    #         "input_mode": "impedance",     # 直接使用阻抗数据
    #         "is_heating": True,            # 已通过预处理转换为升温曲线
    #         "deconv_mode": "bayesian",     # 指定解卷积算法（必须）
    #         "bay_steps": 1000,             # 贝叶斯解卷积的迭代步数
    #         "calc_struc": True,            # 明确要求计算结构函数
    #         "struc_method": "sobhy",       # 结构函数转换算法（常用sobhy或lanczos）
    #     },
    # },

    {
        "name": "impedance_lasso_test",
        "params": {
            "data": IMPEDANCE_DATA,
            "output_dir": "output/impedance_standard_test",
            "label": "impedance_lasso_test",
            "input_mode": "impedance",     # 直接使用阻抗数据
            "is_heating": True,            # 已通过预处理转换为升温曲线
            "deconv_mode": "lasso",     # 指定解卷积算法（必须）
            "log_time_size": 75,       # 对数时间轴上的点数（适用于Lasso和Adaptive）
            "lasso_cv_folds": 5,             # Lasso交叉验证的折数
            "lasso_alpha": np.logspace(-3.85, -1, 10),  # Lasso正则化参数范围
            "lasso_selection":"cyclic",          # Lasso特征选择方式
            "lasso_precompute":True,
            "calc_struc": True,            # 明确要求计算结构函数
            "struc_method": "sobhy",       # 结构函数转换算法（常用sobhy或lanczos）
        },
    },


      {
        "name": "impedance_elastic_test",
        "params": {
            "data": IMPEDANCE_DATA,
            "output_dir": "output/impedance_standard_test",
            "label": "impedance_elastic_test",
            "input_mode": "impedance",     
            "is_heating": True,           
            "deconv_mode": "elastic_net",  
            "l1_ratio": 0.9, 
            "log_time_size": 75,       
            "lasso_cv_folds": 5,             # Lasso交叉验证的折数
            "lasso_alpha": np.logspace(-3.5, -1, 10),  # Lasso正则化参数范围
            "lasso_selection":"cyclic",          # Lasso特征选择方式
            "lasso_precompute":True,
            "calc_struc": True,            # 明确要求计算结构函数
            "struc_method": "sobhy",       # 结构函数转换算法（常用sobhy或lanczos）
        },
    },

     {
        "name": "impedance_adaptive_test",
        "params": {
            "data": IMPEDANCE_DATA,
            "output_dir": "output/impedance_standard_test",
            "label": "impedance_adaptive_test",
            "input_mode": "impedance",     
            "is_heating": True,            # 已通过预处理转换为升温曲线
            "deconv_mode": "adaptive",     # 指定解卷积算法（必须）
            "bay_steps": 10,             # 贝叶斯解卷积的迭代步数
            "log_time_size": 75,             # 对数时间轴上的点数（适用于Lasso和Adaptive）
            "lasso_cv_folds": 5,             # Lasso交叉验证的折数
            "lasso_alpha": np.logspace(-5, -1, 10),  # Lasso正则化参数范围
            "lasso_selection":"cyclic",          # Lasso特征选择方式
            "lasso_precompute":True,
            "calc_struc": True,            
            "struc_method": "sobhy",       
        },
    },

]

@pytest.mark.parametrize(
    "case",
    test_cases_basic,
    ids=lambda case: case["name"],
)
def test_standard_module(case):
    """Run standard_module for structure function extraction."""
    # 运行评估模块，它会自动加载 rth.txt，执行解卷积，然后生成结构函数并保存结果
    run_evaluation_test(
        case["name"],
        case["params"],
        evaluation_module="standard_module",
        additional_assertions=standard_assertions,
    )
