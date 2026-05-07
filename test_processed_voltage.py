import numpy as np
import pytest
from tests.test_transient_base import run_evaluation_test
from tests.assertions.standard_assertions import standard_assertions

# 加载电压数据
def load_voltage_data(filepath: str) -> np.ndarray:
    """从文件加载电压vs时间数据"""
    # 读取数据，跳过第一行标题
    with open(filepath, 'r') as f:
        lines = f.readlines()[1:]  # 跳过标题行
        
    # 解析数据
    data_list = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 2:
            time_val = float(parts[0])  # 时间
            voltage_val = float(parts[1])  # 电压
            data_list.append([time_val, voltage_val])
    
    data_array = np.array(data_list)
    
    # 将电压转换为相对于稳态值的变化量
    # 取最后几个点的平均值作为稳态值
    steady_state_voltage = np.mean(data_array[-50:, 1])  # 最后50个点的平均值
    voltage_changes = data_array[:, 1] - steady_state_voltage  # 计算变化量
    
    # 修正：电压数据需要除以10以匹配实际范围（从0.569V->0.0569V）
    voltage_changes = voltage_changes / 10.0
    
    # 返回时间列和电压变化量列
    processed_data = np.column_stack((data_array[:, 0], voltage_changes))
    
    return processed_data

# 加载电压数据
voltage_data = load_voltage_data(r"D:\PyRth-1.3.0\VS\processed_voltage_scientific.txt")

calib_data = np.array([
    [25.0, 2.6133],
    [35.0, 2.5917],
    [45.0, 2.5701],
    [55.0, 2.5485],
    [65.0, 2.5269],
])

test_cases_basic = [
    {
        "name": "MOSFET_fft",
        "params": {
            "data": voltage_data,  # 直接使用加载的数据数组
            "output_dir": "output/volt_standard_test",
            "label": "MOSFET_fft",
            "input_mode": "volt",
            "deconv_mode": "fourier",
            "filter_name": "hann",
            "filter_parameter": 0.0,
            "filter_range": 0.8,
            "log_time_size": 250,
            "struc_method": "sobhy",    
            "calib": calib_data,
            "lower_fit_limit": 5e-4,
            "upper_fit_limit": 1e-3,
            "is_heating": True,
            "power_step": 97.19,
            "power_scale_factor": 1.0,
        },
    },

    {
        "name": "MOSFET_bayesian",
        "params": {
            "data": voltage_data,  # 直接使用加载的数据数组
            "output_dir": "output/volt_standard_test",
            "label": "MOSFET_bayesian",
            "input_mode": "volt",
            "deconv_mode": "bayesian",
            "bay_steps": 1000,
            "struc_method": "sobhy",
            "calib": calib_data,
            "lower_fit_limit": 5e-4,
            "upper_fit_limit": 1e-3,
            "is_heating": True,  # 修正：设置为True，因为是加热过程
            "power_step": 97.19,   # 使用实际功率值
            "power_scale_factor": 1.0,
        },
    },
    {
        "name": "MOSFET_lasso",
        "params": {
            "data": voltage_data,  # 直接使用加载的数据数组
            "output_dir": "output/volt_standard_test",
            "label": "MOSFET_lasso",
            "input_mode": "volt",
            "deconv_mode": "lasso",
            "log_time_size": 75,
            "lasso_cv_folds": 5,
            "lasso_alpha": np.logspace(-4, -2.5, 10),
            "struc_method": "sobhy",
            "lasso_selection": "cyclic",
            "lasso_precompute": True,
            "calib": calib_data,
            "lower_fit_limit": 5e-4,#瞬态结束
            "upper_fit_limit": 3e-3,#趋于稳定
            "is_heating": True,
            "power_step": 97.19,
            "power_scale_factor": 1.0,
        },
    },

    {
        "name": "MOSFET_elastic",
        "params": {
            "data": voltage_data,
            "label": "MOSFET_elastic",
            "output_dir": "output/volt_standard_test",
            "input_mode": "volt",
            "deconv_mode": "elastic_net",
            "log_time_size": 75,
            "lasso_cv_folds": 5,
            "lasso_alpha": np.logspace(-3.8, -2, 10),
            "l1_ratio": 0.9,
            "struc_method": "sobhy",
            "lasso_selection": "cyclic",
            "lasso_precompute": True,
            "calib": calib_data,
            "lower_fit_limit": 5e-4,#瞬态结束
            "upper_fit_limit": 3e-3,#趋于稳定
            "is_heating": True,
            "power_step": 97.19,
            "power_scale_factor": 1.0,
        },
    },


     {
        "name": "MOSFET_adaptive",
        "params": {
            "data": voltage_data, 
            "output_dir": "output/volt_standard_test",
            "label": "MOSFET_adaptive",
            "input_mode": "volt",
            "deconv_mode": "adaptive",
            "log_time_size": 250,
            "bay_steps":1000,
            "struc_method": "sobhy",
            "lasso_precompute": True,
            "lasso_cv_folds": 5,
            "lasso_alpha": np.logspace(-5, -2, 10),
            "lasso_selection": "cyclic",
            "calib":calib_data,
            "lower_fit_limit": 5e-4,
            "upper_fit_limit": 3e-3,
            "is_heating": True,
            "power_step": 97.19,
            "power_scale_factor": 1.0,
        },
    },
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