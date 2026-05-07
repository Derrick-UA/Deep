from __future__ import annotations
"""Optimization module parameterized cases."""

import numpy as np
import pytest

from tests.test_transient_base import run_evaluation_test
from tests.assertions.optimization_assertions import optimization_assertions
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

test_cases_optimization = [
    {
        "name": "optimization_case_1",
        "params": {
            "data": voltage_data,
            "output_dir": "output/optimization_test",
            "label": "optimization_case_1",
            "input_mode": "volt",
            "opt_model_layers": 10,
            "opt_method": "Powell",
            "calib": calib_data,
            "is_heating": True, 
            "power_step": 97.19,   
            "lower_fit_limit": 5e-4,
            "upper_fit_limit": 1e-3,
            "theo_time": [
                1e-8,
                5e2,
            ],  # range of the time for the theoretical model in seconds
            "theo_time_size": 10000,  # number of points in the time array for the theoretical model
            "theo_delta": 1.0
            * (
                2 * np.pi / 360
            ),  # angle to rotate Z(s) into the complex plane to avoid singularities (smaller is better, but makes peaks sharper)
        },
    },
]

@pytest.mark.parametrize(
    "case",
    test_cases_optimization,
    ids=lambda case: case["name"],
)
def test_optimization_module(case):
    """Run optimization_module for each parameter set."""
    run_evaluation_test(
        case["name"],
        case["params"],
        evaluation_module="optimization_module",
        additional_assertions=optimization_assertions,
    )
