# -*- coding: utf-8 -*-
"""
@Title: 高分辨率热结构函数提取算法对比基准测试 (IEEE TPEL Benchmark)
@Description: 
    本文档调用 PyRth 框架，旨在复现并验证基于时域 L1 正则化 (LASSO) 
    的稀疏促进去卷积算法在消除传统频域 (Fourier) NID "涂抹效应" 上的优越性。
    包含：理论真值合成、算法背靠背对比、真实器件降温数据重构、以及学术级对比图生成。
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import PyRth

# =============================================================================
# 全局 IEEE 论文级绘图排版配置 (Paper-Ready Plotting Config)
# =============================================================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'font.size': 10,
    'axes.labelsize': 12,
    'axes.titlesize': 12,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 300,
    'axes.grid': True,
    'grid.linestyle': '--',
    'grid.alpha': 0.6
})

def main():
    print("=" * 80)
    print("🚀 开始运行: PyRth 学术基准测试与多算法对比工作流")
    print("=" * 80)
    
    # 初始化 PyRth 核心评估实例
    eval_instance = PyRth.Evaluation()

    # =========================================================================
    # Phase 1: 理论真值基准合成 (Forward Synthesis of Ground Truth)
    # =========================================================================
    print("\n▶ [Phase 1/4] 正在根据 Cauer 真值正向合成理想 Zth(t) 数据...")
    
    params_truth = {
        "output_dir": "output/paper_benchmark/truth",
        "label": "Ground_Truth",
        "theo_time": [1e-6, 100],            # 时间跨度: 1us to 100s
        "theo_time_size": 10000,             # 高密度网格保证解析合成的平滑度
        
        # 物理真值: Case 3 (五层 Cauer 热网络)
        # "theo_resistances": [0.05861, 0.12726, 0.14043, 0.15, 0.15],
        # "theo_capacitances": [0.00129, 0.00538, 0.05932, 0.05, 2.0],
        "theo_resistances": [0.05861, 0.12726, 0.14043],
        "theo_capacitances": [0.00129, 0.00538, 0.05932],
    }
    
    module_truth = eval_instance.theoretical_module(params_truth)
    
    # 数据提取与物理转换: theo_log_time 是对数时间 ln(t)，需转回真实时间 s
    time_s = np.exp(module_truth.theo_log_time)
    zth_ideal = module_truth.theo_impedance
    
    # 拼装成 (N, 2) 的 NumPy 数组，作为无噪声的理想测量数据
    synthetic_data = np.column_stack((time_s, zth_ideal))
    print("  ✓ 理论数据合成完毕！生成无噪数据点: {} 个".format(len(time_s)))

    # =========================================================================
    # Phase 2: 病态逆问题求解与算法对标 (Inverse Problem & Benchmarking)
    # =========================================================================
    print("\n▶ [Phase 2/4] 正在执行去卷积算法背靠背对标...")

    # ----- 算法 A: 传统频域滤波去卷积 (对照组 Fourier) -----
    # print("  -> 运行对照组算法: Fourier (模拟传统商业软件)...")
    # params_fourier = {
    #     "output_dir": "output/paper_benchmark/fourier",
    #     "label": "Standard_Fourier",
    #     "input_mode": "impedance",
    #     "data": synthetic_data,               # 修改为使用 'data' 而不是 'measured_data'
    #     "deconv_mode": "fourier",            # 传统低通滤波法
    #     "struc_method": "sobhy",
    #     "log_time_size": 250,                # 标准重采样网格
    # }
    # fourier_module = eval_instance.standard_module(params_fourier)
    
    # # 提取 Fourier 结果用于后续画图
    # tau_fourier = np.exp(fourier_module.log_time_pad)
    # rz_fourier = fourier_module.time_spec
    # cumul_rth_fourier = fourier_module.int_cau_res
    # diff_c_fourier = fourier_module.diff_struc

    # ----- 算法 B: 稀疏促进时域 (实验组 LASSO) -----
    print("  -> 运行本文提议算法: LASSO (Sparsity-Promoting)...")
    params_lasso = {
        "output_dir": "output/paper_benchmark/lasso",
        "label": "Proposed_LASSO",
        "input_mode": "impedance",
        "data": synthetic_data,               # 修改为使用 'data' 而不是 'measured_data'
        "deconv_mode": "lasso",              # 本文核心：时域 L1 正则化
        "lasso_alpha": np.logspace(-5, -1, 10),                  
        "lasso_cv_folds": 5,                   # 交叉验证折数
        "lasso_selection": "cyclic",
        "lasso_max_iter": 20000,
        "struc_method": "sobhy",
        "log_time_size": 75,
    }
    lasso_module = eval_instance.standard_module(params_lasso)
    # 提取 LASSO 结果用于后续画图
    tau_lasso = np.exp(lasso_module.log_time_pad)
    rz_lasso = lasso_module.time_spec
    cumul_rth_lasso = lasso_module.int_cau_res
    diff_c_lasso = lasso_module.diff_struc
    
    # 输出LASSO算法的详细结果信息
    print("  -> LASSO算法结果详情:")
    r2_score_val = getattr(lasso_module, 'r2_score', 'N/A')
    used_alpha_val = getattr(lasso_module, 'used_alpha', 'N/A')
    sigma_hat_val = getattr(lasso_module, 'sigma_hat', 'N/A')
    
    print("     - 模型拟合R²得分: {:.4f}".format(r2_score_val) if isinstance(r2_score_val, (int, float)) else f"     - 模型拟合R²得分: {r2_score_val}")
    print("     - 模型总热阻: {:.4f} K/W".format(np.sum(rz_lasso)))
    print("     - 活跃分量数: {}".format(np.count_nonzero(rz_lasso > 0)))
    print("     - 使用的alpha值: {:.2e}".format(used_alpha_val) if isinstance(used_alpha_val, (int, float)) else f"     - 使用的alpha值: {used_alpha_val}")
    print("     - 最终拟合误差RMSE: {:.4f}".format(sigma_hat_val) if isinstance(sigma_hat_val, (int, float)) else f"     - 最终拟合误差RMSE: {sigma_hat_val}")
    
    print("  ✓ 算法对标计算完成！")
    
    # ----- 算法C: 稀疏促进时域优化 (优化组 Elastic Net) -----
    print("  -> 运行本文提议算法: Elastic Net ...")
    params_elastic_net = {
        "output_dir": "output/paper_benchmark/elastic_net",
        "label": "Proposed_Elastic_Net",
        "input_mode": "impedance",
        "data": synthetic_data,               # 修改为使用 'data' 而不是 'measured_data'
        "deconv_mode": "elastic_net",              # 本文核心：时域 L1 正则化
        "l1_ratio": 0.99,
        "lasso_alpha": np.logspace(-5, -1, 10),                 # 惩罚项权重 (微调范围: 1e-5 ~ 1e-1)
        "lasso_cv_folds": 5,                   # 交叉验证折数
        "lasso_selection": "cyclic",
        "lasso_max_iter": 20000,
        "struc_method": "sobhy",
        "log_time_size": 75,
    }
    elastic_net_module = eval_instance.standard_module(params_elastic_net)
    
    
    # 提取 Elastic Net 结果用于后续画图
    tau_elastic_net = np.exp(elastic_net_module.log_time_pad)
    rz_elastic_net = elastic_net_module.time_spec
    cumul_rth_elastic_net = elastic_net_module.int_cau_res
    diff_c_elastic_net = elastic_net_module.diff_struc
    
    # 输出Elastic Net算法的详细结果信息
    print("  -> Elastic Net算法结果详情:")
    r2_score_elastic = getattr(elastic_net_module, 'r2_score', 'N/A')
    used_alpha_elastic = getattr(elastic_net_module, 'used_alpha', 'N/A')
    used_l1_ratio_elastic = getattr(elastic_net_module, 'used_l1_ratio', 'N/A')
    sigma_hat_elastic = getattr(elastic_net_module, 'sigma_hat', 'N/A')
    
    print("     - 模型拟合R²得分: {:.4f}".format(r2_score_elastic) if isinstance(r2_score_elastic, (int, float)) else f"     - 模型拟合R²得分: {r2_score_elastic}")
    print("     - 模型总热阻: {:.4f} K/W".format(np.sum(rz_elastic_net)))
    print("     - 活跃分量数: {}".format(np.count_nonzero(rz_elastic_net > 0)))
    print("     - 使用的alpha值: {:.2e}".format(used_alpha_elastic) if isinstance(used_alpha_elastic, (int, float)) else f"     - 使用的alpha값: {used_alpha_elastic}")
    print("     - 使用的l1_ratio값: {:.2f}".format(used_l1_ratio_elastic) if isinstance(used_l1_ratio_elastic, (int, float)) else f"     - 使用的l1_ratio값: {used_l1_ratio_elastic}")
    print("     - 最终拟合误差RMSE: {:.4f}".format(sigma_hat_elastic) if isinstance(sigma_hat_elastic, (int, float)) else f"     - 最终拟合误差RMSE: {sigma_hat_elastic}")
    
    print("  ✓ 算法对标计算完成！")

    # =========================================================================
    # Phase 3: 真实物理测试数据处理 (Real-world Device Data Analysis)
    # =========================================================================
    # print("\n▶ [Phase 3/4] 正在处理真实器件降温数据 (1/rth_fit.txt)...")
    # real_data_path = "1/rth_fit.txt"
    
    # if os.path.exists(real_data_path):
    #     real_data = np.loadtxt(real_data_path)
        
    #     # ⚠️ 【极度关键的物理数学修正】 ⚠️
    #     # 1. 时间轴修正：设备导出的时间单位通常为微秒 (us)，转换为秒 (s)
    #     real_data[:, 0] = real_data[:, 0] * 1e-6
        
    #     # 2. 降温转升温 (叠加定理)：解卷积算法的数学前提是升温曲线
    #     z_max = real_data[0, 1]              # 获取最高初始阻抗
    #     real_data[:, 1] = z_max - real_data[:, 1]
        
    #     print("  ✓ 物理修正完毕 (降温->升温, us->s). 等效总热阻: {:.4f} K/W".format(real_data[-1, 1]))
        
    #     # 将修正后的真实数据喂给 LASSO 跑一轮
    #     params_real = {
    #         "output_dir": "output/paper_benchmark/real_data",
    #         "label": "Real_Device_LASSO",
    #         "input_mode": "impedance",
    #         "data": real_data,                # 修改为使用 'data' 而不是 'measured_data'
    #         "deconv_mode": "lasso",
    #         "lasso_alpha": 5e-4,             # 真实数据含噪，惩罚项略微调大
    #         "struc_method": "sobhy",
    #         "log_time_size": 200,
    #     }
    #     real_module = eval_instance.standard_module(params_real)
    #     # 导出真实数据分析结果
    #     eval_instance.save_as_csv()
    #     eval_instance.save_figures()
    #     print("  ✓ 真实数据解析成功！已保存至对应目录。")
    # else:
    #     print("  [警告] 找不到文件 1/rth_fit.txt，跳过真实数据验证步骤。")

    # =========================================================================
    # Phase 4: 学术级对比图表生成 (Paper-Ready Plotting)
    # =========================================================================
    print("\n▶ [Phase 4/4] 正在生成学术论文核心对比图 (DPI=300)...")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    
    # ---------------------------------------------------------
    # 图 A: 时间常数谱对比 (Time Constant Spectrum)
    # ---------------------------------------------------------
    ax1 = axes[0]
    ax1.semilogx(tau_elastic_net, rz_elastic_net, label='Elastic Net (Improve Method)', 
                 color="#27d667", linewidth=2.0)
    # ax1.semilogx(tau_fourier, rz_fourier, label='Fourier (Standard NID)', 
                #  color='#1f77b4', linewidth=2.0, alpha=0.8)
    ax1.semilogx(tau_lasso, rz_lasso, label='LASSO (Proposed Method)', 
                 color='#d62728', linewidth=2.0)
    
    ax1.set_title('Fig A: Time Constant Spectrum Comparison')
    ax1.set_xlabel('Time Constant $\\tau$ (s)')
    ax1.set_ylabel('Spectrum Amplitude $R(z)$ (K/K)')
    ax1.legend(loc='upper left', frameon=True, edgecolor='black')
    
    # ---------------------------------------------------------
    # 图 B: 微分结构函数分辨率对比 (Differential Structure Function)
    # ---------------------------------------------------------
    ax2 = axes[1]
    ax2.semilogy(cumul_rth_elastic_net[:-1], diff_c_elastic_net, label='Elastic Net (Improve Method)', 
                 color='#27d667', linewidth=2.0, alpha=0.8)
    ax2.semilogy(cumul_rth_lasso[:-1], diff_c_lasso, label='LASSO (High Resolution)', 
                 color='#d62728', linewidth=2.0)
    
    ax2.set_title('Fig B: Differential Structure Function Comparison')
    ax2.set_xlabel('Cumulative Thermal Resistance $R_{th}$ (K/W)')
    ax2.set_ylabel('Differential Thermal Capacity $dC_{th}/dR_{th}$ (W·s/K$^2$)')
    ax2.set_ylim(bottom=1e-3) # 限制Y轴下限，避免噪点干扰对数坐标视觉
    ax2.legend(loc='upper left', frameon=True, edgecolor='black')
    
    # 调整布局并保存
    plt.tight_layout()
    output_img_path = "output/paper_benchmark/IEEE_Benchmark_Comparison.png"
    os.makedirs(os.path.dirname(output_img_path), exist_ok=True)
    plt.savefig(output_img_path, dpi=300, bbox_inches='tight')
    
    print("  ✓ 图表生成完毕！已保存高清大图至: {}".format(output_img_path))
    print("\n" + "=" * 80)
    print("🎉所有流水线完成")
    print("=" * 80)

if __name__ == "__main__":
    main()