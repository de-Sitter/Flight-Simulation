#!/usr/bin/env python3
"""
CFD气动系数拟合演示脚本

该脚本演示了完整的CFD数据生成、拟合和使用流程：
1. 定义飞行包线（计算哪些工况）
2. 运行CFD计算（或模拟生成数据）
3. 保存和加载CFD数据
4. 构建插值模型
5. 在实时模拟中使用CFD气动模型

运行方法：
    python demo_cfd_workflow.py
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 导入CFD相关模块
from src.cfd.data_manager import CFDDataManager, AeroDataPoint, create_sample_dataset
from src.cfd.flight_envelope import (
    FlightEnvelope, FlightCondition,
    create_longitudinal_envelope
)
from src.cfd.interpolator import AeroInterpolator, AlphaSweepInterpolator
from src.cfd.su2_runner import SU2Runner, SU2Config, result_to_aero_point

# 导入模拟相关模块
from src.parameters import (
    AircraftParameters, EnvironmentParameters, AeroCoefficients,
    SimulationConfig, ControlInputs
)
from src.aero_model_cfd import CFDAeroModel, HybridAeroModel, create_cfd_aero_model
from src.simulation import FlightSimulation


def step1_define_flight_envelope():
    """
    步骤1: 定义飞行包线

    飞行包线定义了需要计算的所有飞行条件组合。
    """
    print("=" * 60)
    print("步骤1: 定义飞行包线")
    print("=" * 60)

    # 创建纵向气动数据的飞行包线
    envelope = FlightEnvelope(
        # 迎角范围：-5° 到 20°，每1°计算一次
        alpha_min=-5.0,
        alpha_max=20.0,
        alpha_step=1.0,

        # 侧滑角：只计算0°（对称飞行）
        beta_min=0.0,
        beta_max=0.0,

        # 马赫数：只计算0.3（低速飞行）
        mach_min=0.3,
        mach_max=0.3,

        # 升降舵：-15° 到 15°，每5°计算一次
        delta_e_min=-15.0,
        delta_e_max=15.0,
        delta_e_step=5.0,

        # 副翼和方向舵：固定为0
        delta_a_min=0.0,
        delta_a_max=0.0,
        delta_r_min=0.0,
        delta_r_max=0.0,

        # 参考雷诺数
        reynolds=3e6
    )

    print(envelope.get_summary())

    # 生成所有飞行条件
    conditions = envelope.generate_condition_list()
    print(f"\n将计算 {len(conditions)} 个工况")

    # 显示前几个工况
    print("\n前5个工况示例:")
    for i, cond in enumerate(conditions[:5]):
        print(f"  {i+1}. alpha={cond.alpha:5.1f}°, delta_e={cond.delta_e:5.1f}°, M={cond.mach:.2f}")

    return envelope, conditions


def step2_run_cfd_calculations(conditions, use_real_cfd=True):
    """
    步骤2: 运行CFD计算

    对每个飞行条件运行CFD求解器，获取气动系数。

    注意：如果没有安装SU2，将使用模拟数据。
    """
    print("\n" + "=" * 60)
    print("步骤2: 运行CFD计算")
    print("=" * 60)

    # 创建数据管理器
    data_manager = CFDDataManager(data_dir="cfd_data")

    if use_real_cfd:
        # 使用真实的SU2 CFD求解器
        # num_processes 默认自动检测 CPU 核心数并使用所有可用核心
        runner = SU2Runner(
            mesh_file="mesh/mesh_NACA0012_inv.su2"  # 需要提供网格文件
        )

        if not runner.check_su2_available():
            print("警告: SU2不可用，将使用模拟数据")
            use_real_cfd = False

    if not use_real_cfd:
        print("使用模拟CFD数据（基于经验公式生成）...")
        print("（实际项目中应使用真实CFD计算）\n")

    # 进度显示
    total = len(conditions)

    for i, condition in enumerate(conditions):
        # 显示进度
        if (i + 1) % 10 == 0 or i == 0:
            print(f"计算进度: {i+1}/{total} ({100*(i+1)/total:.1f}%)")

        if use_real_cfd:
            # 真实CFD计算
            config = SU2Config.from_flight_condition(condition)
            result = runner.run_case(config, case_name=f"case_{i}")
            point = result_to_aero_point(condition, result)
        else:
            # 模拟CFD数据（使用改进的经验公式）
            point = simulate_cfd_result(condition)

        data_manager.add_point(point)

    print(f"\n完成! 共生成 {len(data_manager)} 个数据点")

    # 显示数据统计
    stats = data_manager.get_statistics()
    print(f"\n数据统计:")
    print(f"  迎角范围: {stats['alpha_range'][0]:.1f}° 到 {stats['alpha_range'][1]:.1f}°")
    print(f"  CL范围: {stats['CL_range'][0]:.3f} 到 {stats['CL_range'][1]:.3f}")
    print(f"  CD范围: {stats['CD_range'][0]:.4f} 到 {stats['CD_range'][1]:.4f}")

    return data_manager


def simulate_cfd_result(condition: FlightCondition) -> AeroDataPoint:
    """
    模拟CFD计算结果

    这个函数使用改进的经验公式来模拟CFD计算结果。
    在实际项目中，这些数据应该来自真实的CFD计算。
    """
    alpha_rad = np.deg2rad(condition.alpha)
    delta_e_rad = np.deg2rad(condition.delta_e)

    # 升力系数（考虑非线性失速效应）
    CL_linear = 0.2 + 5.5 * alpha_rad + 0.5 * delta_e_rad

    # 失速模型：高迎角时升力下降
    if condition.alpha > 12:
        stall_factor = 1.0 - 0.1 * (condition.alpha - 12)
        CL = CL_linear * max(stall_factor, 0.5)
    else:
        CL = CL_linear

    # 阻力系数（抛物线极曲线 + 升降舵阻力）
    CD0 = 0.025  # 零升阻力
    K = 0.045    # 诱导阻力因子
    CD_elevator = 0.001 * abs(condition.delta_e)  # 升降舵偏转阻力
    CD = CD0 + K * CL**2 + CD_elevator

    # 俯仰力矩系数
    CM0 = 0.02
    CM_alpha = -0.6  # 静稳定性（负值表示稳定）
    CM_delta_e = -1.2  # 升降舵效率
    CM = CM0 + CM_alpha * alpha_rad + CM_delta_e * delta_e_rad

    # 添加一些"CFD噪声"使数据更真实
    noise_scale = 0.02
    CL += np.random.normal(0, noise_scale * abs(CL) + 0.001)
    CD += np.random.normal(0, noise_scale * CD)
    CM += np.random.normal(0, noise_scale * abs(CM) + 0.001)

    return AeroDataPoint(
        alpha=condition.alpha,
        beta=condition.beta,
        mach=condition.mach,
        reynolds=condition.reynolds,
        delta_e=condition.delta_e,
        delta_a=condition.delta_a,
        delta_r=condition.delta_r,
        CL=CL,
        CD=max(CD, 0.001),  # 确保阻力为正
        CY=0.0,
        Cl=0.0,
        CM=CM,
        Cn=0.0,
        converged=True,
        iterations=2000,
        residual=-8.5
    )


def step3_save_and_visualize_data(data_manager):
    """
    步骤3: 保存数据并可视化
    """
    print("\n" + "=" * 60)
    print("步骤3: 保存数据并可视化")
    print("=" * 60)

    # 保存到CSV文件
    csv_path = "cfd_data/aero_database.csv"
    data_manager.save_csv(csv_path)

    # 保存到JSON文件
    json_path = "cfd_data/aero_database.json"
    data_manager.save_json(json_path)

    print(f"\n数据已保存到:")
    print(f"  - {csv_path}")
    print(f"  - {json_path}")

    # 可视化：绘制迎角扫掠曲线
    print("\n生成可视化图表...")

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 获取不同升降舵偏角的数据
    delta_e_values = [-15, -5, 0, 5, 15]
    colors = plt.cm.viridis(np.linspace(0, 1, len(delta_e_values)))

    for delta_e, color in zip(delta_e_values, colors):
        alphas, CLs, CDs, CMs = data_manager.get_alpha_sweep(
            beta=0.0, mach=0.3, delta_e=delta_e
        )

        if len(alphas) == 0:
            continue

        label = f'δe = {delta_e}°'

        # CL vs alpha
        axes[0, 0].plot(alphas, CLs, 'o-', color=color, label=label, markersize=3)

        # CD vs alpha
        axes[0, 1].plot(alphas, CDs, 'o-', color=color, label=label, markersize=3)

        # CM vs alpha
        axes[1, 0].plot(alphas, CMs, 'o-', color=color, label=label, markersize=3)

        # CL vs CD (极曲线)
        axes[1, 1].plot(CDs, CLs, 'o-', color=color, label=label, markersize=3)

    axes[0, 0].set_xlabel('Angle of Attack (deg)')
    axes[0, 0].set_ylabel('Lift Coefficient CL')
    axes[0, 0].set_title('Lift Curve')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    axes[0, 1].set_xlabel('Angle of Attack (deg)')
    axes[0, 1].set_ylabel('Drag Coefficient CD')
    axes[0, 1].set_title('Drag Curve')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    axes[1, 0].set_xlabel('Angle of Attack (deg)')
    axes[1, 0].set_ylabel('Pitching Moment CM')
    axes[1, 0].set_title('Pitching Moment Curve')
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    axes[1, 1].set_xlabel('Drag Coefficient CD')
    axes[1, 1].set_ylabel('Lift Coefficient CL')
    axes[1, 1].set_title('Drag Polar')
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig('cfd_data/aero_coefficients.png', dpi=150)
    print("图表已保存到: cfd_data/aero_coefficients.png")

    return csv_path


def step4_build_interpolator(data_manager):
    """
    步骤4: 构建插值模型

    插值模型将离散的CFD数据点转换为可以查询任意飞行条件的连续函数。
    """
    print("\n" + "=" * 60)
    print("步骤4: 构建插值模型（拟合）")
    print("=" * 60)

    # 创建多维插值器
    interpolator = AeroInterpolator(
        data_manager,
        method="linear",      # 插值方法：linear, nearest, rbf
        extrapolate=True      # 是否允许外推
    )

    # 构建插值器
    interpolator.build()

    # 显示数据边界
    bounds = interpolator.get_bounds()
    print("\n插值器数据范围:")
    for key, (low, high) in bounds.items():
        print(f"  {key}: {low:.2f} 到 {high:.2f}")

    # 测试插值
    print("\n测试插值结果:")
    test_conditions = [
        (0.0, 0.0),    # 零迎角，零升降舵
        (5.0, 0.0),    # 5度迎角
        (10.0, -5.0),  # 10度迎角，-5度升降舵
        (7.5, 2.5),    # 插值点（不是原始数据点）
    ]

    print(f"  {'Alpha':>6} {'δe':>6} {'CL':>8} {'CD':>8} {'CM':>8} {'外推':>6}")
    print("  " + "-" * 50)

    for alpha, delta_e in test_conditions:
        result = interpolator.interpolate(
            alpha=alpha, beta=0.0, mach=0.3,
            delta_e=delta_e, delta_a=0.0, delta_r=0.0
        )
        extrap = "是" if result.extrapolated else "否"
        print(f"  {alpha:6.1f} {delta_e:6.1f} {result.CL:8.4f} {result.CD:8.5f} {result.CM:8.4f} {extrap:>6}")

    return interpolator


def step5_use_in_simulation(data_manager):
    """
    步骤5: 在实时模拟中使用CFD气动模型
    """
    print("\n" + "=" * 60)
    print("步骤5: 在实时模拟中使用CFD气动模型")
    print("=" * 60)

    # 创建飞机和环境参数
    aircraft = AircraftParameters()
    environment = EnvironmentParameters()

    # 创建CFD气动模型
    print("\n创建CFD气动模型...")
    cfd_aero_model = CFDAeroModel(
        aircraft=aircraft,
        environment=environment,
        data_manager=data_manager,
        interpolation_method="linear",
        extrapolate=True
    )

    # 显示数据边界
    bounds = cfd_aero_model.get_data_bounds()
    print(f"CFD数据覆盖范围: alpha={bounds['alpha'][0]:.1f}°~{bounds['alpha'][1]:.1f}°")

    # 创建模拟配置
    config = SimulationConfig(
        dt=0.01,
        t_final=60.0,
        initial_state=np.array([
            50.0, 0.0, 0.0,    # 速度
            0.0, 0.0, 0.0,     # 角速度
            0.0, 0.0, -1000.0, # 位置
            0.0, 0.0, 0.0      # 姿态
        ])
    )

    # 创建使用CFD模型的模拟器
    print("创建飞行模拟器（使用CFD气动模型）...")
    simulation = FlightSimulation(
        aircraft=aircraft,
        environment=environment,
        config=config,
        use_simple_aero=False  # 不使用简化模型
    )

    # 替换气动模型为CFD模型
    simulation.aero_model = cfd_aero_model
    simulation.solver.aero_model = cfd_aero_model

    # 运行模拟
    print("\n运行飞行模拟...")
    control_inputs = ControlInputs(
        throttle=0.5,
        delta_e=np.deg2rad(-5.0),
        delta_a=0.0,
        delta_r=0.0
    )

    result = simulation.run(
        control_inputs=control_inputs,
        enable_ground_collision=True,
        verbose=True
    )

    # 绘制结果
    simulation.plot_results(
        variables=['altitude', 'airspeed', 'alpha'],
        save_path='cfd_simulation_results.png',
        show=False
    )

    return simulation


def compare_models(data_manager):
    """
    额外演示: 对比简易模型和CFD模型
    """
    print("\n" + "=" * 60)
    print("对比: 简易模型 vs CFD模型")
    print("=" * 60)

    from src.aero_model_prototype import create_aero_model

    aircraft = AircraftParameters()
    environment = EnvironmentParameters()

    # 创建两个模型
    simple_model = create_aero_model(aircraft, environment, simple=True)
    cfd_model = CFDAeroModel(aircraft, environment, data_manager)

    # 比较在不同迎角下的气动系数
    alphas = np.linspace(-5, 20, 26)

    simple_CL, simple_CD, simple_CM = [], [], []
    cfd_CL, cfd_CD, cfd_CM = [], [], []

    for alpha in alphas:
        alpha_rad = np.deg2rad(alpha)

        # 简易模型
        coefs = simple_model.compute_coefficients(
            alpha_rad, 0, 0, 0, 0, 0, 0, 0, 50.0
        )
        simple_CL.append(coefs[0])
        simple_CD.append(coefs[1])
        simple_CM.append(coefs[4])

        # CFD模型
        coefs = cfd_model.compute_coefficients(
            alpha_rad, 0, 0, 0, 0, 0, 0, 0, 50.0
        )
        cfd_CL.append(coefs[0])
        cfd_CD.append(coefs[1])
        cfd_CM.append(coefs[4])

    # 绘制对比图
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].plot(alphas, simple_CL, 'b--', label='simple model', linewidth=2)
    axes[0].plot(alphas, cfd_CL, 'r-', label='CFD model', linewidth=2)
    axes[0].set_xlabel('Angle of Attack (deg)')
    axes[0].set_ylabel('CL')
    axes[0].set_title('Lift Coefficient Comparison')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(alphas, simple_CD, 'b--', label='simple model', linewidth=2)
    axes[1].plot(alphas, cfd_CD, 'r-', label='CFD model', linewidth=2)
    axes[1].set_xlabel('Angle of Attack (deg)')
    axes[1].set_ylabel('CD')
    axes[1].set_title('Drag Coefficient Comparison')
    axes[1].legend()
    axes[1].grid(True)

    axes[2].plot(alphas, simple_CM, 'b--', label='simple model', linewidth=2)
    axes[2].plot(alphas, cfd_CM, 'r-', label='CFD model', linewidth=2)
    axes[2].set_xlabel('Angle of Attack (deg)')
    axes[2].set_ylabel('CM')
    axes[2].set_title('Pitching Moment Coefficient Comparison')
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150)
    print("对比图已保存到: model_comparison.png")


def main():
    """主函数：运行完整的CFD工作流程"""

    print("\n" + "=" * 60)
    print("  CFD气动系数拟合完整工作流程演示")
    print("=" * 60)

    # 步骤1: 定义飞行包线
    envelope, conditions = step1_define_flight_envelope()

    # 步骤2: 运行CFD计算（或模拟）
    data_manager = step2_run_cfd_calculations(conditions, use_real_cfd=True)

    # 步骤3: 保存和可视化数据
    csv_path = step3_save_and_visualize_data(data_manager)

    # 步骤4: 构建插值模型
    interpolator = step4_build_interpolator(data_manager)

    # 步骤5: 在模拟中使用
    simulation = step5_use_in_simulation(data_manager)

    # 额外: 对比简易模型和CFD模型
    compare_models(data_manager)

    print("\n" + "=" * 60)
    print("  工作流程演示完成!")
    print("=" * 60)

    print("\n生成的文件:")
    print("  - cfd_data/aero_database.csv    (CFD数据CSV格式)")
    print("  - cfd_data/aero_database.json   (CFD数据JSON格式)")
    print("  - cfd_data/aero_coefficients.png (气动系数曲线)")
    print("  - cfd_simulation_results.png     (模拟结果)")
    print("  - model_comparison.png           (模型对比)")

    print("\n下一步:")
    print("  1. 如果有真实的SU2网格，设置 use_real_cfd=True 运行真实CFD")
    print("  2. 可以修改飞行包线参数，增加更多工况")
    print("  3. 可以加载保存的CSV文件，无需重新计算")


if __name__ == '__main__':
    main()
