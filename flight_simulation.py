#!/usr/bin/env python3
"""
实时六自由度(6DOF)飞机飞行空气动力学模拟

主程序入口文件 - 阶段I完整实现

功能：
1. 基于经验公式的简易气动模型
2. 四阶龙格-库塔(RK4)数值积分器
3. 完整的六自由度运动方程求解
4. 飞行状态可视化

使用方法：
    python flight_simulation.py

模块结构：
    src/
    ├── parameters.py          - 飞机参数和环境常数
    ├── aero_model_prototype.py - 简易气动模型
    ├── rk4_solver.py          - RK4数值积分器
    └── simulation.py          - 飞行模拟主类
"""

import numpy as np
import matplotlib.pyplot as plt

# 导入模块化组件
from src import (
    AircraftParameters, EnvironmentParameters, AeroCoefficients,
    SimulationConfig, ControlInputs, FlightSimulation
)
from src.parameters import StateIndex


def main():
    """主程序入口"""

    # --- 1. 配置飞机参数 ---
    aircraft = AircraftParameters(
        mass=1000.0,        # 质量 (kg)
        S_ref=16.0,         # 参考翼面积 (m^2)
        c_bar=1.2,          # 参考弦长 (m)
        b=10.0,             # 翼展 (m)
        I_xx=900.0,         # 滚转惯性矩 (kg*m^2)
        I_yy=1500.0,        # 俯仰惯性矩 (kg*m^2)
        I_zz=2000.0,        # 偏航惯性矩 (kg*m^2)
        T_max=10000.0       # 最大推力 (N)
    )

    # --- 2. 配置环境参数 ---
    environment = EnvironmentParameters(
        rho=1.225,          # 海平面空气密度 (kg/m^3)
        g=9.81              # 重力加速度 (m/s^2)
    )

    # --- 3. 配置气动系数（机翼常数）---
    aero_coefficients = AeroCoefficients(
        # 纵向系数
        CL0=0.2,            # 零迎角升力系数
        CL_alpha=5.0,       # 升力斜率 (/rad)
        CL_delta_e=0.5,     # 升降舵升力效率 (/rad)
        CD0=0.03,           # 零升阻力系数
        K=0.05,             # 诱导阻力因子
        CM0=0.05,           # 零迎角俯仰力矩系数
        CM_alpha=-0.5,      # 俯仰静稳定性导数 (/rad)
        CM_delta_e=-1.0,    # 升降舵俯仰效率 (/rad)
        # 横航向系数
        Cl_delta_a=-0.1,    # 副翼滚转效率 (/rad)
        Cn_delta_r=-0.08    # 方向舵偏航效率 (/rad)
    )

    # --- 4. 配置模拟参数 ---
    initial_state = np.array([
        50.0, 0.0, 0.0,     # u, v, w (机体坐标系速度 m/s)
        0.0, 0.0, 0.0,      # p, q, r (机体坐标系角速度 rad/s)
        0.0, 0.0, -1000.0,  # x_E, y_E, z_E (惯性坐标系位置 m，z向下为正)
        0.0, 0.0, 0.0       # phi, theta, psi (欧拉角 rad)
    ])

    config = SimulationConfig(
        dt=0.01,            # 时间步长 (s)
        t_final=200.0,      # 总模拟时间 (s)
        initial_state=initial_state
    )

    # --- 5. 配置控制输入 ---
    control_inputs = ControlInputs(
        throttle=0.5,                   # 油门 (0.0 - 1.0)
        delta_e=np.deg2rad(-5.0),       # 升降舵偏角 (rad)
        delta_a=np.deg2rad(0.0),        # 副翼偏角 (rad)
        delta_r=np.deg2rad(0.0)         # 方向舵偏角 (rad)
    )

    # --- 6. 创建并运行模拟 ---
    print("=" * 60)
    print("实时六自由度(6DOF)飞机飞行空气动力学模拟")
    print("基于CFD数据的气动模型")
    print("=" * 60)

    simulation = FlightSimulation(
        aircraft=aircraft,
        environment=environment,
        aero_coefficients=aero_coefficients,
        config=config,
        use_simple_aero=False  # 使用CFD数据
    )

    result = simulation.run(
        control_inputs=control_inputs,
        enable_ground_collision=True,
        enable_stall_detection=False,
        verbose=True
    )

    # --- 7. 绘制结果 ---
    print("\n生成可视化图表...")

    # 获取时间序列数据
    time = result.time
    altitude = -result.states[:, StateIndex.Z_E]
    airspeed = np.linalg.norm(result.states[:, StateIndex.VELOCITY], axis=1)
    pitch = np.rad2deg(result.states[:, StateIndex.THETA])

    # 创建多面板图
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    # 高度
    axes[0].plot(time, altitude, 'b-', linewidth=1.5)
    axes[0].set_ylabel('Altitude (m)')
    axes[0].set_title('Flight Simulation Results - Phase I')
    axes[0].grid(True)
    axes[0].set_xlim([0, time[-1]])

    # 空速
    axes[1].plot(time, airspeed, 'g-', linewidth=1.5)
    axes[1].set_ylabel('Airspeed (m/s)')
    axes[1].grid(True)
    axes[1].set_xlim([0, time[-1]])

    # 俯仰角
    axes[2].plot(time, pitch, 'r-', linewidth=1.5)
    axes[2].set_ylabel('Pitch Angle (deg)')
    axes[2].set_xlabel('Time (s)')
    axes[2].grid(True)
    axes[2].set_xlim([0, time[-1]])

    plt.tight_layout()
    plt.savefig('flight_simulation_results.png', dpi=150)
    print("图表已保存到: flight_simulation_results.png")

    # 绘制高度单独图（与原始代码兼容）
    plt.figure(figsize=(10, 6))
    plt.plot(time, altitude)
    plt.xlabel("Time (s)")
    plt.ylabel("Altitude (m)")
    plt.title("Altitude over Time")
    plt.grid(True)
    plt.savefig("altitude_over_time.png")
    print("高度图已保存到: altitude_over_time.png")

    # 可选：显示交互式图表
    # plt.show()

    print("\n模拟完成！")


def demo_time_varying_control():
    """演示时变控制输入"""

    print("\n" + "=" * 60)
    print("演示：时变控制输入")
    print("=" * 60)

    config = SimulationConfig(
        dt=0.01,
        t_final=60.0,
        initial_state=np.array([
            50.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, -1000.0,
            0.0, 0.0, 0.0
        ])
    )

    # 时变控制输入函数：模拟简单的俯仰机动
    def control_function(t, X):
        if t < 10:
            # 前10秒：平稳飞行
            delta_e = np.deg2rad(-5.0)
        elif t < 20:
            # 10-20秒：拉杆爬升
            delta_e = np.deg2rad(-10.0)
        elif t < 30:
            # 20-30秒：推杆俯冲
            delta_e = np.deg2rad(0.0)
        else:
            # 30秒后：恢复平飞
            delta_e = np.deg2rad(-5.0)

        return ControlInputs(
            throttle=0.6,
            delta_e=delta_e,
            delta_a=0.0,
            delta_r=0.0
        )

    simulation = FlightSimulation(config=config, use_simple_aero=False)

    result = simulation.run(
        input_function=control_function,
        enable_ground_collision=True,
        verbose=True
    )

    # 绘制结果
    simulation.plot_results(
        variables=['altitude', 'airspeed', 'euler_angles'],
        save_path='time_varying_control_demo.png',
        show=False
    )


def demo_3d_trajectory():
    """演示三维轨迹可视化"""

    print("\n" + "=" * 60)
    print("演示：三维飞行轨迹")
    print("=" * 60)

    config = SimulationConfig(
        dt=0.01,
        t_final=30.0,
        initial_state=np.array([
            50.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, -500.0,
            0.0, 0.0, 0.0
        ])
    )

    # 模拟转弯
    def turning_control(t, X):
        return ControlInputs(
            throttle=0.7,
            delta_e=np.deg2rad(-5.0),
            delta_a=np.deg2rad(5.0),   # 持续副翼偏转
            delta_r=np.deg2rad(2.0)    # 协调转弯
        )

    simulation = FlightSimulation(config=config, use_simple_aero=False)

    result = simulation.run(
        input_function=turning_control,
        enable_ground_collision=True,
        verbose=True
    )

    # 绘制3D轨迹
    simulation.plot_3d_trajectory(
        save_path='3d_trajectory_demo.png',
        show=False
    )


if __name__ == '__main__':
    # 运行主模拟
    main()

    # 可选演示
    demo_time_varying_control()
    # demo_3d_trajectory()
