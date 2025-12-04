"""
飞行模拟主类模块

该模块提供了高层次的飞行模拟接口，整合了参数、气动模型和RK4求解器。

主要功能：
1. FlightSimulation 类：完整的飞行模拟管理
2. 结果分析和可视化工具
3. 模拟配置和状态管理
"""

import numpy as np
from typing import Optional, Callable, List, Dict, Any
from dataclasses import dataclass, field
import matplotlib.pyplot as plt

from .parameters import (
    AircraftParameters, EnvironmentParameters, AeroCoefficients,
    ControlInputs, SimulationConfig, StateIndex
)
from .aero_model_prototype import AeroModel, create_aero_model
from .rk4_solver import (
    RK4Solver, SimulationResult, create_rk4_solver,
    ground_collision_condition, stall_condition, altitude_limit_condition
)


@dataclass
class FlightState:
    """飞行状态的高层表示"""
    time: float
    # 速度
    velocity: np.ndarray      # 机体坐标系速度 [u, v, w]
    airspeed: float           # 空速大小
    # 角速度
    angular_velocity: np.ndarray  # 机体坐标系角速度 [p, q, r]
    # 位置
    position: np.ndarray      # 惯性坐标系位置 [x, y, z]
    altitude: float           # 高度（正值）
    # 姿态
    euler_angles: np.ndarray  # 欧拉角 [phi, theta, psi]
    roll_deg: float
    pitch_deg: float
    yaw_deg: float
    # 气动参数
    alpha_deg: float          # 迎角
    beta_deg: float           # 侧滑角

    @classmethod
    def from_state_vector(cls, X: np.ndarray, t: float = 0.0) -> 'FlightState':
        """从状态向量创建FlightState"""
        velocity = X[StateIndex.VELOCITY]
        angular_velocity = X[StateIndex.ANGULAR_VELOCITY]
        position = X[StateIndex.POSITION]
        euler_angles = X[StateIndex.EULER_ANGLES]

        u, v, w = velocity
        airspeed = np.linalg.norm(velocity)

        # 计算迎角和侧滑角
        if abs(u) < 1e-6:
            alpha = np.sign(w) * 90.0 if w != 0 else 0.0
        else:
            alpha = np.rad2deg(np.arctan2(w, u))

        if airspeed > 1e-6:
            beta = np.rad2deg(np.arcsin(np.clip(v / airspeed, -1.0, 1.0)))
        else:
            beta = 0.0

        return cls(
            time=t,
            velocity=velocity,
            airspeed=airspeed,
            angular_velocity=angular_velocity,
            position=position,
            altitude=-position[2],  # z向下为正
            euler_angles=euler_angles,
            roll_deg=np.rad2deg(euler_angles[0]),
            pitch_deg=np.rad2deg(euler_angles[1]),
            yaw_deg=np.rad2deg(euler_angles[2]),
            alpha_deg=alpha,
            beta_deg=beta
        )


class FlightSimulation:
    """
    飞行模拟主类

    整合所有组件，提供简洁的模拟接口。
    """

    def __init__(
        self,
        aircraft: Optional[AircraftParameters] = None,
        environment: Optional[EnvironmentParameters] = None,
        aero_coefficients: Optional[AeroCoefficients] = None,
        config: Optional[SimulationConfig] = None,
        use_simple_aero: bool = False
    ):
        """
        初始化飞行模拟

        Args:
            aircraft: 飞机参数
            environment: 环境参数
            aero_coefficients: 气动系数
            config: 模拟配置
            use_simple_aero: 是否使用简化气动模型
        """
        self.aircraft = aircraft or AircraftParameters()
        self.environment = environment or EnvironmentParameters()
        self.aero_coefficients = aero_coefficients or AeroCoefficients()
        self.config = config or SimulationConfig()

        # 创建气动模型
        self.aero_model = create_aero_model(
            self.aircraft, self.environment, self.aero_coefficients,
            simple=use_simple_aero
        )

        # 创建求解器
        self.solver = RK4Solver(self.aircraft, self.environment, self.aero_model)

        # 模拟结果
        self.result: Optional[SimulationResult] = None

    def run(
        self,
        control_inputs: Optional[ControlInputs] = None,
        input_function: Optional[Callable[[float, np.ndarray], ControlInputs]] = None,
        enable_ground_collision: bool = True,
        enable_stall_detection: bool = False,
        verbose: bool = True
    ) -> SimulationResult:
        """
        运行飞行模拟

        Args:
            control_inputs: 固定控制输入
            input_function: 时变控制输入函数 f(t, X) -> ControlInputs
            enable_ground_collision: 是否启用地面碰撞检测
            enable_stall_detection: 是否启用失速检测
            verbose: 是否输出进度信息

        Returns:
            SimulationResult对象
        """
        if control_inputs is None:
            control_inputs = ControlInputs()

        # 设置终止条件
        stop_conditions = []
        if enable_ground_collision:
            stop_conditions.append(ground_collision_condition)
        if enable_stall_detection:
            stop_conditions.append(lambda X, t: stall_condition(X, t, min_speed=20.0))

        if verbose:
            print(f"开始模拟 {self.config.t_final} 秒，时间步长 {self.config.dt}s...")
            print(f"初始高度: {self.config.initial_altitude:.0f} m")
            print(f"初始速度: {self.config.initial_velocity:.1f} m/s")

        # 执行模拟
        self.result = self.solver.solve(
            X_initial=self.config.initial_state.copy(),
            dt=self.config.dt,
            n_steps=self.config.n_steps,
            inputs=control_inputs,
            input_function=input_function,
            stop_conditions=stop_conditions if stop_conditions else None
        )

        if verbose:
            self._print_summary()

        return self.result

    def _print_summary(self):
        """打印模拟结果摘要"""
        if self.result is None:
            return

        final_state = FlightState.from_state_vector(
            self.result.states[-1],
            self.result.time[-1]
        )

        print("\n--- 模拟结果摘要 ---")
        print(f"模拟时间: {self.result.termination_time:.2f} s")
        if self.result.terminated_early:
            print(f"终止原因: {self.result.termination_reason}")
        print(f"最终速度: {final_state.airspeed:.2f} m/s")
        print(f"最终高度: {final_state.altitude:.2f} m")
        print(f"最终姿态: 滚转={final_state.roll_deg:.1f}°, "
              f"俯仰={final_state.pitch_deg:.1f}°, "
              f"偏航={final_state.yaw_deg:.1f}°")

    def get_state_at_time(self, t: float) -> Optional[FlightState]:
        """获取指定时刻的飞行状态"""
        if self.result is None:
            return None

        # 找到最接近的时间点
        idx = np.argmin(np.abs(self.result.time - t))
        return FlightState.from_state_vector(
            self.result.states[idx],
            self.result.time[idx]
        )

    def get_trajectory(self) -> Optional[np.ndarray]:
        """获取飞行轨迹 (N, 3)"""
        if self.result is None:
            return None
        return self.result.states[:, StateIndex.POSITION]

    def get_time_series(self, variable: str) -> Optional[Dict[str, np.ndarray]]:
        """
        获取指定变量的时间序列

        Args:
            variable: 变量名称，可选值：
                - 'velocity': 速度分量
                - 'airspeed': 空速大小
                - 'angular_velocity': 角速度分量
                - 'position': 位置分量
                - 'altitude': 高度
                - 'euler_angles': 欧拉角
                - 'alpha': 迎角
                - 'beta': 侧滑角

        Returns:
            包含 'time' 和 'data' 的字典
        """
        if self.result is None:
            return None

        time = self.result.time
        states = self.result.states

        if variable == 'velocity':
            data = states[:, StateIndex.VELOCITY]
        elif variable == 'airspeed':
            data = np.linalg.norm(states[:, StateIndex.VELOCITY], axis=1)
        elif variable == 'angular_velocity':
            data = states[:, StateIndex.ANGULAR_VELOCITY]
        elif variable == 'position':
            data = states[:, StateIndex.POSITION]
        elif variable == 'altitude':
            data = -states[:, StateIndex.Z_E]
        elif variable == 'euler_angles':
            data = np.rad2deg(states[:, StateIndex.EULER_ANGLES])
        elif variable == 'alpha':
            u = states[:, StateIndex.U]
            w = states[:, StateIndex.W]
            data = np.rad2deg(np.arctan2(w, u))
        elif variable == 'beta':
            v = states[:, StateIndex.V]
            V = np.linalg.norm(states[:, StateIndex.VELOCITY], axis=1)
            V = np.where(V < 1e-6, 1e-6, V)
            data = np.rad2deg(np.arcsin(np.clip(v / V, -1.0, 1.0)))
        else:
            return None

        return {'time': time, 'data': data}

    def plot_results(
        self,
        variables: Optional[List[str]] = None,
        save_path: Optional[str] = None,
        show: bool = True
    ):
        """
        绘制模拟结果

        Args:
            variables: 要绘制的变量列表，默认为高度和速度
            save_path: 图片保存路径
            show: 是否显示图片
        """
        if self.result is None:
            print("请先运行模拟")
            return

        if variables is None:
            variables = ['altitude', 'airspeed', 'euler_angles']

        n_plots = len(variables)
        fig, axes = plt.subplots(n_plots, 1, figsize=(10, 4 * n_plots))
        if n_plots == 1:
            axes = [axes]

        for ax, var in zip(axes, variables):
            series = self.get_time_series(var)
            if series is None:
                continue

            time = series['time']
            data = series['data']

            if var == 'altitude':
                ax.plot(time, data)
                ax.set_ylabel('Altitude (m)')
                ax.set_title('Altitude over Time')
            elif var == 'airspeed':
                ax.plot(time, data)
                ax.set_ylabel('Airspeed (m/s)')
                ax.set_title('Airspeed over Time')
            elif var == 'euler_angles':
                ax.plot(time, data[:, 0], label='Roll (φ)')
                ax.plot(time, data[:, 1], label='Pitch (θ)')
                ax.plot(time, data[:, 2], label='Yaw (ψ)')
                ax.set_ylabel('Angle (deg)')
                ax.set_title('Euler Angles over Time')
                ax.legend()
            elif var == 'velocity':
                ax.plot(time, data[:, 0], label='u')
                ax.plot(time, data[:, 1], label='v')
                ax.plot(time, data[:, 2], label='w')
                ax.set_ylabel('Velocity (m/s)')
                ax.set_title('Body Velocities over Time')
                ax.legend()
            elif var == 'angular_velocity':
                ax.plot(time, np.rad2deg(data[:, 0]), label='p')
                ax.plot(time, np.rad2deg(data[:, 1]), label='q')
                ax.plot(time, np.rad2deg(data[:, 2]), label='r')
                ax.set_ylabel('Angular Velocity (deg/s)')
                ax.set_title('Angular Velocities over Time')
                ax.legend()
            elif var == 'alpha':
                ax.plot(time, data)
                ax.set_ylabel('Angle of Attack (deg)')
                ax.set_title('Angle of Attack over Time')
            elif var == 'beta':
                ax.plot(time, data)
                ax.set_ylabel('Sideslip Angle (deg)')
                ax.set_title('Sideslip Angle over Time')
            elif var == 'position':
                ax.plot(time, data[:, 0], label='x_E')
                ax.plot(time, data[:, 1], label='y_E')
                ax.set_ylabel('Position (m)')
                ax.set_title('Horizontal Position over Time')
                ax.legend()

            ax.set_xlabel('Time (s)')
            ax.grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"图片已保存到: {save_path}")

        if show:
            plt.show()

    def plot_3d_trajectory(
        self,
        save_path: Optional[str] = None,
        show: bool = True
    ):
        """绘制三维飞行轨迹"""
        if self.result is None:
            print("请先运行模拟")
            return

        trajectory = self.get_trajectory()

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        x = trajectory[:, 0]
        y = trajectory[:, 1]
        z = -trajectory[:, 2]  # 转换为高度

        ax.plot(x, y, z, 'b-', linewidth=1.5)
        ax.scatter(x[0], y[0], z[0], c='g', s=100, label='Start')
        ax.scatter(x[-1], y[-1], z[-1], c='r', s=100, label='End')

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Altitude (m)')
        ax.set_title('3D Flight Trajectory')
        ax.legend()

        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"图片已保存到: {save_path}")

        if show:
            plt.show()


def run_quick_simulation(
    duration: float = 60.0,
    dt: float = 0.01,
    initial_velocity: float = 50.0,
    initial_altitude: float = 1000.0,
    throttle: float = 0.5,
    elevator_deg: float = 0.0,
    aileron_deg: float = 0.0,
    rudder_deg: float = 0.0,
    plot: bool = True
) -> SimulationResult:
    """
    快速运行一个简单的模拟

    Args:
        duration: 模拟时长 (s)
        dt: 时间步长 (s)
        initial_velocity: 初始速度 (m/s)
        initial_altitude: 初始高度 (m)
        throttle: 油门 (0-1)
        elevator_deg: 升降舵偏角 (度)
        aileron_deg: 副翼偏角 (度)
        rudder_deg: 方向舵偏角 (度)
        plot: 是否绘图

    Returns:
        SimulationResult对象
    """
    # 设置初始状态
    config = SimulationConfig(
        dt=dt,
        t_final=duration,
        initial_state=np.array([
            initial_velocity, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, -initial_altitude,
            0.0, 0.0, 0.0
        ])
    )

    # 设置控制输入
    inputs = ControlInputs(
        throttle=throttle,
        delta_e=np.deg2rad(elevator_deg),
        delta_a=np.deg2rad(aileron_deg),
        delta_r=np.deg2rad(rudder_deg)
    )

    # 创建并运行模拟
    sim = FlightSimulation(config=config, use_simple_aero=True)
    result = sim.run(control_inputs=inputs)

    if plot:
        sim.plot_results()

    return result
