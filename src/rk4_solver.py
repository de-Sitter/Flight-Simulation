"""
四阶龙格-库塔(RK4)数值积分器模块

该模块实现了用于求解六自由度(6DOF)飞行动力学方程的数值积分器。

主要功能：
1. RK4积分方法的实现
2. 坐标变换工具函数
3. 状态向量的导数计算
"""

import numpy as np
from typing import Callable, Tuple, Optional, List
from dataclasses import dataclass

from .parameters import (
    AircraftParameters, EnvironmentParameters, AeroCoefficients,
    ControlInputs, StateIndex
)
from .aero_model_prototype import AeroModel, create_aero_model


def rotation_matrix_body_to_inertial(phi: float, theta: float, psi: float) -> np.ndarray:
    """
    计算机体坐标系到惯性坐标系的旋转矩阵 R (Body-to-Inertial)

    使用ZYX欧拉角顺序：先绕Z轴旋转psi（偏航），再绕Y轴旋转theta（俯仰），
    最后绕X轴旋转phi（滚转）。

    Args:
        phi: 滚转角 (rad)
        theta: 俯仰角 (rad)
        psi: 偏航角 (rad)

    Returns:
        3x3旋转矩阵
    """
    c_p, s_p = np.cos(phi), np.sin(phi)
    c_t, s_t = np.cos(theta), np.sin(theta)
    c_s, s_s = np.cos(psi), np.sin(psi)

    R = np.array([
        [c_t * c_s, s_p * s_t * c_s - c_p * s_s, c_p * s_t * c_s + s_p * s_s],
        [c_t * s_s, s_p * s_t * s_s + c_p * c_s, c_p * s_t * s_s - s_p * c_s],
        [-s_t, s_p * c_t, c_p * c_t]
    ])
    return R


def angular_rate_to_euler_rate_matrix(phi: float, theta: float) -> np.ndarray:
    """
    计算角速度到欧拉角变化率的转换矩阵 T

    该矩阵将机体坐标系的角速度[p, q, r]转换为欧拉角变化率[phi_dot, theta_dot, psi_dot]

    注意：当theta接近±90度时存在奇异性（万向锁）

    Args:
        phi: 滚转角 (rad)
        theta: 俯仰角 (rad)

    Returns:
        3x3转换矩阵
    """
    c_p, s_p = np.cos(phi), np.sin(phi)
    c_t = np.cos(theta)

    # 防止除零（万向锁保护）
    if abs(c_t) < 1e-10:
        c_t = 1e-10 * np.sign(c_t) if c_t != 0 else 1e-10

    t_t = np.tan(theta)

    T = np.array([
        [1.0, s_p * t_t, c_p * t_t],
        [0.0, c_p, -s_p],
        [0.0, s_p / c_t, c_p / c_t]
    ])
    return T


@dataclass
class SimulationResult:
    """模拟结果数据类"""
    time: np.ndarray           # 时间数组
    states: np.ndarray         # 状态历史 (N+1, 12)
    terminated_early: bool     # 是否提前终止
    termination_reason: str    # 终止原因
    termination_time: float    # 终止时间


class RK4Solver:
    """
    四阶龙格-库塔求解器

    用于求解六自由度飞行动力学方程组。
    """

    def __init__(
        self,
        aircraft: AircraftParameters,
        environment: EnvironmentParameters,
        aero_model: AeroModel
    ):
        """
        初始化求解器

        Args:
            aircraft: 飞机参数
            environment: 环境参数
            aero_model: 气动模型
        """
        self.aircraft = aircraft
        self.env = environment
        self.aero_model = aero_model

    def compute_derivative(
        self,
        X: np.ndarray,
        inputs: ControlInputs
    ) -> np.ndarray:
        """
        计算状态向量的时间导数 X_dot = f(X, inputs)

        六自由度运动方程：
        - 力方程（牛顿第二定律）
        - 力矩方程（欧拉方程）
        - 运动学方程（位置和姿态变化）

        Args:
            X: 状态向量 [u, v, w, p, q, r, x_E, y_E, z_E, phi, theta, psi]
            inputs: 控制输入

        Returns:
            状态导数向量 X_dot
        """
        # 解包状态变量
        u, v, w = X[StateIndex.VELOCITY]
        p, q, r = X[StateIndex.ANGULAR_VELOCITY]
        x_E, y_E, z_E = X[StateIndex.POSITION]
        phi, theta, psi = X[StateIndex.EULER_ANGLES]

        V_body = np.array([u, v, w])
        omega_body = np.array([p, q, r])

        # 计算高度（z_E向下为正，所以高度是-z_E）
        altitude = -z_E

        # 计算气动力和力矩
        aero_forces = self.aero_model.compute_forces_and_moments(
            X,
            inputs.delta_e, inputs.delta_a, inputs.delta_r,
            altitude
        )
        F_A = aero_forces.F_A
        M_A = aero_forces.M_A

        # 推力（假设沿机体X轴）
        T = self.aircraft.T_max * inputs.throttle
        F_T = np.array([T, 0.0, 0.0])

        # 重力（从惯性系转换到机体系）
        R = rotation_matrix_body_to_inertial(phi, theta, psi)
        F_G_inertial = np.array([0.0, 0.0, self.aircraft.mass * self.env.g])
        F_G = R.T @ F_G_inertial  # R.T 是 R^(-1)

        # 总力和总力矩
        F_Total = F_A + F_T + F_G
        M_Total = M_A

        # 速度变化率（机体加速度）
        # dV/dt = F/m - omega × V
        V_dot_body = F_Total / self.aircraft.mass - np.cross(omega_body, V_body)

        # 角速度变化率（角加速度）
        # I * d(omega)/dt = M - omega × (I * omega)
        I = self.aircraft.inertia_matrix
        I_inv = self.aircraft.inertia_matrix_inv
        angular_momentum = I @ omega_body
        omega_dot_body = I_inv @ (M_Total - np.cross(omega_body, angular_momentum))

        # 惯性位置变化率
        # dP/dt = R * V_body
        P_dot_inertial = R @ V_body

        # 欧拉角变化率
        # d(Theta)/dt = T * omega_body
        T_matrix = angular_rate_to_euler_rate_matrix(phi, theta)
        Theta_dot = T_matrix @ omega_body

        # 组装导数向量
        X_dot = np.concatenate([
            V_dot_body,      # [u_dot, v_dot, w_dot]
            omega_dot_body,  # [p_dot, q_dot, r_dot]
            P_dot_inertial,  # [x_dot_E, y_dot_E, z_dot_E]
            Theta_dot        # [phi_dot, theta_dot, psi_dot]
        ])

        return X_dot

    def step(
        self,
        X: np.ndarray,
        inputs: ControlInputs,
        dt: float
    ) -> np.ndarray:
        """
        执行一个RK4积分步

        Args:
            X: 当前状态向量
            inputs: 控制输入
            dt: 时间步长

        Returns:
            下一时刻的状态向量
        """
        k1 = self.compute_derivative(X, inputs)
        k2 = self.compute_derivative(X + dt / 2 * k1, inputs)
        k3 = self.compute_derivative(X + dt / 2 * k2, inputs)
        k4 = self.compute_derivative(X + dt * k3, inputs)

        X_new = X + (k1 + 2 * k2 + 2 * k3 + k4) * dt / 6.0

        # 欧拉角归一化：限制在 [-pi, pi] 范围
        X_new[StateIndex.EULER_ANGLES] = self._normalize_angles(
            X_new[StateIndex.EULER_ANGLES]
        )

        return X_new

    def _normalize_angles(self, angles: np.ndarray) -> np.ndarray:
        """将角度归一化到 [-pi, pi] 范围"""
        return (angles + np.pi) % (2 * np.pi) - np.pi

    def solve(
        self,
        X_initial: np.ndarray,
        dt: float,
        n_steps: int,
        inputs: ControlInputs,
        input_function: Optional[Callable[[float, np.ndarray], ControlInputs]] = None,
        stop_conditions: Optional[List[Callable[[np.ndarray, float], Tuple[bool, str]]]] = None
    ) -> SimulationResult:
        """
        执行完整的时间积分求解

        Args:
            X_initial: 初始状态向量
            dt: 时间步长
            n_steps: 积分步数
            inputs: 默认控制输入（当input_function为None时使用）
            input_function: 可选的输入函数 f(t, X) -> ControlInputs
            stop_conditions: 可选的终止条件列表，每个条件是 f(X, t) -> (should_stop, reason)

        Returns:
            SimulationResult对象
        """
        # 初始化存储
        X_history = np.zeros((n_steps + 1, len(X_initial)))
        X_history[0] = X_initial
        X = X_initial.copy()

        terminated_early = False
        termination_reason = "completed"
        termination_time = n_steps * dt

        for i in range(n_steps):
            t = i * dt

            # 获取当前控制输入
            if input_function is not None:
                current_inputs = input_function(t, X)
            else:
                current_inputs = inputs

            # 执行RK4步进
            X = self.step(X, current_inputs, dt)
            X_history[i + 1] = X

            # 检查终止条件
            if stop_conditions is not None:
                for condition in stop_conditions:
                    should_stop, reason = condition(X, t)
                    if should_stop:
                        terminated_early = True
                        termination_reason = reason
                        termination_time = (i + 1) * dt
                        X_history = X_history[:i + 2]
                        break

            if terminated_early:
                break

        # 创建时间数组
        time = np.linspace(0, termination_time, len(X_history))

        return SimulationResult(
            time=time,
            states=X_history,
            terminated_early=terminated_early,
            termination_reason=termination_reason,
            termination_time=termination_time
        )


# 常用终止条件函数
def ground_collision_condition(X: np.ndarray, t: float) -> Tuple[bool, str]:
    """地面碰撞检测"""
    if X[StateIndex.Z_E] > 0.0:
        return True, f"ground_collision at t={t:.2f}s"
    return False, ""


def stall_condition(X: np.ndarray, t: float, min_speed: float = 20.0) -> Tuple[bool, str]:
    """失速检测"""
    V = np.linalg.norm(X[StateIndex.VELOCITY])
    if V < min_speed:
        return True, f"stall (V={V:.1f}m/s) at t={t:.2f}s"
    return False, ""


def altitude_limit_condition(
    X: np.ndarray, t: float,
    max_altitude: float = 15000.0
) -> Tuple[bool, str]:
    """高度限制检测"""
    altitude = -X[StateIndex.Z_E]
    if altitude > max_altitude:
        return True, f"altitude_limit (h={altitude:.0f}m) at t={t:.2f}s"
    return False, ""


def create_rk4_solver(
    aircraft: Optional[AircraftParameters] = None,
    environment: Optional[EnvironmentParameters] = None,
    coefficients: Optional[AeroCoefficients] = None,
    simple_aero: bool = False
) -> RK4Solver:
    """
    创建RK4求解器的工厂函数

    Args:
        aircraft: 飞机参数，为None时使用默认值
        environment: 环境参数，为None时使用默认值
        coefficients: 气动系数，为None时使用默认值
        simple_aero: 是否使用简化气动模型

    Returns:
        RK4Solver实例
    """
    if aircraft is None:
        aircraft = AircraftParameters()
    if environment is None:
        environment = EnvironmentParameters()
    if coefficients is None:
        coefficients = AeroCoefficients()

    aero_model = create_aero_model(aircraft, environment, coefficients, simple=simple_aero)

    return RK4Solver(aircraft, environment, aero_model)
