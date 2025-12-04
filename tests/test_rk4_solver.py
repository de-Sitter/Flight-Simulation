"""
rk4_solver 模块的单元测试
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.parameters import (
    AircraftParameters, EnvironmentParameters, AeroCoefficients,
    ControlInputs, StateIndex
)
from src.rk4_solver import (
    RK4Solver, SimulationResult,
    rotation_matrix_body_to_inertial, angular_rate_to_euler_rate_matrix,
    create_rk4_solver, ground_collision_condition, stall_condition,
    altitude_limit_condition
)


class TestRotationMatrix:
    """旋转矩阵测试"""

    def test_identity_rotation(self):
        """测试零欧拉角时的单位旋转"""
        R = rotation_matrix_body_to_inertial(0.0, 0.0, 0.0)
        np.testing.assert_array_almost_equal(R, np.eye(3))

    def test_rotation_orthogonality(self):
        """测试旋转矩阵正交性"""
        phi, theta, psi = 0.3, 0.2, 0.5
        R = rotation_matrix_body_to_inertial(phi, theta, psi)

        # R * R^T = I
        product = R @ R.T
        np.testing.assert_array_almost_equal(product, np.eye(3))

    def test_rotation_determinant(self):
        """测试旋转矩阵行列式为1"""
        phi, theta, psi = 0.3, 0.2, 0.5
        R = rotation_matrix_body_to_inertial(phi, theta, psi)

        det = np.linalg.det(R)
        assert det == pytest.approx(1.0, abs=1e-10)

    def test_pure_roll(self):
        """测试纯滚转"""
        phi = np.pi / 4  # 45度滚转
        R = rotation_matrix_body_to_inertial(phi, 0.0, 0.0)

        # 机体x轴应保持不变
        assert R[0, 0] == pytest.approx(1.0, abs=1e-10)

        # y和z方向应混合
        assert R[1, 1] == pytest.approx(np.cos(phi), abs=1e-10)
        assert R[2, 2] == pytest.approx(np.cos(phi), abs=1e-10)

    def test_pure_pitch(self):
        """测试纯俯仰"""
        theta = np.pi / 6  # 30度俯仰
        R = rotation_matrix_body_to_inertial(0.0, theta, 0.0)

        # 机体y轴应保持不变
        assert R[1, 1] == pytest.approx(1.0, abs=1e-10)

    def test_pure_yaw(self):
        """测试纯偏航"""
        psi = np.pi / 3  # 60度偏航
        R = rotation_matrix_body_to_inertial(0.0, 0.0, psi)

        # 机体z轴应保持不变
        assert R[2, 2] == pytest.approx(1.0, abs=1e-10)

    def test_velocity_transformation(self):
        """测试速度变换"""
        # 纯俯仰30度
        theta = np.pi / 6
        R = rotation_matrix_body_to_inertial(0.0, theta, 0.0)

        # 机体坐标系速度 [50, 0, 0]
        V_body = np.array([50.0, 0.0, 0.0])

        # 转换到惯性系
        V_inertial = R @ V_body

        # 期望：x方向减小，z方向增加（向下）
        assert V_inertial[0] == pytest.approx(50 * np.cos(theta), rel=0.01)
        assert V_inertial[2] == pytest.approx(-50 * np.sin(theta), rel=0.01)


class TestAngularRateMatrix:
    """角速度转换矩阵测试"""

    def test_identity_at_zero_angles(self):
        """测试零角度时的单位矩阵"""
        T = angular_rate_to_euler_rate_matrix(0.0, 0.0)

        # 第一列应为 [1, 0, 0]
        assert T[0, 0] == pytest.approx(1.0, abs=1e-10)
        assert T[1, 0] == pytest.approx(0.0, abs=1e-10)
        assert T[2, 0] == pytest.approx(0.0, abs=1e-10)

    def test_singularity_protection(self):
        """测试万向锁奇异性保护"""
        # 俯仰角接近90度
        T = angular_rate_to_euler_rate_matrix(0.0, np.pi / 2 - 0.001)

        # 应该不会产生无穷大
        assert np.all(np.isfinite(T))

    def test_pure_roll_rate(self):
        """测试纯滚转角速度"""
        T = angular_rate_to_euler_rate_matrix(0.0, 0.0)
        omega = np.array([1.0, 0.0, 0.0])  # p=1, q=0, r=0

        euler_rate = T @ omega

        # 应该只有滚转角变化率
        assert euler_rate[0] == pytest.approx(1.0, abs=1e-10)  # phi_dot
        assert euler_rate[1] == pytest.approx(0.0, abs=1e-10)  # theta_dot
        assert euler_rate[2] == pytest.approx(0.0, abs=1e-10)  # psi_dot


class TestRK4Solver:
    """RK4求解器测试"""

    @pytest.fixture
    def solver(self):
        """创建默认求解器"""
        return create_rk4_solver(simple_aero=True)

    @pytest.fixture
    def initial_state(self):
        """创建初始状态"""
        return np.array([
            50.0, 0.0, 0.0,    # u, v, w
            0.0, 0.0, 0.0,     # p, q, r
            0.0, 0.0, -1000.0, # x, y, z
            0.0, 0.0, 0.0      # phi, theta, psi
        ])

    def test_solver_creation(self, solver):
        """测试求解器创建"""
        assert isinstance(solver, RK4Solver)
        assert solver.aircraft is not None
        assert solver.env is not None
        assert solver.aero_model is not None

    def test_compute_derivative_shape(self, solver, initial_state):
        """测试导数向量形状"""
        inputs = ControlInputs(throttle=0.5)
        X_dot = solver.compute_derivative(initial_state, inputs)

        assert X_dot.shape == (12,)
        assert np.all(np.isfinite(X_dot))

    def test_compute_derivative_gravity_effect(self, solver):
        """测试重力效应"""
        # 零速度、水平姿态
        state = np.zeros(12)
        state[8] = -1000.0  # 高度1000m

        inputs = ControlInputs(throttle=0.0)
        X_dot = solver.compute_derivative(state, inputs)

        # w_dot应该为正（重力使飞机向下加速）
        # 在机体坐标系中，重力分量为 [0, 0, M*g]
        g = solver.env.g
        expected_w_dot = g  # 向下加速
        assert X_dot[2] == pytest.approx(expected_w_dot, rel=0.1)

    def test_single_step(self, solver, initial_state):
        """测试单步积分"""
        inputs = ControlInputs(throttle=0.5, delta_e=np.deg2rad(-5.0))
        dt = 0.01

        X_new = solver.step(initial_state, inputs, dt)

        assert X_new.shape == (12,)
        assert np.all(np.isfinite(X_new))

        # 状态应该有所变化
        assert not np.allclose(X_new, initial_state)

    def test_angle_normalization(self, solver):
        """测试角度归一化"""
        # 创建角度超出范围的状态
        state = np.zeros(12)
        state[8] = -1000.0
        state[9] = 2 * np.pi + 0.5  # phi超出范围
        state[10] = -2 * np.pi - 0.3  # theta超出范围

        inputs = ControlInputs()
        dt = 0.01

        X_new = solver.step(state, inputs, dt)

        # 欧拉角应在 [-pi, pi] 范围内
        assert -np.pi <= X_new[9] <= np.pi
        assert -np.pi <= X_new[10] <= np.pi
        assert -np.pi <= X_new[11] <= np.pi

    def test_solve_basic(self, solver, initial_state):
        """测试基本求解"""
        inputs = ControlInputs(throttle=0.5, delta_e=np.deg2rad(-5.0))

        result = solver.solve(
            X_initial=initial_state,
            dt=0.01,
            n_steps=100,
            inputs=inputs
        )

        assert isinstance(result, SimulationResult)
        assert result.states.shape[0] == 101  # n_steps + 1
        assert result.states.shape[1] == 12
        assert len(result.time) == 101

    def test_solve_with_stop_condition(self, solver):
        """测试带终止条件的求解"""
        # 从低高度开始，飞机应该很快触地
        initial_state = np.array([
            50.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, -50.0,  # 只有50m高度
            0.0, 0.1, 0.0     # 带俯仰角
        ])

        inputs = ControlInputs(throttle=0.0)

        result = solver.solve(
            X_initial=initial_state,
            dt=0.01,
            n_steps=10000,
            inputs=inputs,
            stop_conditions=[ground_collision_condition]
        )

        assert result.terminated_early
        assert "ground_collision" in result.termination_reason

    def test_solve_energy_conservation(self, solver):
        """测试能量近似守恒（无阻力时）"""
        # 这是一个定性测试，真实情况有阻力所以能量会减少
        initial_state = np.array([
            50.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, -1000.0,
            0.0, 0.0, 0.0
        ])

        # 使用足够的推力维持飞行
        inputs = ControlInputs(throttle=0.5, delta_e=np.deg2rad(-5.0))

        result = solver.solve(
            X_initial=initial_state,
            dt=0.01,
            n_steps=1000,
            inputs=inputs
        )

        # 飞机不应该在短时间内坠毁
        final_altitude = -result.states[-1, 8]
        assert final_altitude > 0, "飞机不应该触地"

    def test_solve_with_input_function(self, solver, initial_state):
        """测试时变输入函数"""
        def input_function(t, X):
            # 随时间变化的控制输入
            return ControlInputs(
                throttle=0.5 + 0.1 * np.sin(t),
                delta_e=np.deg2rad(-5.0)
            )

        result = solver.solve(
            X_initial=initial_state,
            dt=0.01,
            n_steps=100,
            inputs=ControlInputs(),
            input_function=input_function
        )

        assert result.states.shape[0] == 101


class TestStopConditions:
    """终止条件测试"""

    def test_ground_collision_condition(self):
        """测试地面碰撞条件"""
        # 高于地面
        state = np.zeros(12)
        state[8] = -100.0  # z=-100，高度100m
        should_stop, _ = ground_collision_condition(state, 0.0)
        assert not should_stop

        # 触地
        state[8] = 1.0  # z=1，低于地面
        should_stop, reason = ground_collision_condition(state, 5.0)
        assert should_stop
        assert "ground_collision" in reason

    def test_stall_condition(self):
        """测试失速条件"""
        state = np.zeros(12)
        state[8] = -1000.0

        # 正常速度
        state[0] = 50.0
        should_stop, _ = stall_condition(state, 0.0, min_speed=20.0)
        assert not should_stop

        # 失速速度
        state[0] = 15.0
        should_stop, reason = stall_condition(state, 5.0, min_speed=20.0)
        assert should_stop
        assert "stall" in reason

    def test_altitude_limit_condition(self):
        """测试高度限制条件"""
        state = np.zeros(12)

        # 正常高度
        state[8] = -5000.0  # 5000m
        should_stop, _ = altitude_limit_condition(state, 0.0, max_altitude=15000.0)
        assert not should_stop

        # 超过限制
        state[8] = -20000.0  # 20000m
        should_stop, reason = altitude_limit_condition(state, 5.0, max_altitude=15000.0)
        assert should_stop
        assert "altitude_limit" in reason


class TestCreateRK4Solver:
    """RK4求解器工厂函数测试"""

    def test_create_default_solver(self):
        """测试创建默认求解器"""
        solver = create_rk4_solver()
        assert isinstance(solver, RK4Solver)

    def test_create_solver_with_custom_params(self):
        """测试使用自定义参数创建求解器"""
        aircraft = AircraftParameters(mass=2000.0)
        env = EnvironmentParameters(rho=1.0)

        solver = create_rk4_solver(aircraft=aircraft, environment=env)

        assert solver.aircraft.mass == 2000.0
        assert solver.env.rho == 1.0

    def test_create_solver_simple_vs_full(self):
        """测试简化模型和完整模型求解器"""
        solver_simple = create_rk4_solver(simple_aero=True)
        solver_full = create_rk4_solver(simple_aero=False)

        # 两者应该都能正常工作
        state = np.array([
            50.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, -1000.0,
            0.0, 0.0, 0.0
        ])
        inputs = ControlInputs()

        X_dot_simple = solver_simple.compute_derivative(state, inputs)
        X_dot_full = solver_full.compute_derivative(state, inputs)

        assert np.all(np.isfinite(X_dot_simple))
        assert np.all(np.isfinite(X_dot_full))


class TestSimulationResult:
    """模拟结果测试"""

    def test_simulation_result_attributes(self):
        """测试模拟结果属性"""
        time = np.linspace(0, 10, 101)
        states = np.zeros((101, 12))

        result = SimulationResult(
            time=time,
            states=states,
            terminated_early=False,
            termination_reason="completed",
            termination_time=10.0
        )

        assert len(result.time) == 101
        assert result.states.shape == (101, 12)
        assert not result.terminated_early
        assert result.termination_reason == "completed"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
