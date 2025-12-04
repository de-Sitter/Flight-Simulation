"""
simulation 模块的单元测试
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.parameters import (
    AircraftParameters, EnvironmentParameters, AeroCoefficients,
    ControlInputs, SimulationConfig, StateIndex
)
from src.simulation import (
    FlightSimulation, FlightState, run_quick_simulation
)


class TestFlightState:
    """飞行状态测试"""

    def test_from_state_vector_level_flight(self):
        """测试从状态向量创建飞行状态（平飞）"""
        state = np.array([
            50.0, 0.0, 0.0,    # u, v, w
            0.0, 0.0, 0.0,     # p, q, r
            1000.0, 500.0, -1000.0,  # x, y, z
            0.0, 0.0, 0.0      # phi, theta, psi
        ])

        flight_state = FlightState.from_state_vector(state, t=10.0)

        assert flight_state.time == 10.0
        assert flight_state.airspeed == pytest.approx(50.0, rel=0.01)
        assert flight_state.altitude == pytest.approx(1000.0, rel=0.01)
        assert flight_state.alpha_deg == pytest.approx(0.0, abs=1.0)
        assert flight_state.beta_deg == pytest.approx(0.0, abs=1.0)

    def test_from_state_vector_with_angles(self):
        """测试从带姿态角的状态向量创建飞行状态"""
        phi = np.deg2rad(10.0)
        theta = np.deg2rad(5.0)
        psi = np.deg2rad(45.0)

        state = np.array([
            50.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, -1000.0,
            phi, theta, psi
        ])

        flight_state = FlightState.from_state_vector(state)

        assert flight_state.roll_deg == pytest.approx(10.0, abs=0.1)
        assert flight_state.pitch_deg == pytest.approx(5.0, abs=0.1)
        assert flight_state.yaw_deg == pytest.approx(45.0, abs=0.1)

    def test_from_state_vector_with_aoa(self):
        """测试从带迎角的状态向量创建飞行状态"""
        # w/u = tan(alpha), 设alpha=5度
        alpha_rad = np.deg2rad(5.0)
        u = 50.0
        w = u * np.tan(alpha_rad)

        state = np.array([
            u, 0.0, w,
            0.0, 0.0, 0.0,
            0.0, 0.0, -1000.0,
            0.0, 0.0, 0.0
        ])

        flight_state = FlightState.from_state_vector(state)

        assert flight_state.alpha_deg == pytest.approx(5.0, abs=0.5)

    def test_from_state_vector_with_sideslip(self):
        """测试从带侧滑角的状态向量创建飞行状态"""
        # beta = arcsin(v/V)
        beta_rad = np.deg2rad(3.0)
        V = 50.0
        v = V * np.sin(beta_rad)
        u = np.sqrt(V**2 - v**2)

        state = np.array([
            u, v, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, -1000.0,
            0.0, 0.0, 0.0
        ])

        flight_state = FlightState.from_state_vector(state)

        assert flight_state.beta_deg == pytest.approx(3.0, abs=0.5)


class TestFlightSimulation:
    """飞行模拟类测试"""

    @pytest.fixture
    def simulation(self):
        """创建默认模拟实例"""
        config = SimulationConfig(dt=0.01, t_final=10.0)
        return FlightSimulation(config=config, use_simple_aero=True)

    def test_simulation_creation(self, simulation):
        """测试模拟实例创建"""
        assert simulation.aircraft is not None
        assert simulation.environment is not None
        assert simulation.aero_coefficients is not None
        assert simulation.config is not None
        assert simulation.solver is not None

    def test_run_basic_simulation(self, simulation):
        """测试基本模拟运行"""
        inputs = ControlInputs(throttle=0.5, delta_e=np.deg2rad(-5.0))
        result = simulation.run(control_inputs=inputs, verbose=False)

        assert result is not None
        assert simulation.result is not None
        assert len(result.time) > 0

    def test_run_with_ground_collision(self):
        """测试地面碰撞检测"""
        config = SimulationConfig(
            dt=0.01,
            t_final=100.0,
            initial_state=np.array([
                30.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
                0.0, 0.0, -50.0,  # 只有50m高度
                0.0, 0.1, 0.0     # 稍微俯冲
            ])
        )
        sim = FlightSimulation(config=config, use_simple_aero=True)

        result = sim.run(
            control_inputs=ControlInputs(throttle=0.0),
            enable_ground_collision=True,
            verbose=False
        )

        assert result.terminated_early
        assert "ground_collision" in result.termination_reason

    def test_get_state_at_time(self, simulation):
        """测试获取指定时刻的状态"""
        inputs = ControlInputs(throttle=0.5, delta_e=np.deg2rad(-5.0))
        simulation.run(control_inputs=inputs, verbose=False)

        state = simulation.get_state_at_time(5.0)

        assert state is not None
        assert state.time == pytest.approx(5.0, abs=0.1)

    def test_get_trajectory(self, simulation):
        """测试获取轨迹"""
        inputs = ControlInputs(throttle=0.5, delta_e=np.deg2rad(-5.0))
        simulation.run(control_inputs=inputs, verbose=False)

        trajectory = simulation.get_trajectory()

        assert trajectory is not None
        assert trajectory.shape[1] == 3  # x, y, z

    def test_get_time_series_altitude(self, simulation):
        """测试获取高度时间序列"""
        inputs = ControlInputs(throttle=0.5, delta_e=np.deg2rad(-5.0))
        simulation.run(control_inputs=inputs, verbose=False)

        series = simulation.get_time_series('altitude')

        assert series is not None
        assert 'time' in series
        assert 'data' in series
        assert len(series['time']) == len(series['data'])

    def test_get_time_series_airspeed(self, simulation):
        """测试获取空速时间序列"""
        inputs = ControlInputs(throttle=0.5, delta_e=np.deg2rad(-5.0))
        simulation.run(control_inputs=inputs, verbose=False)

        series = simulation.get_time_series('airspeed')

        assert series is not None
        # 空速应该始终为正
        assert np.all(series['data'] >= 0)

    def test_get_time_series_euler_angles(self, simulation):
        """测试获取欧拉角时间序列"""
        inputs = ControlInputs(throttle=0.5, delta_e=np.deg2rad(-5.0))
        simulation.run(control_inputs=inputs, verbose=False)

        series = simulation.get_time_series('euler_angles')

        assert series is not None
        assert series['data'].shape[1] == 3  # phi, theta, psi

    def test_get_time_series_invalid(self, simulation):
        """测试获取无效变量"""
        inputs = ControlInputs(throttle=0.5)
        simulation.run(control_inputs=inputs, verbose=False)

        series = simulation.get_time_series('invalid_variable')
        assert series is None

    def test_run_with_input_function(self, simulation):
        """测试时变控制输入"""
        def input_func(t, X):
            # 正弦变化的油门
            return ControlInputs(
                throttle=0.5 + 0.1 * np.sin(t),
                delta_e=np.deg2rad(-5.0)
            )

        result = simulation.run(input_function=input_func, verbose=False)

        assert result is not None
        assert len(result.time) > 0


class TestFlightSimulationWithCustomParameters:
    """使用自定义参数的飞行模拟测试"""

    def test_custom_aircraft_parameters(self):
        """测试自定义飞机参数"""
        aircraft = AircraftParameters(
            mass=2000.0,
            S_ref=20.0,
            T_max=15000.0
        )
        config = SimulationConfig(dt=0.01, t_final=5.0)

        sim = FlightSimulation(aircraft=aircraft, config=config, use_simple_aero=True)

        assert sim.aircraft.mass == 2000.0
        assert sim.aircraft.S_ref == 20.0

    def test_custom_environment_parameters(self):
        """测试自定义环境参数"""
        env = EnvironmentParameters(rho=1.0, g=10.0)
        config = SimulationConfig(dt=0.01, t_final=5.0)

        sim = FlightSimulation(environment=env, config=config, use_simple_aero=True)

        assert sim.environment.rho == 1.0
        assert sim.environment.g == 10.0

    def test_custom_aero_coefficients(self):
        """测试自定义气动系数"""
        aero = AeroCoefficients(CL0=0.3, CL_alpha=6.0)
        config = SimulationConfig(dt=0.01, t_final=5.0)

        sim = FlightSimulation(
            aero_coefficients=aero, config=config, use_simple_aero=True
        )

        assert sim.aero_coefficients.CL0 == 0.3
        assert sim.aero_coefficients.CL_alpha == 6.0


class TestRunQuickSimulation:
    """快速模拟函数测试"""

    def test_quick_simulation_default(self):
        """测试默认快速模拟"""
        result = run_quick_simulation(
            duration=5.0,
            dt=0.01,
            plot=False
        )

        assert result is not None
        assert len(result.time) > 0

    def test_quick_simulation_custom_params(self):
        """测试自定义参数快速模拟"""
        result = run_quick_simulation(
            duration=10.0,
            dt=0.02,
            initial_velocity=60.0,
            initial_altitude=2000.0,
            throttle=0.7,
            elevator_deg=-3.0,
            plot=False
        )

        assert result is not None

        # 验证初始条件
        initial_state = result.states[0]
        assert initial_state[0] == pytest.approx(60.0, rel=0.01)
        assert -initial_state[8] == pytest.approx(2000.0, rel=0.01)


class TestSimulationPhysicalBehavior:
    """模拟物理行为测试"""

    def test_gravity_causes_descent_no_thrust(self):
        """测试无推力时飞机会下降（势能转换）"""
        config = SimulationConfig(
            dt=0.01,
            t_final=10.0,
            initial_state=np.array([
                50.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
                0.0, 0.0, -1000.0,
                0.0, 0.0, 0.0
            ])
        )

        sim = FlightSimulation(config=config, use_simple_aero=True)
        result = sim.run(
            control_inputs=ControlInputs(throttle=0.0),
            enable_ground_collision=False,
            verbose=False
        )

        initial_altitude = -result.states[0, 8]
        final_altitude = -result.states[-1, 8]

        # 无推力时，飞机会下降（势能转换为动能或被阻力消耗）
        assert final_altitude < initial_altitude, \
            f"高度应该降低: 初始={initial_altitude:.1f}, 最终={final_altitude:.1f}"

    def test_thrust_maintains_altitude(self):
        """测试适当推力可以维持高度"""
        config = SimulationConfig(
            dt=0.01,
            t_final=10.0,
            initial_state=np.array([
                50.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
                0.0, 0.0, -1000.0,
                0.0, 0.0, 0.0
            ])
        )

        sim = FlightSimulation(config=config, use_simple_aero=True)

        # 使用适当的推力和升降舵
        result = sim.run(
            control_inputs=ControlInputs(throttle=0.5, delta_e=np.deg2rad(-5.0)),
            enable_ground_collision=False,
            verbose=False
        )

        initial_altitude = -result.states[0, 8]
        final_altitude = -result.states[-1, 8]

        # 有适当推力时，高度变化不应太大
        altitude_change = abs(final_altitude - initial_altitude)
        assert altitude_change < 500, f"高度变化过大: {altitude_change}m"

    def test_elevator_changes_pitch(self):
        """测试升降舵改变俯仰角"""
        config = SimulationConfig(
            dt=0.01,
            t_final=5.0,
            initial_state=np.array([
                50.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
                0.0, 0.0, -1000.0,
                0.0, 0.0, 0.0  # 初始俯仰角为0
            ])
        )

        sim = FlightSimulation(config=config, use_simple_aero=True)

        # 向下偏转升降舵（正偏角）
        result = sim.run(
            control_inputs=ControlInputs(throttle=0.5, delta_e=np.deg2rad(5.0)),
            enable_ground_collision=False,
            verbose=False
        )

        initial_pitch = result.states[0, 10]
        final_pitch = result.states[-1, 10]

        # 俯仰角应该有变化
        assert abs(final_pitch - initial_pitch) > 0.01

    def test_aileron_causes_roll(self):
        """测试副翼导致滚转"""
        config = SimulationConfig(
            dt=0.01,
            t_final=5.0,
            initial_state=np.array([
                50.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
                0.0, 0.0, -1000.0,
                0.0, 0.0, 0.0  # 初始滚转角为0
            ])
        )

        sim = FlightSimulation(config=config, use_simple_aero=True)

        # 偏转副翼
        result = sim.run(
            control_inputs=ControlInputs(
                throttle=0.5,
                delta_e=np.deg2rad(-5.0),
                delta_a=np.deg2rad(5.0)
            ),
            enable_ground_collision=False,
            verbose=False
        )

        initial_roll = result.states[0, 9]
        final_roll = result.states[-1, 9]

        # 滚转角应该有变化
        assert abs(final_roll - initial_roll) > 0.01


class TestSimulationNoResultBeforeRun:
    """运行前无结果测试"""

    def test_get_trajectory_before_run(self):
        """测试运行前获取轨迹"""
        config = SimulationConfig(dt=0.01, t_final=5.0)
        sim = FlightSimulation(config=config)

        trajectory = sim.get_trajectory()
        assert trajectory is None

    def test_get_state_before_run(self):
        """测试运行前获取状态"""
        config = SimulationConfig(dt=0.01, t_final=5.0)
        sim = FlightSimulation(config=config)

        state = sim.get_state_at_time(0.0)
        assert state is None

    def test_get_time_series_before_run(self):
        """测试运行前获取时间序列"""
        config = SimulationConfig(dt=0.01, t_final=5.0)
        sim = FlightSimulation(config=config)

        series = sim.get_time_series('altitude')
        assert series is None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
