"""
parameters 模块的单元测试
"""

import pytest
import numpy as np
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.parameters import (
    AircraftParameters, EnvironmentParameters, AeroCoefficients,
    ControlInputs, SimulationConfig, StateIndex, create_default_parameters
)


class TestAircraftParameters:
    """飞机参数测试"""

    def test_default_values(self):
        """测试默认值"""
        params = AircraftParameters()
        assert params.mass == 2000.0
        assert params.S_ref == 20.0
        assert params.c_bar == 1.5
        assert params.T_max == 12000.0

    def test_custom_values(self):
        """测试自定义值"""
        params = AircraftParameters(mass=2000.0, S_ref=20.0)
        assert params.mass == 2000.0
        assert params.S_ref == 20.0

    def test_inertia_matrix(self):
        """测试惯性矩阵计算"""
        params = AircraftParameters(I_xx=100.0, I_yy=200.0, I_zz=300.0, I_xz=0.0)
        I = params.inertia_matrix

        assert I.shape == (3, 3)
        assert I[0, 0] == 100.0
        assert I[1, 1] == 200.0
        assert I[2, 2] == 300.0
        assert I[0, 1] == 0.0
        assert I[0, 2] == 0.0

    def test_inertia_matrix_inverse(self):
        """测试惯性矩阵逆计算"""
        params = AircraftParameters(I_xx=100.0, I_yy=200.0, I_zz=300.0, I_xz=0.0)
        I = params.inertia_matrix
        I_inv = params.inertia_matrix_inv

        # 验证 I * I_inv = I
        product = I @ I_inv
        np.testing.assert_array_almost_equal(product, np.eye(3))

    def test_inertia_matrix_with_cross_term(self):
        """测试带惯性积的惯性矩阵"""
        params = AircraftParameters(I_xx=900.0, I_yy=1500.0, I_zz=2000.0, I_xz=50.0)
        I = params.inertia_matrix

        assert I[0, 2] == -50.0  # -I_xz
        assert I[2, 0] == -50.0  # -I_xz (对称)


class TestEnvironmentParameters:
    """环境参数测试"""

    def test_default_values(self):
        """测试默认值（海平面标准大气）"""
        env = EnvironmentParameters()
        assert env.rho == 1.225
        assert env.g == 9.81

    def test_rho_at_sea_level(self):
        """测试海平面空气密度"""
        env = EnvironmentParameters()
        rho = env.get_rho_at_altitude(0.0)
        assert rho == pytest.approx(1.225, rel=0.01)

    def test_rho_decreases_with_altitude(self):
        """测试空气密度随高度递减"""
        env = EnvironmentParameters()
        rho_0 = env.get_rho_at_altitude(0.0)
        rho_1000 = env.get_rho_at_altitude(1000.0)
        rho_5000 = env.get_rho_at_altitude(5000.0)

        assert rho_1000 < rho_0
        assert rho_5000 < rho_1000

    def test_rho_at_high_altitude(self):
        """测试高空空气密度"""
        env = EnvironmentParameters()
        rho_10000 = env.get_rho_at_altitude(10000.0)

        # 在10000米高度，空气密度约为海平面的30%
        assert rho_10000 < 0.5 * 1.225
        assert rho_10000 > 0.1 * 1.225


class TestAeroCoefficients:
    """气动系数测试"""

    def test_default_values(self):
        """测试默认值"""
        coef = AeroCoefficients()
        assert coef.CL0 == 0.3
        assert coef.CL_alpha == 5.5
        assert coef.CD0 == 0.025

    def test_stability_derivatives_signs(self):
        """测试稳定性导数符号（物理合理性）"""
        coef = AeroCoefficients()

        # 俯仰静稳定性：CM_alpha应为负
        assert coef.CM_alpha < 0

        # 航向静稳定性：Cn_beta应为正
        assert coef.Cn_beta > 0

        # 横向静稳定性：Cl_beta应为负
        assert coef.Cl_beta < 0

        # 侧力对侧滑角：CY_beta应为负
        assert coef.CY_beta < 0


class TestControlInputs:
    """控制输入测试"""

    def test_default_values(self):
        """测试默认值"""
        inputs = ControlInputs()
        assert inputs.throttle == 0.5
        assert inputs.delta_e == 0.0
        assert inputs.delta_a == 0.0
        assert inputs.delta_r == 0.0

    def test_throttle_clipping(self):
        """测试油门限幅"""
        inputs = ControlInputs(throttle=1.5)
        assert inputs.throttle == 1.0

        inputs = ControlInputs(throttle=-0.5)
        assert inputs.throttle == 0.0

    def test_control_surface_clipping(self):
        """测试控制面偏转限幅"""
        max_deflection = np.deg2rad(30.0)

        # 测试升降舵
        inputs = ControlInputs(delta_e=1.0)  # 1 rad ≈ 57 deg
        assert inputs.delta_e == pytest.approx(max_deflection, rel=0.01)

        inputs = ControlInputs(delta_e=-1.0)
        assert inputs.delta_e == pytest.approx(-max_deflection, rel=0.01)

    def test_to_tuple(self):
        """测试转换为元组"""
        inputs = ControlInputs(throttle=0.8, delta_e=0.1, delta_a=0.05, delta_r=-0.05)
        t = inputs.to_tuple()

        assert len(t) == 4
        assert t[0] == 0.8
        assert t[1] == 0.1

    def test_from_tuple(self):
        """测试从元组创建"""
        inputs = ControlInputs.from_tuple((0.7, 0.1, 0.05, -0.05))

        assert inputs.throttle == 0.7
        assert inputs.delta_e == 0.1


class TestSimulationConfig:
    """模拟配置测试"""

    def test_default_values(self):
        """测试默认值"""
        config = SimulationConfig()
        assert config.dt == 0.01
        assert config.t_final == 200.0
        assert len(config.initial_state) == 12

    def test_n_steps_calculation(self):
        """测试步数计算"""
        config = SimulationConfig(dt=0.01, t_final=100.0)
        assert config.n_steps == 10000

        config = SimulationConfig(dt=0.1, t_final=10.0)
        assert config.n_steps == 100

    def test_initial_velocity(self):
        """测试初始速度计算"""
        state = np.array([50.0, 0.0, 0.0] + [0.0] * 9)
        config = SimulationConfig(initial_state=state)
        assert config.initial_velocity == 50.0

        # 带侧滑的初始状态
        state = np.array([30.0, 40.0, 0.0] + [0.0] * 9)
        config = SimulationConfig(initial_state=state)
        assert config.initial_velocity == pytest.approx(50.0, rel=0.01)

    def test_initial_altitude(self):
        """测试初始高度计算"""
        state = np.zeros(12)
        state[8] = -1000.0  # z_E = -1000 (向下为正)
        config = SimulationConfig(initial_state=state)
        assert config.initial_altitude == 1000.0


class TestStateIndex:
    """状态索引测试"""

    def test_individual_indices(self):
        """测试单个索引"""
        assert StateIndex.U == 0
        assert StateIndex.V == 1
        assert StateIndex.W == 2
        assert StateIndex.P == 3
        assert StateIndex.PHI == 9
        assert StateIndex.PSI == 11

    def test_slice_indices(self):
        """测试切片索引"""
        state = np.arange(12).astype(float)

        velocity = state[StateIndex.VELOCITY]
        assert list(velocity) == [0, 1, 2]

        angular_velocity = state[StateIndex.ANGULAR_VELOCITY]
        assert list(angular_velocity) == [3, 4, 5]

        position = state[StateIndex.POSITION]
        assert list(position) == [6, 7, 8]

        euler_angles = state[StateIndex.EULER_ANGLES]
        assert list(euler_angles) == [9, 10, 11]


class TestCreateDefaultParameters:
    """默认参数创建测试"""

    def test_returns_four_objects(self):
        """测试返回四个对象"""
        result = create_default_parameters()
        assert len(result) == 4

    def test_returns_correct_types(self):
        """测试返回正确类型"""
        aircraft, env, aero, config = create_default_parameters()

        assert isinstance(aircraft, AircraftParameters)
        assert isinstance(env, EnvironmentParameters)
        assert isinstance(aero, AeroCoefficients)
        assert isinstance(config, SimulationConfig)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
