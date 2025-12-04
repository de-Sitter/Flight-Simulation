"""
aero_model_prototype 模块的单元测试
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.parameters import AircraftParameters, EnvironmentParameters, AeroCoefficients
from src.aero_model_prototype import (
    AeroModel, SimpleAeroModel, AeroState, AeroForces, create_aero_model
)


class TestAeroState:
    """气动状态测试"""

    def test_aero_state_creation(self):
        """测试气动状态创建"""
        state = AeroState(
            alpha=0.1, beta=0.05, V=50.0, q_dyn=1531.25, mach=0.147
        )
        assert state.alpha == 0.1
        assert state.beta == 0.05
        assert state.V == 50.0


class TestAeroModel:
    """气动模型测试"""

    @pytest.fixture
    def aero_model(self):
        """创建默认气动模型"""
        return create_aero_model()

    @pytest.fixture
    def simple_model(self):
        """创建简化气动模型"""
        return create_aero_model(simple=True)

    def test_compute_aero_state_zero_velocity(self, aero_model):
        """测试零速度时的气动状态"""
        state = aero_model.compute_aero_state(0.0, 0.0, 0.0)

        assert state.V == 0.0
        assert state.alpha == 0.0
        assert state.beta == 0.0
        assert state.q_dyn == 0.0

    def test_compute_aero_state_level_flight(self, aero_model):
        """测试平飞时的气动状态"""
        u, v, w = 50.0, 0.0, 0.0  # 纯前向速度
        state = aero_model.compute_aero_state(u, v, w)

        assert state.V == pytest.approx(50.0, rel=0.01)
        assert state.alpha == pytest.approx(0.0, abs=0.01)
        assert state.beta == pytest.approx(0.0, abs=0.01)

    def test_compute_aero_state_with_angle_of_attack(self, aero_model):
        """测试有迎角时的气动状态"""
        u, v, w = 50.0, 0.0, 5.0  # 有下洗速度
        state = aero_model.compute_aero_state(u, v, w)

        expected_alpha = np.arctan2(5.0, 50.0)
        assert state.alpha == pytest.approx(expected_alpha, abs=0.01)

    def test_compute_aero_state_with_sideslip(self, aero_model):
        """测试有侧滑时的气动状态"""
        u, v, w = 50.0, 5.0, 0.0  # 有侧向速度
        state = aero_model.compute_aero_state(u, v, w)

        V = np.sqrt(50**2 + 5**2)
        expected_beta = np.arcsin(5.0 / V)
        assert state.beta == pytest.approx(expected_beta, abs=0.01)

    def test_compute_aero_state_dynamic_pressure(self, aero_model):
        """测试动压计算"""
        u, v, w = 50.0, 0.0, 0.0
        state = aero_model.compute_aero_state(u, v, w, altitude=0.0)

        rho = 1.225
        expected_q = 0.5 * rho * 50**2
        assert state.q_dyn == pytest.approx(expected_q, rel=0.01)

    def test_compute_coefficients_zero_conditions(self, aero_model):
        """测试零条件下的气动系数"""
        CL, CD, CY, Cl, CM, Cn = aero_model.compute_coefficients(
            alpha=0.0, beta=0.0, p=0.0, q=0.0, r=0.0,
            delta_e=0.0, delta_a=0.0, delta_r=0.0, V=50.0
        )

        # 零迎角时的升力系数应等于CL0
        coef = aero_model.coef
        assert CL == pytest.approx(coef.CL0, rel=0.01)

        # 阻力系数
        expected_CD = coef.CD0 + coef.K * coef.CL0**2
        assert CD == pytest.approx(expected_CD, rel=0.01)

    def test_lift_increases_with_alpha(self, aero_model):
        """测试升力随迎角增加"""
        alpha_values = [0.0, 0.05, 0.1, 0.15]
        CL_values = []

        for alpha in alpha_values:
            CL, _, _, _, _, _ = aero_model.compute_coefficients(
                alpha=alpha, beta=0.0, p=0.0, q=0.0, r=0.0,
                delta_e=0.0, delta_a=0.0, delta_r=0.0, V=50.0
            )
            CL_values.append(CL)

        # 验证升力递增
        for i in range(len(CL_values) - 1):
            assert CL_values[i + 1] > CL_values[i]

    def test_elevator_effect_on_lift(self, aero_model):
        """测试升降舵对升力的影响"""
        # 正的升降舵偏角应增加升力
        CL_neutral, _, _, _, _, _ = aero_model.compute_coefficients(
            alpha=0.0, beta=0.0, p=0.0, q=0.0, r=0.0,
            delta_e=0.0, delta_a=0.0, delta_r=0.0, V=50.0
        )

        CL_up, _, _, _, _, _ = aero_model.compute_coefficients(
            alpha=0.0, beta=0.0, p=0.0, q=0.0, r=0.0,
            delta_e=0.1, delta_a=0.0, delta_r=0.0, V=50.0  # 向上偏转
        )

        # CL_delta_e > 0，所以正偏角增加升力
        assert CL_up > CL_neutral

    def test_elevator_effect_on_pitching_moment(self, aero_model):
        """测试升降舵对俯仰力矩的影响"""
        _, _, _, _, CM_neutral, _ = aero_model.compute_coefficients(
            alpha=0.0, beta=0.0, p=0.0, q=0.0, r=0.0,
            delta_e=0.0, delta_a=0.0, delta_r=0.0, V=50.0
        )

        _, _, _, _, CM_down, _ = aero_model.compute_coefficients(
            alpha=0.0, beta=0.0, p=0.0, q=0.0, r=0.0,
            delta_e=0.1, delta_a=0.0, delta_r=0.0, V=50.0
        )

        # CM_delta_e < 0，正偏角减小俯仰力矩
        assert CM_down < CM_neutral

    def test_aileron_effect_on_rolling_moment(self, aero_model):
        """测试副翼对滚转力矩的影响"""
        _, _, _, Cl_neutral, _, _ = aero_model.compute_coefficients(
            alpha=0.0, beta=0.0, p=0.0, q=0.0, r=0.0,
            delta_e=0.0, delta_a=0.0, delta_r=0.0, V=50.0
        )

        _, _, _, Cl_right, _, _ = aero_model.compute_coefficients(
            alpha=0.0, beta=0.0, p=0.0, q=0.0, r=0.0,
            delta_e=0.0, delta_a=0.1, delta_r=0.0, V=50.0  # 右转向
        )

        # Cl_delta_a < 0，正偏角产生负滚转力矩（向右滚转）
        assert Cl_right < Cl_neutral

    def test_rudder_effect_on_yawing_moment(self, aero_model):
        """测试方向舵对偏航力矩的影响"""
        _, _, _, _, _, Cn_neutral = aero_model.compute_coefficients(
            alpha=0.0, beta=0.0, p=0.0, q=0.0, r=0.0,
            delta_e=0.0, delta_a=0.0, delta_r=0.0, V=50.0
        )

        _, _, _, _, _, Cn_right = aero_model.compute_coefficients(
            alpha=0.0, beta=0.0, p=0.0, q=0.0, r=0.0,
            delta_e=0.0, delta_a=0.0, delta_r=0.1, V=50.0  # 右偏
        )

        # Cn_delta_r < 0，正偏角产生负偏航力矩
        assert Cn_right < Cn_neutral

    def test_compute_forces_and_moments(self, aero_model):
        """测试气动力和力矩计算"""
        # 创建一个简单的状态向量
        state = np.array([
            50.0, 0.0, 0.0,    # u, v, w
            0.0, 0.0, 0.0,     # p, q, r
            0.0, 0.0, -1000.0, # x, y, z
            0.0, 0.0, 0.0      # phi, theta, psi
        ])

        forces = aero_model.compute_forces_and_moments(
            state, delta_e=0.0, delta_a=0.0, delta_r=0.0
        )

        assert isinstance(forces, AeroForces)
        assert forces.F_A.shape == (3,)
        assert forces.M_A.shape == (3,)

        # 在平飞条件下，升力应该主要沿负z方向（向上）
        assert forces.F_A[2] < 0

        # 阻力应该沿负x方向
        assert forces.F_A[0] < 0

    def test_forces_scale_with_dynamic_pressure(self, aero_model):
        """测试气动力与动压成正比"""
        state_slow = np.array([
            25.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, -1000.0,
            0.0, 0.0, 0.0
        ])

        state_fast = np.array([
            50.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, -1000.0,
            0.0, 0.0, 0.0
        ])

        forces_slow = aero_model.compute_forces_and_moments(
            state_slow, delta_e=0.0, delta_a=0.0, delta_r=0.0
        )
        forces_fast = aero_model.compute_forces_and_moments(
            state_fast, delta_e=0.0, delta_a=0.0, delta_r=0.0
        )

        # 速度翻倍，动压翻4倍，力也翻4倍
        ratio = np.linalg.norm(forces_fast.F_A) / np.linalg.norm(forces_slow.F_A)
        assert ratio == pytest.approx(4.0, rel=0.1)


class TestSimpleAeroModel:
    """简化气动模型测试"""

    @pytest.fixture
    def simple_model(self):
        return create_aero_model(simple=True)

    def test_simple_model_no_sideslip_effects(self, simple_model):
        """测试简化模型忽略侧滑效应"""
        _, _, CY, _, _, _ = simple_model.compute_coefficients(
            alpha=0.0, beta=0.1, p=0.0, q=0.0, r=0.0,
            delta_e=0.0, delta_a=0.0, delta_r=0.0, V=50.0
        )

        # 简化模型侧力为零
        assert CY == 0.0

    def test_simple_model_lateral_coefficients(self, simple_model):
        """测试简化模型的横航向系数"""
        # 只有控制面效应，没有侧滑角效应
        _, _, _, Cl, _, Cn = simple_model.compute_coefficients(
            alpha=0.0, beta=0.1, p=0.1, q=0.0, r=0.1,
            delta_e=0.0, delta_a=0.0, delta_r=0.0, V=50.0
        )

        # 没有副翼和方向舵输入时，力矩为零
        assert Cl == 0.0
        assert Cn == 0.0


class TestCreateAeroModel:
    """气动模型工厂函数测试"""

    def test_create_default_model(self):
        """测试创建默认模型"""
        model = create_aero_model()
        assert isinstance(model, AeroModel)
        assert not isinstance(model, SimpleAeroModel)

    def test_create_simple_model(self):
        """测试创建简化模型"""
        model = create_aero_model(simple=True)
        assert isinstance(model, SimpleAeroModel)

    def test_create_with_custom_parameters(self):
        """测试使用自定义参数创建模型"""
        aircraft = AircraftParameters(mass=2000.0)
        env = EnvironmentParameters(rho=1.0)
        coef = AeroCoefficients(CL0=0.3)

        model = create_aero_model(aircraft, env, coef)

        assert model.aircraft.mass == 2000.0
        assert model.env.rho == 1.0
        assert model.coef.CL0 == 0.3


class TestAeroModelPhysicalConsistency:
    """气动模型物理一致性测试"""

    @pytest.fixture
    def aero_model(self):
        return create_aero_model()

    def test_drag_always_positive(self, aero_model):
        """测试阻力始终为正"""
        alphas = np.linspace(-0.2, 0.3, 10)

        for alpha in alphas:
            CL, CD, _, _, _, _ = aero_model.compute_coefficients(
                alpha=alpha, beta=0.0, p=0.0, q=0.0, r=0.0,
                delta_e=0.0, delta_a=0.0, delta_r=0.0, V=50.0
            )
            assert CD > 0, f"CD should be positive for alpha={alpha}"

    def test_static_stability(self, aero_model):
        """测试静稳定性"""
        # 俯仰静稳定：正迎角应产生负（机头下压）俯仰力矩
        _, _, _, _, CM_pos, _ = aero_model.compute_coefficients(
            alpha=0.1, beta=0.0, p=0.0, q=0.0, r=0.0,
            delta_e=0.0, delta_a=0.0, delta_r=0.0, V=50.0
        )
        _, _, _, _, CM_zero, _ = aero_model.compute_coefficients(
            alpha=0.0, beta=0.0, p=0.0, q=0.0, r=0.0,
            delta_e=0.0, delta_a=0.0, delta_r=0.0, V=50.0
        )

        # CM_alpha < 0，所以正迎角时CM减小
        assert CM_pos < CM_zero


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
