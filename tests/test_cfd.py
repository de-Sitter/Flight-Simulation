"""
CFD模块的单元测试

测试阶段二的CFD数据管理、插值和气动模型功能。
"""

import pytest
import numpy as np
import sys
import os
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cfd.data_manager import (
    AeroDataPoint, CFDDataManager, create_sample_dataset
)
from src.cfd.flight_envelope import (
    FlightCondition, FlightEnvelope,
    create_longitudinal_envelope, create_lateral_envelope
)
from src.cfd.interpolator import AeroInterpolator, AlphaSweepInterpolator
from src.cfd.su2_runner import SU2Config, SU2Runner, result_to_aero_point


class TestAeroDataPoint:
    """气动数据点测试"""

    def test_create_data_point(self):
        """测试创建数据点"""
        point = AeroDataPoint(alpha=5.0, CL=0.5, CD=0.03)

        assert point.alpha == 5.0
        assert point.CL == 0.5
        assert point.CD == 0.03
        assert point.converged is True

    def test_to_dict(self):
        """测试转换为字典"""
        point = AeroDataPoint(alpha=10.0, CL=1.0)
        d = point.to_dict()

        assert isinstance(d, dict)
        assert d['alpha'] == 10.0
        assert d['CL'] == 1.0

    def test_from_dict(self):
        """测试从字典创建"""
        data = {'alpha': 5.0, 'beta': 0.0, 'mach': 0.3,
                'reynolds': 3e6, 'delta_e': 0.0, 'delta_a': 0.0, 'delta_r': 0.0,
                'CL': 0.5, 'CD': 0.03, 'CY': 0.0,
                'Cl': 0.0, 'CM': -0.05, 'Cn': 0.0,
                'converged': True, 'iterations': 1000, 'residual': -8.0}

        point = AeroDataPoint.from_dict(data)

        assert point.alpha == 5.0
        assert point.CL == 0.5

    def test_get_condition_tuple(self):
        """测试获取条件元组"""
        point = AeroDataPoint(alpha=5.0, beta=2.0, mach=0.5,
                              delta_e=10.0, delta_a=5.0, delta_r=-5.0)

        t = point.get_condition_tuple()

        assert t == (5.0, 2.0, 0.5, 10.0, 5.0, -5.0)


class TestCFDDataManager:
    """CFD数据管理器测试"""

    @pytest.fixture
    def sample_manager(self):
        """创建示例数据管理器"""
        return create_sample_dataset()

    def test_create_empty_manager(self):
        """测试创建空管理器"""
        manager = CFDDataManager()
        assert len(manager) == 0

    def test_add_point(self):
        """测试添加数据点"""
        manager = CFDDataManager()
        point = AeroDataPoint(alpha=5.0, CL=0.5)

        manager.add_point(point)

        assert len(manager) == 1
        assert manager[0].alpha == 5.0

    def test_sample_dataset(self, sample_manager):
        """测试示例数据集"""
        assert len(sample_manager) > 0
        assert len(sample_manager) == 26  # -5到20度，步长1度

    def test_get_point(self, sample_manager):
        """测试精确查找"""
        point = sample_manager.get_point(alpha=0.0, beta=0.0, mach=0.3)
        assert point is not None
        assert point.alpha == pytest.approx(0.0, abs=0.1)

    def test_filter_points(self, sample_manager):
        """测试过滤数据点"""
        filtered = sample_manager.filter_points(
            alpha_range=(0.0, 10.0),
            converged_only=True
        )

        assert len(filtered) > 0
        for p in filtered:
            assert 0.0 <= p.alpha <= 10.0
            assert p.converged

    def test_get_alpha_sweep(self, sample_manager):
        """测试获取迎角扫掠"""
        # 使用与示例数据匹配的参数
        alphas, CLs, CDs, CMs = sample_manager.get_alpha_sweep(
            beta=0.0, mach=0.3, delta_e=0.0
        )

        assert len(alphas) > 0
        assert len(CLs) == len(alphas)
        assert len(CDs) == len(alphas)
        assert len(CMs) == len(alphas)

    def test_to_numpy_arrays(self, sample_manager):
        """测试转换为NumPy数组"""
        arrays = sample_manager.to_numpy_arrays()

        assert 'alpha' in arrays
        assert 'CL' in arrays
        assert len(arrays['alpha']) == len(sample_manager)

    def test_save_and_load_csv(self, sample_manager):
        """测试CSV保存和加载"""
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            filepath = f.name

        try:
            sample_manager.save_csv(filepath)

            new_manager = CFDDataManager()
            new_manager.load_csv(filepath)

            assert len(new_manager) == len(sample_manager)
        finally:
            os.unlink(filepath)

    def test_save_and_load_json(self, sample_manager):
        """测试JSON保存和加载"""
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            filepath = f.name

        try:
            sample_manager.save_json(filepath)

            new_manager = CFDDataManager()
            new_manager.load_json(filepath)

            assert len(new_manager) == len(sample_manager)
        finally:
            os.unlink(filepath)

    def test_statistics(self, sample_manager):
        """测试统计信息"""
        stats = sample_manager.get_statistics()

        assert stats['num_points'] > 0
        assert 'alpha_range' in stats
        assert 'CL_range' in stats


class TestFlightCondition:
    """飞行条件测试"""

    def test_create_condition(self):
        """测试创建飞行条件"""
        condition = FlightCondition(alpha=5.0, mach=0.3)

        assert condition.alpha == 5.0
        assert condition.mach == 0.3

    def test_from_altitude_and_velocity(self):
        """测试从高度和速度创建"""
        condition = FlightCondition.from_altitude_and_velocity(
            altitude=1000.0,
            velocity=100.0,
            alpha=5.0
        )

        assert condition.altitude == 1000.0
        assert condition.velocity == 100.0
        assert condition.mach > 0
        assert condition.reynolds > 0


class TestFlightEnvelope:
    """飞行包线测试"""

    def test_default_envelope(self):
        """测试默认包线"""
        envelope = FlightEnvelope()

        assert envelope.total_cases > 0

    def test_longitudinal_envelope(self):
        """测试纵向包线"""
        envelope = create_longitudinal_envelope()

        # 应该有多个迎角和升降舵设置
        assert len(envelope.alpha_values) > 1
        assert len(envelope.delta_e_values) > 1

        # 侧滑角和横航向控制面应该固定
        assert len(envelope.beta_values) == 1

    def test_generate_conditions(self):
        """测试生成飞行条件"""
        envelope = FlightEnvelope(
            alpha_min=0.0, alpha_max=10.0, alpha_step=5.0,
            beta_min=0.0, beta_max=0.0,
            mach_min=0.3, mach_max=0.3,
            delta_e_min=0.0, delta_e_max=0.0,
            delta_a_min=0.0, delta_a_max=0.0,
            delta_r_min=0.0, delta_r_max=0.0
        )

        conditions = list(envelope.generate_conditions())

        assert len(conditions) == 3  # 0, 5, 10度

    def test_summary(self):
        """测试摘要输出"""
        envelope = FlightEnvelope()
        summary = envelope.get_summary()

        assert '迎角' in summary
        assert '马赫数' in summary


class TestAeroInterpolator:
    """气动插值器测试"""

    @pytest.fixture
    def interpolator(self):
        """创建插值器"""
        manager = create_sample_dataset()
        interp = AeroInterpolator(manager, method="linear", extrapolate=True)
        interp.build()
        return interp

    def test_interpolate_at_data_point(self, interpolator):
        """测试在数据点处插值"""
        result = interpolator.interpolate(alpha=0.0, beta=0.0, mach=0.3)

        assert result.CL is not None
        assert not result.extrapolated

    def test_interpolate_between_points(self, interpolator):
        """测试在数据点之间插值"""
        result = interpolator.interpolate(alpha=2.5, beta=0.0, mach=0.3)

        assert result.CL is not None

    def test_interpolate_with_extrapolation(self, interpolator):
        """测试外推"""
        result = interpolator.interpolate(alpha=25.0, beta=0.0, mach=0.3)

        # 应该标记为外推
        assert result.extrapolated or result.confidence < 1.0

    def test_get_coefficients(self, interpolator):
        """测试获取系数元组"""
        CL, CD, CY, Cl, CM, Cn = interpolator.get_coefficients(alpha=5.0)

        assert isinstance(CL, float)
        assert isinstance(CD, float)

    def test_get_bounds(self, interpolator):
        """测试获取数据边界"""
        bounds = interpolator.get_bounds()

        assert 'alpha' in bounds
        assert bounds['alpha'][0] < bounds['alpha'][1]


class TestAlphaSweepInterpolator:
    """迎角扫掠插值器测试"""

    @pytest.fixture
    def sweep_interpolator(self):
        """创建扫掠插值器"""
        alphas = np.array([-5, 0, 5, 10, 15, 20.])
        CLs = np.array([-0.2, 0.2, 0.6, 1.0, 1.4, 1.5])
        CDs = np.array([0.05, 0.03, 0.04, 0.06, 0.10, 0.15])
        CMs = np.array([0.1, 0.05, 0.0, -0.05, -0.1, -0.12])

        return AlphaSweepInterpolator(alphas, CLs, CDs, CMs, kind='cubic')

    def test_interpolate(self, sweep_interpolator):
        """测试插值"""
        CL, CD, CM = sweep_interpolator(7.5)

        # 应该在5度和10度之间
        assert 0.6 < CL < 1.0
        assert 0.04 < CD < 0.06

    def test_at_data_points(self, sweep_interpolator):
        """测试在数据点处"""
        CL, CD, CM = sweep_interpolator(5.0)

        assert CL == pytest.approx(0.6, rel=0.1)

    def test_get_CL_alpha(self, sweep_interpolator):
        """测试升力斜率"""
        CL_alpha = sweep_interpolator.get_CL_alpha(5.0)

        # 升力斜率应该为正
        assert CL_alpha > 0

    def test_from_data_manager(self):
        """测试从数据管理器创建"""
        manager = create_sample_dataset()

        interp = AlphaSweepInterpolator.from_data_manager(manager)

        CL, CD, CM = interp(5.0)
        assert CL is not None


class TestSU2Config:
    """SU2配置测试"""

    def test_default_config(self):
        """测试默认配置"""
        config = SU2Config()

        assert config.solver == "EULER"
        assert config.mach_number == 0.3

    def test_to_config_string(self):
        """测试生成配置字符串"""
        config = SU2Config(mach_number=0.5, aoa=10.0)
        config_str = config.to_config_string()

        assert "MACH_NUMBER= 0.5" in config_str
        assert "AOA= 10.0" in config_str

    def test_from_flight_condition(self):
        """测试从飞行条件创建"""
        condition = FlightCondition(alpha=5.0, mach=0.4, reynolds=5e6)
        config = SU2Config.from_flight_condition(condition)

        assert config.aoa == 5.0
        assert config.mach_number == 0.4
        assert config.reynolds_number == 5e6

    def test_write_config_file(self):
        """测试写入配置文件"""
        config = SU2Config()

        with tempfile.NamedTemporaryFile(suffix='.cfg', delete=False) as f:
            filepath = f.name

        try:
            config.write_config_file(filepath)

            with open(filepath, 'r') as f:
                content = f.read()

            assert "SOLVER=" in content
        finally:
            os.unlink(filepath)


class TestSU2Runner:
    """SU2运行器测试"""

    def test_create_runner(self):
        """测试创建运行器"""
        runner = SU2Runner()
        assert runner is not None

    def test_check_su2_available(self):
        """测试SU2可用性检查"""
        runner = SU2Runner()
        # 这个测试可能失败（如果SU2没有安装）
        result = runner.check_su2_available()
        assert isinstance(result, bool)

    def test_simulate_result(self):
        """测试模拟结果（当SU2不可用时）"""
        runner = SU2Runner()
        config = SU2Config(aoa=5.0, mach_number=0.3)

        result = runner._simulate_result(config)

        assert result.CL > 0  # 正迎角应有正升力
        assert result.CD > 0  # 阻力始终为正
        assert result.converged


class TestResultConversion:
    """结果转换测试"""

    def test_result_to_aero_point(self):
        """测试SU2结果转换为气动数据点"""
        from src.cfd.su2_runner import SU2Result

        condition = FlightCondition(alpha=5.0, beta=0.0, mach=0.3, reynolds=3e6)
        result = SU2Result(CL=0.5, CD=0.03, CMz=-0.05, converged=True)

        point = result_to_aero_point(condition, result)

        assert point.alpha == 5.0
        assert point.CL == 0.5
        assert point.CD == 0.03
        assert point.converged


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
