"""
基于CFD数据的高精度气动模型

该模块实现了基于CFD计算数据的气动模型，用于替换阶段一的简易经验模型。

主要功能：
1. CFDAeroModel: 基于CFD插值的气动模型
2. HybridAeroModel: 混合模型（CFD + 经验公式）
3. 与阶段一模型的无缝切换接口
"""

import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass

from .parameters import AircraftParameters, EnvironmentParameters, AeroCoefficients
from .aero_model_prototype import AeroModel, AeroForces, AeroState, create_aero_model
from .cfd.data_manager import CFDDataManager, create_sample_dataset
from .cfd.interpolator import AeroInterpolator, InterpolationResult


class CFDAeroModel(AeroModel):
    """
    基于CFD数据的高精度气动模型

    使用预计算的CFD数据通过插值获取任意飞行条件下的气动系数。
    """

    def __init__(
        self,
        aircraft: AircraftParameters,
        environment: EnvironmentParameters,
        data_manager: CFDDataManager,
        interpolation_method: str = "linear",
        extrapolate: bool = True,
        fallback_model: Optional[AeroModel] = None
    ):
        """
        初始化CFD气动模型

        Args:
            aircraft: 飞机参数
            environment: 环境参数
            data_manager: CFD数据管理器
            interpolation_method: 插值方法
            extrapolate: 是否允许外推
            fallback_model: 外推时使用的备用模型
        """
        # 使用默认气动系数创建基类
        super().__init__(aircraft, environment, AeroCoefficients())

        self.data_manager = data_manager
        self.interpolator = AeroInterpolator(
            data_manager,
            method=interpolation_method,
            extrapolate=extrapolate
        )
        self.fallback_model = fallback_model or create_aero_model(
            aircraft, environment, AeroCoefficients(), simple=True
        )

        # 构建插值器
        self.interpolator.build()

    def compute_coefficients(
        self,
        alpha: float,
        beta: float,
        p: float,
        q: float,
        r: float,
        delta_e: float,
        delta_a: float,
        delta_r: float,
        V: float
    ) -> Tuple[float, float, float, float, float, float]:
        """
        从CFD数据插值获取气动系数

        Args:
            alpha: 迎角 (rad)
            beta: 侧滑角 (rad)
            p, q, r: 角速度 (rad/s)
            delta_e, delta_a, delta_r: 控制面偏角 (rad)
            V: 空速 (m/s)

        Returns:
            (CL, CD, CY, Cl, CM, Cn)
        """
        # 转换为度
        alpha_deg = np.rad2deg(alpha)
        beta_deg = np.rad2deg(beta)
        delta_e_deg = np.rad2deg(delta_e)
        delta_a_deg = np.rad2deg(delta_a)
        delta_r_deg = np.rad2deg(delta_r)

        # 计算马赫数
        a = 340.0  # 音速近似
        mach = V / a if V > 0 else 0.0

        # 从CFD数据插值
        result = self.interpolator.interpolate(
            alpha=alpha_deg,
            beta=beta_deg,
            mach=mach,
            delta_e=delta_e_deg,
            delta_a=delta_a_deg,
            delta_r=delta_r_deg
        )

        # 如果置信度低，混合使用经验模型
        if result.confidence < 0.5 or result.extrapolated:
            # 获取经验模型结果
            fallback = self.fallback_model.compute_coefficients(
                alpha, beta, p, q, r, delta_e, delta_a, delta_r, V
            )

            # 根据置信度混合
            w = result.confidence
            CL = w * result.CL + (1 - w) * fallback[0]
            CD = w * result.CD + (1 - w) * fallback[1]
            CY = w * result.CY + (1 - w) * fallback[2]
            Cl = w * result.Cl + (1 - w) * fallback[3]
            CM = w * result.CM + (1 - w) * fallback[4]
            Cn = w * result.Cn + (1 - w) * fallback[5]

            return CL, CD, CY, Cl, CM, Cn

        # 添加动态导数修正（角速度影响）
        # CFD数据通常是稳态的，需要添加非稳态效应
        CL = result.CL + self._add_dynamic_CL(q, V)
        CD = result.CD
        CY = result.CY
        Cl = result.Cl + self._add_dynamic_Cl(p, V)
        CM = result.CM + self._add_dynamic_CM(q, V)
        Cn = result.Cn + self._add_dynamic_Cn(r, V)

        return CL, CD, CY, Cl, CM, Cn

    def _add_dynamic_CL(self, q: float, V: float) -> float:
        """添加俯仰角速度对升力的影响"""
        if V < 1e-6:
            return 0.0
        q_hat = q * self.aircraft.c_bar / (2 * V)
        CL_q = 3.8  # 典型值
        return CL_q * q_hat

    def _add_dynamic_Cl(self, p: float, V: float) -> float:
        """添加滚转阻尼"""
        if V < 1e-6:
            return 0.0
        p_hat = p * self.aircraft.b / (2 * V)
        Cl_p = -0.4  # 典型的滚转阻尼导数
        return Cl_p * p_hat

    def _add_dynamic_CM(self, q: float, V: float) -> float:
        """添加俯仰阻尼"""
        if V < 1e-6:
            return 0.0
        q_hat = q * self.aircraft.c_bar / (2 * V)
        CM_q = -10.0  # 典型的俯仰阻尼导数
        return CM_q * q_hat

    def _add_dynamic_Cn(self, r: float, V: float) -> float:
        """添加偏航阻尼"""
        if V < 1e-6:
            return 0.0
        r_hat = r * self.aircraft.b / (2 * V)
        Cn_r = -0.1  # 典型的偏航阻尼导数
        return Cn_r * r_hat

    def get_data_bounds(self) -> dict:
        """获取CFD数据的边界范围"""
        return self.interpolator.get_bounds()


class HybridAeroModel(AeroModel):
    """
    混合气动模型

    结合CFD数据和经验公式的优点：
    - 在CFD数据范围内使用高精度插值
    - 在数据范围外使用经验公式外推
    - 平滑过渡确保连续性
    """

    def __init__(
        self,
        aircraft: AircraftParameters,
        environment: EnvironmentParameters,
        coefficients: AeroCoefficients,
        data_manager: Optional[CFDDataManager] = None,
        blend_margin: float = 2.0  # 混合边界宽度（度）
    ):
        """
        初始化混合模型

        Args:
            aircraft: 飞机参数
            environment: 环境参数
            coefficients: 经验气动系数
            data_manager: CFD数据管理器（可选）
            blend_margin: 在数据边界附近的混合区域宽度
        """
        super().__init__(aircraft, environment, coefficients)

        self.blend_margin = blend_margin

        # 创建经验模型
        self.empirical_model = create_aero_model(
            aircraft, environment, coefficients, simple=False
        )

        # 如果有CFD数据，创建CFD模型
        self.cfd_model: Optional[CFDAeroModel] = None
        if data_manager is not None and len(data_manager) > 0:
            self.cfd_model = CFDAeroModel(
                aircraft, environment, data_manager,
                interpolation_method="linear",
                extrapolate=False
            )

    def compute_coefficients(
        self,
        alpha: float,
        beta: float,
        p: float,
        q: float,
        r: float,
        delta_e: float,
        delta_a: float,
        delta_r: float,
        V: float
    ) -> Tuple[float, float, float, float, float, float]:
        """
        计算气动系数（混合CFD和经验模型）
        """
        # 如果没有CFD模型，直接使用经验模型
        if self.cfd_model is None:
            return self.empirical_model.compute_coefficients(
                alpha, beta, p, q, r, delta_e, delta_a, delta_r, V
            )

        # 获取CFD数据边界
        bounds = self.cfd_model.get_data_bounds()
        alpha_deg = np.rad2deg(alpha)

        # 计算CFD模型的权重
        alpha_min, alpha_max = bounds.get('alpha', (-90, 90))
        weight = self._compute_blend_weight(alpha_deg, alpha_min, alpha_max)

        if weight <= 0:
            # 完全在CFD范围外，使用经验模型
            return self.empirical_model.compute_coefficients(
                alpha, beta, p, q, r, delta_e, delta_a, delta_r, V
            )
        elif weight >= 1:
            # 完全在CFD范围内，使用CFD模型
            return self.cfd_model.compute_coefficients(
                alpha, beta, p, q, r, delta_e, delta_a, delta_r, V
            )
        else:
            # 混合区域
            cfd_coefs = self.cfd_model.compute_coefficients(
                alpha, beta, p, q, r, delta_e, delta_a, delta_r, V
            )
            emp_coefs = self.empirical_model.compute_coefficients(
                alpha, beta, p, q, r, delta_e, delta_a, delta_r, V
            )

            return tuple(
                weight * c + (1 - weight) * e
                for c, e in zip(cfd_coefs, emp_coefs)
            )

    def _compute_blend_weight(
        self,
        value: float,
        bound_min: float,
        bound_max: float
    ) -> float:
        """
        计算混合权重

        在数据边界内权重为1，边界外权重为0，边缘区域平滑过渡
        """
        margin = self.blend_margin

        if value < bound_min - margin:
            return 0.0
        elif value < bound_min:
            return 0.5 * (1 + np.cos(np.pi * (bound_min - value) / margin))
        elif value <= bound_max:
            return 1.0
        elif value < bound_max + margin:
            return 0.5 * (1 + np.cos(np.pi * (value - bound_max) / margin))
        else:
            return 0.0


def create_cfd_aero_model(
    aircraft: Optional[AircraftParameters] = None,
    environment: Optional[EnvironmentParameters] = None,
    data_file: Optional[str] = None,
    use_sample_data: bool = True
) -> CFDAeroModel:
    """
    创建CFD气动模型的工厂函数

    Args:
        aircraft: 飞机参数
        environment: 环境参数
        data_file: CFD数据文件路径（CSV或JSON）
        use_sample_data: 如果没有数据文件，是否使用示例数据

    Returns:
        CFDAeroModel实例
    """
    if aircraft is None:
        aircraft = AircraftParameters()
    if environment is None:
        environment = EnvironmentParameters()

    # 加载或创建数据
    if data_file:
        data_manager = CFDDataManager()
        if data_file.endswith('.csv'):
            data_manager.load_csv(data_file)
        elif data_file.endswith('.json'):
            data_manager.load_json(data_file)
    elif use_sample_data:
        data_manager = create_sample_dataset()
    else:
        raise ValueError("需要提供数据文件或启用示例数据")

    return CFDAeroModel(aircraft, environment, data_manager)


def create_hybrid_aero_model(
    aircraft: Optional[AircraftParameters] = None,
    environment: Optional[EnvironmentParameters] = None,
    coefficients: Optional[AeroCoefficients] = None,
    data_file: Optional[str] = None
) -> HybridAeroModel:
    """
    创建混合气动模型的工厂函数
    """
    if aircraft is None:
        aircraft = AircraftParameters()
    if environment is None:
        environment = EnvironmentParameters()
    if coefficients is None:
        coefficients = AeroCoefficients()

    data_manager = None
    if data_file:
        data_manager = CFDDataManager()
        if data_file.endswith('.csv'):
            data_manager.load_csv(data_file)
        elif data_file.endswith('.json'):
            data_manager.load_json(data_file)

    return HybridAeroModel(aircraft, environment, coefficients, data_manager)
