"""
飞行包线定义模块

该模块定义了CFD计算所需的飞行条件范围。

主要功能：
1. FlightCondition: 单个飞行条件
2. FlightEnvelope: 飞行包线定义
3. 自动生成计算矩阵
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Iterator, Tuple, Optional
from itertools import product


@dataclass
class FlightCondition:
    """
    单个飞行条件

    Attributes:
        alpha: 迎角 (deg)
        beta: 侧滑角 (deg)
        mach: 马赫数
        reynolds: 雷诺数
        altitude: 高度 (m)
        velocity: 速度 (m/s)
        delta_e: 升降舵偏角 (deg)
        delta_a: 副翼偏角 (deg)
        delta_r: 方向舵偏角 (deg)
    """
    alpha: float = 0.0
    beta: float = 0.0
    mach: float = 0.3
    reynolds: float = 3e6
    altitude: float = 1000.0
    velocity: float = 100.0
    delta_e: float = 0.0
    delta_a: float = 0.0
    delta_r: float = 0.0

    @classmethod
    def from_altitude_and_velocity(
        cls,
        altitude: float,
        velocity: float,
        alpha: float = 0.0,
        beta: float = 0.0,
        delta_e: float = 0.0,
        delta_a: float = 0.0,
        delta_r: float = 0.0,
        ref_length: float = 1.0
    ) -> 'FlightCondition':
        """
        从高度和速度创建飞行条件

        自动计算马赫数和雷诺数

        Args:
            altitude: 高度 (m)
            velocity: 速度 (m/s)
            alpha: 迎角 (deg)
            beta: 侧滑角 (deg)
            delta_e, delta_a, delta_r: 控制面偏角 (deg)
            ref_length: 参考长度 (m)，用于计算雷诺数

        Returns:
            FlightCondition实例
        """
        # 简化的大气模型
        T0 = 288.15  # 海平面温度 (K)
        L = 0.0065   # 温度递减率 (K/m)
        rho0 = 1.225 # 海平面密度 (kg/m^3)
        mu0 = 1.789e-5  # 海平面动力粘度 (Pa*s)

        # 计算温度
        if altitude < 11000:
            T = T0 - L * altitude
        else:
            T = 216.65  # 对流层顶温度

        # 计算音速
        gamma = 1.4
        R = 287.05
        a = np.sqrt(gamma * R * T)

        # 计算马赫数
        mach = velocity / a

        # 计算空气密度（指数模型）
        rho = rho0 * np.exp(-altitude / 8500)

        # 计算动力粘度（Sutherland公式简化）
        mu = mu0 * (T / T0)**1.5 * (T0 + 110.4) / (T + 110.4)

        # 计算雷诺数
        reynolds = rho * velocity * ref_length / mu

        return cls(
            alpha=alpha,
            beta=beta,
            mach=mach,
            reynolds=reynolds,
            altitude=altitude,
            velocity=velocity,
            delta_e=delta_e,
            delta_a=delta_a,
            delta_r=delta_r
        )

    def to_tuple(self) -> Tuple[float, ...]:
        """转换为元组"""
        return (self.alpha, self.beta, self.mach, self.delta_e, self.delta_a, self.delta_r)


@dataclass
class FlightEnvelope:
    """
    飞行包线定义

    定义CFD计算所需的飞行条件范围。

    Attributes:
        alpha_range: 迎角范围 (deg) [min, max, step]
        beta_range: 侧滑角范围 (deg)
        mach_range: 马赫数范围
        delta_e_range: 升降舵范围 (deg)
        delta_a_range: 副翼范围 (deg)
        delta_r_range: 方向舵范围 (deg)
    """
    # 迎角范围：通常是最重要的参数
    alpha_min: float = -5.0
    alpha_max: float = 20.0
    alpha_step: float = 1.0

    # 侧滑角范围
    beta_min: float = 0.0
    beta_max: float = 0.0
    beta_step: float = 2.0

    # 马赫数范围
    mach_min: float = 0.2
    mach_max: float = 0.8
    mach_step: float = 0.1

    # 升降舵范围
    delta_e_min: float = -20.0
    delta_e_max: float = 20.0
    delta_e_step: float = 5.0

    # 副翼范围
    delta_a_min: float = 0.0
    delta_a_max: float = 0.0
    delta_a_step: float = 5.0

    # 方向舵范围
    delta_r_min: float = 0.0
    delta_r_max: float = 0.0
    delta_r_step: float = 5.0

    # 参考雷诺数
    reynolds: float = 3e6

    @property
    def alpha_values(self) -> np.ndarray:
        """获取迎角数组"""
        return np.arange(self.alpha_min, self.alpha_max + self.alpha_step/2, self.alpha_step)

    @property
    def beta_values(self) -> np.ndarray:
        """获取侧滑角数组"""
        if self.beta_min == self.beta_max:
            return np.array([self.beta_min])
        return np.arange(self.beta_min, self.beta_max + self.beta_step/2, self.beta_step)

    @property
    def mach_values(self) -> np.ndarray:
        """获取马赫数数组"""
        if self.mach_min == self.mach_max:
            return np.array([self.mach_min])
        return np.arange(self.mach_min, self.mach_max + self.mach_step/2, self.mach_step)

    @property
    def delta_e_values(self) -> np.ndarray:
        """获取升降舵数组"""
        if self.delta_e_min == self.delta_e_max:
            return np.array([self.delta_e_min])
        return np.arange(self.delta_e_min, self.delta_e_max + self.delta_e_step/2, self.delta_e_step)

    @property
    def delta_a_values(self) -> np.ndarray:
        """获取副翼数组"""
        if self.delta_a_min == self.delta_a_max:
            return np.array([self.delta_a_min])
        return np.arange(self.delta_a_min, self.delta_a_max + self.delta_a_step/2, self.delta_a_step)

    @property
    def delta_r_values(self) -> np.ndarray:
        """获取方向舵数组"""
        if self.delta_r_min == self.delta_r_max:
            return np.array([self.delta_r_min])
        return np.arange(self.delta_r_min, self.delta_r_max + self.delta_r_step/2, self.delta_r_step)

    @property
    def total_cases(self) -> int:
        """计算总计算工况数"""
        return (len(self.alpha_values) *
                len(self.beta_values) *
                len(self.mach_values) *
                len(self.delta_e_values) *
                len(self.delta_a_values) *
                len(self.delta_r_values))

    def generate_conditions(self) -> Iterator[FlightCondition]:
        """
        生成所有飞行条件

        Yields:
            FlightCondition实例
        """
        for alpha, beta, mach, delta_e, delta_a, delta_r in product(
            self.alpha_values,
            self.beta_values,
            self.mach_values,
            self.delta_e_values,
            self.delta_a_values,
            self.delta_r_values
        ):
            yield FlightCondition(
                alpha=alpha,
                beta=beta,
                mach=mach,
                reynolds=self.reynolds,
                delta_e=delta_e,
                delta_a=delta_a,
                delta_r=delta_r
            )

    def generate_condition_list(self) -> List[FlightCondition]:
        """生成飞行条件列表"""
        return list(self.generate_conditions())

    def get_summary(self) -> str:
        """获取飞行包线摘要"""
        summary = f"""飞行包线摘要
================
迎角: {self.alpha_min}° 到 {self.alpha_max}°, 步长 {self.alpha_step}° ({len(self.alpha_values)} 个点)
侧滑角: {self.beta_min}° 到 {self.beta_max}°, 步长 {self.beta_step}° ({len(self.beta_values)} 个点)
马赫数: {self.mach_min} 到 {self.mach_max}, 步长 {self.mach_step} ({len(self.mach_values)} 个点)
升降舵: {self.delta_e_min}° 到 {self.delta_e_max}°, 步长 {self.delta_e_step}° ({len(self.delta_e_values)} 个点)
副翼: {self.delta_a_min}° 到 {self.delta_a_max}° ({len(self.delta_a_values)} 个点)
方向舵: {self.delta_r_min}° 到 {self.delta_r_max}° ({len(self.delta_r_values)} 个点)
----------------
总计算工况数: {self.total_cases}
"""
        return summary


def create_longitudinal_envelope() -> FlightEnvelope:
    """
    创建纵向气动数据的飞行包线

    只变化迎角和升降舵
    """
    return FlightEnvelope(
        alpha_min=-5.0,
        alpha_max=20.0,
        alpha_step=1.0,
        beta_min=0.0,
        beta_max=0.0,
        mach_min=0.3,
        mach_max=0.3,
        delta_e_min=-20.0,
        delta_e_max=20.0,
        delta_e_step=5.0,
        delta_a_min=0.0,
        delta_a_max=0.0,
        delta_r_min=0.0,
        delta_r_max=0.0,
        reynolds=3e6
    )


def create_lateral_envelope() -> FlightEnvelope:
    """
    创建横航向气动数据的飞行包线

    变化侧滑角、副翼和方向舵
    """
    return FlightEnvelope(
        alpha_min=0.0,
        alpha_max=10.0,
        alpha_step=2.0,
        beta_min=-10.0,
        beta_max=10.0,
        beta_step=2.0,
        mach_min=0.3,
        mach_max=0.3,
        delta_e_min=0.0,
        delta_e_max=0.0,
        delta_a_min=-20.0,
        delta_a_max=20.0,
        delta_a_step=5.0,
        delta_r_min=-20.0,
        delta_r_max=20.0,
        delta_r_step=5.0,
        reynolds=3e6
    )


def create_full_envelope() -> FlightEnvelope:
    """
    创建完整的飞行包线

    包含所有变量的变化
    """
    return FlightEnvelope(
        alpha_min=-5.0,
        alpha_max=20.0,
        alpha_step=2.5,
        beta_min=-10.0,
        beta_max=10.0,
        beta_step=5.0,
        mach_min=0.2,
        mach_max=0.8,
        mach_step=0.2,
        delta_e_min=-15.0,
        delta_e_max=15.0,
        delta_e_step=5.0,
        delta_a_min=-15.0,
        delta_a_max=15.0,
        delta_a_step=5.0,
        delta_r_min=-15.0,
        delta_r_max=15.0,
        delta_r_step=5.0,
        reynolds=3e6
    )
