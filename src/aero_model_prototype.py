"""
简易气动模型模块（基于经验公式）

该模块实现了基于线性气动导数的简易气动模型，用于阶段一的原型验证。
气动系数计算基于以下假设：
1. 小迎角线性化
2. 控制面效率为常数
3. 忽略非线性效应（失速、压缩性等）

阶段二将用CFD数据生成的高精度模型替换此模块。
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Protocol, Optional

from .parameters import AircraftParameters, EnvironmentParameters, AeroCoefficients


class AeroModelProtocol(Protocol):
    """气动模型协议（接口定义）"""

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
        计算气动系数

        Args:
            alpha: 迎角 (rad)
            beta: 侧滑角 (rad)
            p: 滚转角速度 (rad/s)
            q: 俯仰角速度 (rad/s)
            r: 偏航角速度 (rad/s)
            delta_e: 升降舵偏角 (rad)
            delta_a: 副翼偏角 (rad)
            delta_r: 方向舵偏角 (rad)
            V: 空速 (m/s)

        Returns:
            (CL, CD, CY, Cl, CM, Cn) 六个气动系数
        """
        ...


@dataclass
class AeroState:
    """气动状态"""
    alpha: float      # 迎角 (rad)
    beta: float       # 侧滑角 (rad)
    V: float          # 空速 (m/s)
    q_dyn: float      # 动压 (Pa)
    mach: float       # 马赫数（可选）


@dataclass
class AeroForces:
    """气动力和力矩"""
    F_A: np.ndarray   # 机体坐标系气动力 [Fx, Fy, Fz] (N)
    M_A: np.ndarray   # 机体坐标系气动力矩 [L, M, N] (N*m)
    CL: float         # 升力系数
    CD: float         # 阻力系数
    CY: float         # 侧力系数
    Cl: float         # 滚转力矩系数
    CM: float         # 俯仰力矩系数
    Cn: float         # 偏航力矩系数


class AeroModel:
    """
    简易气动模型

    基于线性气动导数的经验公式计算气动力和力矩。
    """

    def __init__(
        self,
        aircraft: AircraftParameters,
        environment: EnvironmentParameters,
        coefficients: AeroCoefficients
    ):
        """
        初始化气动模型

        Args:
            aircraft: 飞机参数
            environment: 环境参数
            coefficients: 气动系数
        """
        self.aircraft = aircraft
        self.env = environment
        self.coef = coefficients

    def compute_aero_state(
        self,
        u: float,
        v: float,
        w: float,
        altitude: float = 0.0
    ) -> AeroState:
        """
        计算气动状态（迎角、侧滑角、动压等）

        Args:
            u: 机体x轴速度 (m/s)
            v: 机体y轴速度 (m/s)
            w: 机体z轴速度 (m/s)
            altitude: 高度 (m)，用于计算变化的空气密度

        Returns:
            气动状态对象
        """
        # 计算空速
        V = np.sqrt(u**2 + v**2 + w**2)

        # 避免零速度除法
        if V < 1e-6:
            return AeroState(alpha=0.0, beta=0.0, V=0.0, q_dyn=0.0, mach=0.0)

        # 计算迎角和侧滑角
        # alpha = arctan(w/u), beta = arcsin(v/V)
        if abs(u) < 1e-6:
            alpha = np.sign(w) * np.pi / 2 if w != 0 else 0.0
        else:
            alpha = np.arctan2(w, u)

        beta = np.arcsin(np.clip(v / V, -1.0, 1.0))

        # 计算空气密度（考虑高度变化）
        rho = self.env.get_rho_at_altitude(altitude)

        # 计算动压
        q_dyn = 0.5 * rho * V**2

        # 计算马赫数（假设海平面音速约340 m/s）
        a = 340.0  # 音速 m/s
        mach = V / a

        return AeroState(alpha=alpha, beta=beta, V=V, q_dyn=q_dyn, mach=mach)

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
        计算六个基本气动系数

        Args:
            alpha: 迎角 (rad)
            beta: 侧滑角 (rad)
            p: 滚转角速度 (rad/s)
            q: 俯仰角速度 (rad/s)
            r: 偏航角速度 (rad/s)
            delta_e: 升降舵偏角 (rad)
            delta_a: 副翼偏角 (rad)
            delta_r: 方向舵偏角 (rad)
            V: 空速 (m/s)

        Returns:
            (CL, CD, CY, Cl, CM, Cn)
        """
        c = self.coef
        ac = self.aircraft

        # 无量纲化角速度
        if V > 1e-6:
            p_hat = p * ac.b / (2 * V)      # 无量纲滚转角速度
            q_hat = q * ac.c_bar / (2 * V)  # 无量纲俯仰角速度
            r_hat = r * ac.b / (2 * V)      # 无量纲偏航角速度
        else:
            p_hat = q_hat = r_hat = 0.0

        # 纵向系数
        CL = c.CL0 + c.CL_alpha * alpha + c.CL_delta_e * delta_e + c.CL_q * q_hat
        CD = c.CD0 + c.K * CL**2
        CM = c.CM0 + c.CM_alpha * alpha + c.CM_delta_e * delta_e + c.CM_q * q_hat

        # 横航向系数
        CY = c.CY_beta * beta + c.CY_delta_r * delta_r
        Cl = (c.Cl_beta * beta + c.Cl_delta_a * delta_a +
              c.Cl_delta_r * delta_r + c.Cl_p * p_hat)
        Cn = (c.Cn_beta * beta + c.Cn_delta_a * delta_a +
              c.Cn_delta_r * delta_r + c.Cn_r * r_hat)

        return CL, CD, CY, Cl, CM, Cn

    def compute_forces_and_moments(
        self,
        state: np.ndarray,
        delta_e: float,
        delta_a: float,
        delta_r: float,
        altitude: Optional[float] = None
    ) -> AeroForces:
        """
        计算机体坐标系中的气动力和力矩

        Args:
            state: 状态向量 [u, v, w, p, q, r, ...]
            delta_e: 升降舵偏角 (rad)
            delta_a: 副翼偏角 (rad)
            delta_r: 方向舵偏角 (rad)
            altitude: 高度 (m)，如为None则从state[8]计算

        Returns:
            AeroForces对象，包含气动力和力矩
        """
        u, v, w = state[0], state[1], state[2]
        p, q, r = state[3], state[4], state[5]

        # 计算高度
        if altitude is None:
            altitude = -state[8]  # z_E是向下为正

        # 计算气动状态
        aero_state = self.compute_aero_state(u, v, w, altitude)

        # 计算气动系数
        CL, CD, CY, Cl, CM, Cn = self.compute_coefficients(
            aero_state.alpha, aero_state.beta,
            p, q, r,
            delta_e, delta_a, delta_r,
            aero_state.V
        )

        # 计算气动力（风坐标系转机体坐标系）
        q_dyn = aero_state.q_dyn
        S = self.aircraft.S_ref
        alpha = aero_state.alpha

        # 升力和阻力
        L = q_dyn * S * CL  # 升力
        D = q_dyn * S * CD  # 阻力
        Y = q_dyn * S * CY  # 侧力

        # 风坐标系到机体坐标系的转换
        # F_Ax = -D*cos(alpha) + L*sin(alpha)
        # F_Az = -D*sin(alpha) - L*cos(alpha)
        cos_a = np.cos(alpha)
        sin_a = np.sin(alpha)

        F_Ax = -D * cos_a + L * sin_a
        F_Ay = Y
        F_Az = -D * sin_a - L * cos_a

        F_A = np.array([F_Ax, F_Ay, F_Az])

        # 计算气动力矩
        c_bar = self.aircraft.c_bar
        b = self.aircraft.b

        L_moment = q_dyn * S * b * Cl       # 滚转力矩
        M_moment = q_dyn * S * c_bar * CM   # 俯仰力矩
        N_moment = q_dyn * S * b * Cn       # 偏航力矩

        M_A = np.array([L_moment, M_moment, N_moment])

        return AeroForces(
            F_A=F_A, M_A=M_A,
            CL=CL, CD=CD, CY=CY,
            Cl=Cl, CM=CM, Cn=Cn
        )


class SimpleAeroModel(AeroModel):
    """
    简化气动模型（与原始代码兼容）

    保留关键的俯仰阻尼效应，忽略侧滑角效应。
    """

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
        简化的气动系数计算

        注意：必须包含CM_q俯仰阻尼项，否则飞机会产生发散振荡！
        """
        c = self.coef
        ac = self.aircraft

        # 无量纲化俯仰角速度（关键：必须包含以提供阻尼）
        if V > 1e-6:
            q_hat = q * ac.c_bar / (2 * V)
        else:
            q_hat = 0.0

        # 纵向系数（包含俯仰阻尼）
        CL = c.CL0 + c.CL_alpha * alpha + c.CL_delta_e * delta_e
        CD = c.CD0 + c.K * CL**2
        CM = c.CM0 + c.CM_alpha * alpha + c.CM_delta_e * delta_e + c.CM_q * q_hat

        # 横航向系数（简化版）
        CY = 0.0  # 忽略侧力
        Cl = c.Cl_delta_a * delta_a
        Cn = c.Cn_delta_r * delta_r

        return CL, CD, CY, Cl, CM, Cn


def create_aero_model(
    aircraft: Optional[AircraftParameters] = None,
    environment: Optional[EnvironmentParameters] = None,
    coefficients: Optional[AeroCoefficients] = None,
    simple: bool = False
) -> AeroModel:
    """
    创建气动模型的工厂函数

    Args:
        aircraft: 飞机参数，为None时使用默认值
        environment: 环境参数，为None时使用默认值
        coefficients: 气动系数，为None时使用默认值
        simple: 是否使用简化模型

    Returns:
        AeroModel实例
    """
    if aircraft is None:
        aircraft = AircraftParameters()
    if environment is None:
        environment = EnvironmentParameters()
    if coefficients is None:
        coefficients = AeroCoefficients()

    if simple:
        return SimpleAeroModel(aircraft, environment, coefficients)
    else:
        return AeroModel(aircraft, environment, coefficients)
