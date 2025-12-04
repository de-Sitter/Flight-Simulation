"""
飞机参数和环境常数定义模块

该模块定义了飞行模拟所需的所有参数，包括：
- AircraftParameters: 飞机结构参数（质量、惯性矩、参考尺寸）
- EnvironmentParameters: 环境参数（空气密度、重力加速度）
- AeroCoefficients: 气动经验常数（机翼常数）
- ControlInputs: 飞行员控制输入
- SimulationConfig: 模拟配置参数
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class AircraftParameters:
    """
    飞机结构参数

    Attributes:
        mass: 飞机质量 (kg)
        S_ref: 参考翼面积 (m^2)
        c_bar: 参考弦长 (m)
        b: 翼展 (m)
        I_xx: 滚转惯性矩 (kg*m^2)
        I_yy: 俯仰惯性矩 (kg*m^2)
        I_zz: 偏航惯性矩 (kg*m^2)
        I_xz: 惯性积 (kg*m^2)
        T_max: 最大推力 (N)
    """
    mass: float = 2000.0      # 降低质量使平飞更容易
    S_ref: float = 20.0       # 增加翼面积提高升力
    c_bar: float = 1.5        # 增加弦长
    b: float = 12.0           # 增加翼展
    I_xx: float = 800.0
    I_yy: float = 1200.0
    I_zz: float = 1800.0
    I_xz: float = 0.0
    T_max: float = 12000.0

    @property
    def inertia_matrix(self) -> np.ndarray:
        """返回3x3惯性矩阵"""
        return np.array([
            [self.I_xx, 0.0, -self.I_xz],
            [0.0, self.I_yy, 0.0],
            [-self.I_xz, 0.0, self.I_zz]
        ])

    @property
    def inertia_matrix_inv(self) -> np.ndarray:
        """返回惯性矩阵的逆"""
        return np.linalg.inv(self.inertia_matrix)


@dataclass
class EnvironmentParameters:
    """
    环境参数

    Attributes:
        rho: 空气密度 (kg/m^3)，海平���标准值为1.225
        g: 重力加速度 (m/s^2)
        temperature: 温度 (K)，海平面标准值为288.15
    """
    rho: float = 1.225
    g: float = 9.81
    temperature: float = 288.15

    def get_rho_at_altitude(self, altitude: float) -> float:
        """
        根据高度计算空气密度（简化的指数大气模型）

        Args:
            altitude: 高度 (m)

        Returns:
            该高度处的空气密度 (kg/m^3)
        """
        # 标高 H = RT/Mg ≈ 8500m
        scale_height = 8500.0
        return self.rho * np.exp(-altitude / scale_height)


@dataclass
class AeroCoefficients:
    """
    气动经验常数（机翼常数）

    纵向系数（升力、阻力、俯仰力矩）和横航向系数（滚转、偏航力矩）

    Attributes:
        CL0: 零迎角升力系数
        CL_alpha: 升力斜率 (/rad)
        CL_delta_e: 升降舵升力效率 (/rad)
        CL_q: 俯仰角速度对升力的影响 (/rad)
        CD0: 零升阻力系数
        K: 诱导阻力因子
        CM0: 零迎角俯仰力矩系数
        CM_alpha: 静稳定性导数 (/rad)
        CM_delta_e: 升降舵俯仰力矩效率 (/rad)
        CM_q: 俯仰阻尼导数 (/rad)
        CY_beta: 侧力对侧滑角的导数 (/rad)
        CY_delta_r: 方向舵侧力效率 (/rad)
        Cl_beta: 滚转力矩对侧滑角的导数 (/rad)
        Cl_delta_a: 副翼滚转效率 (/rad)
        Cl_delta_r: 方向舵对滚转的交叉影响 (/rad)
        Cl_p: 滚转阻尼导数 (/rad)
        Cn_beta: 偏航力矩对侧滑角的导数（航向静稳定性）(/rad)
        Cn_delta_a: 副翼对偏航的交叉影响 (/rad)
        Cn_delta_r: 方向舵偏航效率 (/rad)
        Cn_r: 偏航阻尼导数 (/rad)
    """
    # 纵向系数 - 调整使飞机更稳定
    CL0: float = 0.3           # 增加零迎角升力
    CL_alpha: float = 5.5      # 升力斜率
    CL_delta_e: float = 0.4    # 升降舵升力效率
    CL_q: float = 3.0          # 俯仰角速度对升力的影响

    CD0: float = 0.025         # 零升阻力
    K: float = 0.04            # 诱导阻力因子

    CM0: float = 0.02          # 减小零迎角力矩，减少初始不平衡
    CM_alpha: float = -0.8     # 增加静稳定性（更负）
    CM_delta_e: float = -0.5   # 降低升降舵效率，避免过敏感
    CM_q: float = -15.0        # 增加俯仰阻尼

    # 横航向系数
    CY_beta: float = -0.3
    CY_delta_r: float = 0.2

    Cl_beta: float = -0.05
    Cl_delta_a: float = -0.08  # 降低副翼效率
    Cl_delta_r: float = 0.01
    Cl_p: float = -0.5         # 增加滚转阻尼

    Cn_beta: float = 0.06      # 增加航向稳定性
    Cn_delta_a: float = 0.01
    Cn_delta_r: float = -0.06  # 降低方向舵效率
    Cn_r: float = -0.15        # 增加偏航阻尼


@dataclass
class ControlInputs:
    """
    飞行员控制输入

    Attributes:
        throttle: 油门 (0.0 - 1.0)
        delta_e: 升降舵偏角 (rad)
        delta_a: 副翼偏角 (rad)
        delta_r: 方向舵偏角 (rad)
    """
    throttle: float = 0.5
    delta_e: float = 0.0
    delta_a: float = 0.0
    delta_r: float = 0.0

    def __post_init__(self):
        """验证控制输入范围"""
        self.throttle = np.clip(self.throttle, 0.0, 1.0)
        # 控制面偏转通常限制在±30度
        max_deflection = np.deg2rad(30.0)
        self.delta_e = np.clip(self.delta_e, -max_deflection, max_deflection)
        self.delta_a = np.clip(self.delta_a, -max_deflection, max_deflection)
        self.delta_r = np.clip(self.delta_r, -max_deflection, max_deflection)

    def to_tuple(self) -> Tuple[float, float, float, float]:
        """转换为元组形式"""
        return (self.throttle, self.delta_e, self.delta_a, self.delta_r)

    @classmethod
    def from_tuple(cls, values: Tuple[float, float, float, float]) -> 'ControlInputs':
        """从元组创建"""
        return cls(
            throttle=values[0],
            delta_e=values[1],
            delta_a=values[2],
            delta_r=values[3]
        )


@dataclass
class SimulationConfig:
    """
    模拟配置参数

    Attributes:
        dt: 时间步长 (s)
        t_final: 最终模拟时间 (s)
        initial_state: 初始状态向量 [u, v, w, p, q, r, x_E, y_E, z_E, phi, theta, psi]
    """
    dt: float = 0.01
    t_final: float = 200.0
    initial_state: np.ndarray = field(default_factory=lambda: np.array([
        60.0, 0.0, 0.0,    # u, v, w (机体坐标系速度) - 增加到60m/s以获得更好的升力
        0.0, 0.0, 0.0,     # p, q, r (机体坐标系角速度)
        0.0, 0.0, -1000.0, # x_E, y_E, z_E (惯性坐标系位置，z向下为正)
        0.0, 0.025, 0.0    # phi, theta, psi (欧拉角) - 设置小的初始俯仰角(约1.4度)
    ]))

    @property
    def n_steps(self) -> int:
        """返回模拟步数"""
        return int(self.t_final / self.dt)

    @property
    def initial_velocity(self) -> float:
        """返回初始速度大小"""
        return np.linalg.norm(self.initial_state[:3])

    @property
    def initial_altitude(self) -> float:
        """返回初始高度（正值）"""
        return -self.initial_state[8]


def create_default_parameters() -> Tuple[AircraftParameters, EnvironmentParameters,
                                          AeroCoefficients, SimulationConfig]:
    """
    创建默认参数集

    Returns:
        (飞机参数, 环境参数, 气动系数, 模拟配置)
    """
    return (
        AircraftParameters(),
        EnvironmentParameters(),
        AeroCoefficients(),
        SimulationConfig()
    )


# 状态向量索引常量（便于访问）
class StateIndex:
    """状态向量索引"""
    U = 0      # 机体x轴速度
    V = 1      # 机体y轴速度
    W = 2      # 机体z轴速度
    P = 3      # 滚转角速度
    Q = 4      # 俯仰角速度
    R = 5      # 偏航角速度
    X_E = 6    # 惯性x位置
    Y_E = 7    # 惯性y位置
    Z_E = 8    # 惯性z位置（向下为正）
    PHI = 9    # 滚转角
    THETA = 10 # 俯仰角
    PSI = 11   # 偏航角

    # 分组索引
    VELOCITY = slice(0, 3)
    ANGULAR_VELOCITY = slice(3, 6)
    POSITION = slice(6, 9)
    EULER_ANGLES = slice(9, 12)
