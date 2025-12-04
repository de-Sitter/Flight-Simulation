"""
飞行模拟核心模块包

包含以下子模块：
- parameters: 飞机结构参数和环境常数
- aero_model_prototype: 简易气动模型（基于经验公式）
- rk4_solver: 四阶龙格-库塔数值积分器
- simulation: 飞行模拟主类
"""

from .parameters import (
    AircraftParameters, EnvironmentParameters, AeroCoefficients,
    ControlInputs, SimulationConfig, StateIndex
)
from .aero_model_prototype import AeroModel
from .rk4_solver import RK4Solver
from .simulation import FlightSimulation

__all__ = [
    'AircraftParameters',
    'EnvironmentParameters',
    'AeroCoefficients',
    'ControlInputs',
    'SimulationConfig',
    'StateIndex',
    'AeroModel',
    'RK4Solver',
    'FlightSimulation'
]
