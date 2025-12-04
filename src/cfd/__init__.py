"""
CFD (计算流体动力学) 模块

该模块提供了与CFD软件（SU2/OpenFOAM）集成的功能，用于生成高精度气动数据。

子模块：
- data_manager: CFD数据管理和存储
- su2_runner: SU2 CFD求解器接口
- flight_envelope: 飞行包线定义
- interpolator: 气动数据插值
- fitting: 气动数据拟合
"""

from .data_manager import CFDDataManager, AeroDataPoint
from .su2_runner import SU2Runner, SU2Config
from .flight_envelope import FlightEnvelope, FlightCondition
from .interpolator import AeroInterpolator
from .fitting import PolynomialFitter, PhysicsBasedFitter, RBFFitter, fit_cfd_data

__all__ = [
    'CFDDataManager',
    'AeroDataPoint',
    'SU2Runner',
    'SU2Config',
    'FlightEnvelope',
    'FlightCondition',
    'AeroInterpolator',
    'PolynomialFitter',
    'PhysicsBasedFitter',
    'RBFFitter',
    'fit_cfd_data'
]
