"""
实时飞行模拟模块

该模块提供了实时飞行模拟所需的组件：
- network: UDP网络通信（与3D引擎通信）
- input_handler: 控制输入处理（键盘/手柄）
- realtime_sim: 实时模拟器主循环
"""

from .network import UDPServer, UDPClient, FlightDataPacket
from .input_handler import InputHandler, KeyboardInput, JoystickInput
from .realtime_sim import RealtimeSimulator

__all__ = [
    'UDPServer',
    'UDPClient',
    'FlightDataPacket',
    'InputHandler',
    'KeyboardInput',
    'JoystickInput',
    'RealtimeSimulator'
]
