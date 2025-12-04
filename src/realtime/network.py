"""
网络通信模块

该模块实现了与3D渲染引擎（Unity/Unreal）之间的UDP通信。

主要功能：
1. UDPServer: UDP服务器，发送飞行状态数据
2. UDPClient: UDP客户端，接收控制指令
3. FlightDataPacket: 飞行数据包格式定义
"""

import socket
import struct
import json
import threading
import time
from dataclasses import dataclass, asdict
from typing import Optional, Callable, Tuple, Dict, Any
from queue import Queue, Empty
import numpy as np


@dataclass
class FlightDataPacket:
    """
    飞行数据包

    包含发送给3D渲染引擎的所有飞行状态信息。
    """
    # 时间戳
    timestamp: float = 0.0

    # 位置 (m) - 惯性坐标系
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    # 姿态 (deg) - 欧拉角
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0

    # 速度 (m/s)
    airspeed: float = 0.0
    vertical_speed: float = 0.0
    ground_speed: float = 0.0

    # 角速度 (deg/s)
    roll_rate: float = 0.0
    pitch_rate: float = 0.0
    yaw_rate: float = 0.0

    # 气动参数
    alpha: float = 0.0      # 迎角 (deg)
    beta: float = 0.0       # 侧滑角 (deg)
    mach: float = 0.0       # 马赫数

    # 高度信息
    altitude: float = 0.0   # 高度 (m)
    altitude_agl: float = 0.0  # 离地高度 (m)

    # 控制面位置 (deg)
    elevator: float = 0.0
    aileron: float = 0.0
    rudder: float = 0.0
    throttle: float = 0.0

    # 状态标志
    on_ground: bool = False
    stall_warning: bool = False
    overspeed_warning: bool = False

    def to_bytes(self) -> bytes:
        """转换为二进制格式（高效传输）"""
        # 使用struct打包为二进制
        # 格式: 20个double + 3个bool
        return struct.pack(
            '!20d3?',
            self.timestamp,
            self.x, self.y, self.z,
            self.roll, self.pitch, self.yaw,
            self.airspeed, self.vertical_speed, self.ground_speed,
            self.roll_rate, self.pitch_rate, self.yaw_rate,
            self.alpha, self.beta, self.mach,
            self.altitude, self.altitude_agl,
            self.elevator, self.aileron,
            self.on_ground, self.stall_warning, self.overspeed_warning
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> 'FlightDataPacket':
        """从二进制格式解析"""
        values = struct.unpack('!20d3?', data)
        return cls(
            timestamp=values[0],
            x=values[1], y=values[2], z=values[3],
            roll=values[4], pitch=values[5], yaw=values[6],
            airspeed=values[7], vertical_speed=values[8], ground_speed=values[9],
            roll_rate=values[10], pitch_rate=values[11], yaw_rate=values[12],
            alpha=values[13], beta=values[14], mach=values[15],
            altitude=values[16], altitude_agl=values[17],
            elevator=values[18], aileron=values[19],
            on_ground=values[20], stall_warning=values[21], overspeed_warning=values[22]
        )

    def to_json(self) -> str:
        """转换为JSON格式（易于调试）"""
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, data: str) -> 'FlightDataPacket':
        """从JSON格式解析"""
        d = json.loads(data)
        return cls(**d)

    @classmethod
    def from_state_vector(cls, state: np.ndarray, t: float = 0.0) -> 'FlightDataPacket':
        """从状态向量创建数据包"""
        u, v, w = state[0], state[1], state[2]
        p, q, r = state[3], state[4], state[5]
        x_E, y_E, z_E = state[6], state[7], state[8]
        phi, theta, psi = state[9], state[10], state[11]

        # 计算空速
        airspeed = np.sqrt(u**2 + v**2 + w**2)

        # 计算迎角和侧滑角
        if abs(u) > 1e-6:
            alpha = np.rad2deg(np.arctan2(w, u))
        else:
            alpha = 0.0

        if airspeed > 1e-6:
            beta = np.rad2deg(np.arcsin(np.clip(v / airspeed, -1, 1)))
        else:
            beta = 0.0

        # 高度（z向下为正）
        altitude = -z_E

        return cls(
            timestamp=t,
            x=x_E, y=y_E, z=-z_E,  # z转为向上为正
            roll=np.rad2deg(phi),
            pitch=np.rad2deg(theta),
            yaw=np.rad2deg(psi),
            airspeed=airspeed,
            vertical_speed=-w * np.cos(theta) + u * np.sin(theta),
            ground_speed=np.sqrt(u**2 + v**2) * np.cos(theta),
            roll_rate=np.rad2deg(p),
            pitch_rate=np.rad2deg(q),
            yaw_rate=np.rad2deg(r),
            alpha=alpha,
            beta=beta,
            mach=airspeed / 340.0,
            altitude=altitude,
            altitude_agl=altitude,  # 简化处理
            on_ground=(altitude < 1.0),
            stall_warning=(alpha > 15.0),
            overspeed_warning=(airspeed > 200.0)
        )


@dataclass
class ControlPacket:
    """
    控制指令包

    从3D引擎或控制器接收的控制指令。
    """
    throttle: float = 0.5      # 油门 (0-1)
    elevator: float = 0.0      # 升降舵 (-1 to 1)
    aileron: float = 0.0       # 副翼 (-1 to 1)
    rudder: float = 0.0        # 方向舵 (-1 to 1)
    flaps: float = 0.0         # 襟翼 (0-1)
    gear: bool = True          # 起落架
    brake: float = 0.0         # 刹车 (0-1)

    # 特殊指令
    reset: bool = False        # 重置模拟
    pause: bool = False        # 暂停模拟

    def to_bytes(self) -> bytes:
        """转换为二进制"""
        return struct.pack(
            '!5f2?2?',
            self.throttle, self.elevator, self.aileron,
            self.rudder, self.flaps,
            self.gear, self.brake > 0.5,
            self.reset, self.pause
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> 'ControlPacket':
        """从二进制解析"""
        values = struct.unpack('!5f2?2?', data)
        return cls(
            throttle=values[0],
            elevator=values[1],
            aileron=values[2],
            rudder=values[3],
            flaps=values[4],
            gear=values[5],
            brake=1.0 if values[6] else 0.0,
            reset=values[7],
            pause=values[8]
        )

    def to_json(self) -> str:
        """转换为JSON"""
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, data: str) -> 'ControlPacket':
        """从JSON解析"""
        return cls(**json.loads(data))


class UDPServer:
    """
    UDP服务器

    发送飞行状态数据到3D渲染引擎。
    """

    def __init__(
        self,
        host: str = '127.0.0.1',
        port: int = 5000,
        use_json: bool = False
    ):
        """
        初始化UDP服务器

        Args:
            host: 目标主机地址
            port: 目标端口
            use_json: 是否使用JSON格式（否则使用二进制）
        """
        self.host = host
        self.port = port
        self.use_json = use_json

        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._running = False
        self._send_count = 0

    def send(self, packet: FlightDataPacket) -> None:
        """发送飞行数据包"""
        if self.use_json:
            data = packet.to_json().encode('utf-8')
        else:
            data = packet.to_bytes()

        try:
            self.socket.sendto(data, (self.host, self.port))
            self._send_count += 1
        except Exception as e:
            print(f"发送失败: {e}")

    def send_state(self, state: np.ndarray, t: float = 0.0) -> None:
        """直接发送状态向量"""
        packet = FlightDataPacket.from_state_vector(state, t)
        self.send(packet)

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'send_count': self._send_count,
            'target': f"{self.host}:{self.port}"
        }

    def close(self) -> None:
        """关闭服务器"""
        self.socket.close()


class UDPClient:
    """
    UDP客户端

    接收来自3D引擎或控制器的控制指令。
    """

    def __init__(
        self,
        host: str = '0.0.0.0',
        port: int = 5001,
        use_json: bool = False,
        buffer_size: int = 1024
    ):
        """
        初始化UDP客户端

        Args:
            host: 监听地址
            port: 监听端口
            use_json: 是否使用JSON格式
            buffer_size: 接收缓冲区大小
        """
        self.host = host
        self.port = port
        self.use_json = use_json
        self.buffer_size = buffer_size

        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind((host, port))
        self.socket.setblocking(False)

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._queue: Queue = Queue(maxsize=10)
        self._latest_control: ControlPacket = ControlPacket()
        self._recv_count = 0

    def start(self) -> None:
        """启动接收线程"""
        if self._running:
            return

        self._running = True
        self._thread = threading.Thread(target=self._receive_loop, daemon=True)
        self._thread.start()
        print(f"UDP客户端已启动，监听 {self.host}:{self.port}")

    def stop(self) -> None:
        """停止接收线程"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        self.socket.close()

    def _receive_loop(self) -> None:
        """接收循环"""
        while self._running:
            try:
                data, addr = self.socket.recvfrom(self.buffer_size)

                if self.use_json:
                    packet = ControlPacket.from_json(data.decode('utf-8'))
                else:
                    packet = ControlPacket.from_bytes(data)

                self._latest_control = packet
                self._recv_count += 1

                # 放入队列（如果满则丢弃旧数据）
                if self._queue.full():
                    try:
                        self._queue.get_nowait()
                    except Empty:
                        pass
                self._queue.put(packet)

            except BlockingIOError:
                time.sleep(0.001)  # 无数据时短暂休眠
            except Exception as e:
                if self._running:
                    print(f"接收错误: {e}")

    def get_control(self) -> ControlPacket:
        """获取最新的控制指令"""
        return self._latest_control

    def get_control_blocking(self, timeout: float = 1.0) -> Optional[ControlPacket]:
        """阻塞等待控制指令"""
        try:
            return self._queue.get(timeout=timeout)
        except Empty:
            return None

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'recv_count': self._recv_count,
            'listening': f"{self.host}:{self.port}",
            'queue_size': self._queue.qsize()
        }


class NetworkManager:
    """
    网络管理器

    统一管理发送和接收。
    """

    def __init__(
        self,
        send_host: str = '127.0.0.1',
        send_port: int = 5000,
        recv_port: int = 5001,
        use_json: bool = False
    ):
        """初始化网络管理器"""
        self.server = UDPServer(send_host, send_port, use_json)
        self.client = UDPClient('0.0.0.0', recv_port, use_json)

    def start(self) -> None:
        """启动网络服务"""
        self.client.start()
        print(f"发送目标: {self.server.host}:{self.server.port}")

    def stop(self) -> None:
        """停止网络服务"""
        self.client.stop()
        self.server.close()

    def send_state(self, state: np.ndarray, t: float = 0.0) -> None:
        """发送飞行状态"""
        self.server.send_state(state, t)

    def get_control(self) -> ControlPacket:
        """获取控制指令"""
        return self.client.get_control()

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'server': self.server.get_stats(),
            'client': self.client.get_stats()
        }
