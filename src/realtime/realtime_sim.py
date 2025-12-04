"""
实时模拟器模块

该模块实现了实时飞行模拟的主循环，包括：
1. 固定时间步长的物理更新
2. 实时控制输入处理
3. 网络数据发送
4. 状态监控和显示
"""

import time
import threading
from dataclasses import dataclass
from typing import Optional, Callable, List, Dict, Any
from enum import Enum
import numpy as np

from ..parameters import (
    AircraftParameters, EnvironmentParameters, AeroCoefficients,
    SimulationConfig, ControlInputs, StateIndex
)
from ..rk4_solver import RK4Solver, create_rk4_solver
from ..aero_model_prototype import create_aero_model
from .network import NetworkManager, FlightDataPacket
from .input_handler import InputHandler, ControlState, KeyboardInput


class SimulatorState(Enum):
    """模拟器状态"""
    STOPPED = 'stopped'
    RUNNING = 'running'
    PAUSED = 'paused'


@dataclass
class SimulatorStats:
    """模拟器统计信息"""
    sim_time: float = 0.0           # 模拟时间
    real_time: float = 0.0          # 真实时间
    time_ratio: float = 1.0         # 时间比率（实时=1.0）
    frame_count: int = 0            # 帧数
    fps: float = 0.0                # 帧率
    physics_updates: int = 0        # 物理更新次数
    network_sends: int = 0          # 网络发送次数

    # 飞行状态摘要
    altitude: float = 0.0
    airspeed: float = 0.0
    vertical_speed: float = 0.0
    heading: float = 0.0


class RealtimeSimulator:
    """
    实时飞行模拟器

    实现固定时间步长的实时模拟，支持控制输入和网络通信。
    """

    def __init__(
        self,
        aircraft: Optional[AircraftParameters] = None,
        environment: Optional[EnvironmentParameters] = None,
        aero_coefficients: Optional[AeroCoefficients] = None,
        dt: float = 0.01,
        network_rate: float = 50.0,
        use_simple_aero: bool = True
    ):
        """
        初始化实时模拟器

        Args:
            aircraft: 飞机参数
            environment: 环境参数
            aero_coefficients: 气动系数
            dt: 物理时间步长 (s)
            network_rate: 网络发送频率 (Hz)
            use_simple_aero: 是否使用简化气动模型
        """
        self.aircraft = aircraft or AircraftParameters()
        self.environment = environment or EnvironmentParameters()
        self.aero_coefficients = aero_coefficients or AeroCoefficients()
        self.dt = dt
        self.network_rate = network_rate

        # 创建求解器
        self.solver = create_rk4_solver(
            self.aircraft, self.environment, self.aero_coefficients,
            simple_aero=use_simple_aero
        )

        # 状态
        self.state = self._create_initial_state()
        self.sim_time = 0.0
        self.sim_state = SimulatorState.STOPPED

        # 控制
        self.control_state = ControlState()
        self.input_handler: Optional[InputHandler] = None

        # 网络
        self.network: Optional[NetworkManager] = None

        # 统计
        self.stats = SimulatorStats()

        # 线程
        self._running = False
        self._physics_thread: Optional[threading.Thread] = None
        self._network_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # 回调
        self._state_callbacks: List[Callable[[np.ndarray, float], None]] = []
        self._event_callbacks: List[Callable[[str, Any], None]] = []

        # 可调参数
        self.adjustable_params = {
            'CL_alpha': self.aero_coefficients.CL_alpha,
            'CD0': self.aero_coefficients.CD0,
            'CM_alpha': self.aero_coefficients.CM_alpha,
        }

    def _create_initial_state(self) -> np.ndarray:
        """创建初始状态向量"""
        return np.array([
            50.0, 0.0, 0.0,     # u, v, w - 初始速度50 m/s
            0.0, 0.0, 0.0,      # p, q, r - 无旋转
            0.0, 0.0, -1000.0,  # x, y, z - 高度1000m
            0.0, 0.0, 0.0       # phi, theta, psi - 水平姿态
        ])

    def reset(self, initial_state: Optional[np.ndarray] = None) -> None:
        """
        重置模拟器

        Args:
            initial_state: 初始状态向量，为None则使用默认值
        """
        with self._lock:
            self.state = initial_state.copy() if initial_state is not None else self._create_initial_state()
            self.sim_time = 0.0
            self.stats = SimulatorStats()

        self._trigger_event('reset', {'time': self.sim_time})

    def set_input_handler(self, handler: InputHandler) -> None:
        """设置输入处理器"""
        self.input_handler = handler

    def enable_network(
        self,
        send_host: str = '127.0.0.1',
        send_port: int = 5000,
        recv_port: int = 5001
    ) -> None:
        """
        启用网络通信

        Args:
            send_host: 发送目标地址
            send_port: 发送端口
            recv_port: 接收端口
        """
        self.network = NetworkManager(send_host, send_port, recv_port)

    def start(self) -> None:
        """启动模拟器"""
        if self._running:
            return

        self._running = True
        self.sim_state = SimulatorState.RUNNING

        # 启动输入处理
        if self.input_handler:
            self.input_handler.start()

        # 启动网络
        if self.network:
            self.network.start()

        # 启动物理线程
        self._physics_thread = threading.Thread(
            target=self._physics_loop,
            daemon=True,
            name="PhysicsThread"
        )
        self._physics_thread.start()

        # 启动网络发送线程
        if self.network:
            self._network_thread = threading.Thread(
                target=self._network_loop,
                daemon=True,
                name="NetworkThread"
            )
            self._network_thread.start()

        print("实时模拟器已启动")
        self._trigger_event('start', {})

    def stop(self) -> None:
        """停止模拟器"""
        self._running = False
        self.sim_state = SimulatorState.STOPPED

        # 停止输入处理
        if self.input_handler:
            self.input_handler.stop()

        # 停止网络
        if self.network:
            self.network.stop()

        # 等待线程结束
        if self._physics_thread:
            self._physics_thread.join(timeout=1.0)
        if self._network_thread:
            self._network_thread.join(timeout=1.0)

        print("实时模拟器已停止")
        self._trigger_event('stop', {})

    def pause(self) -> None:
        """暂停模拟"""
        self.sim_state = SimulatorState.PAUSED
        self._trigger_event('pause', {})

    def resume(self) -> None:
        """恢复模拟"""
        self.sim_state = SimulatorState.RUNNING
        self._trigger_event('resume', {})

    def _physics_loop(self) -> None:
        """物理更新主循环"""
        last_time = time.perf_counter()
        accumulator = 0.0
        fps_counter = 0
        fps_timer = time.perf_counter()

        while self._running:
            current_time = time.perf_counter()
            frame_time = current_time - last_time
            last_time = current_time

            # 限制最大帧时间，防止螺旋死亡
            if frame_time > 0.25:
                frame_time = 0.25

            accumulator += frame_time

            # 获取控制输入
            if self.input_handler:
                self.control_state = self.input_handler.get_state()

                # 处理特殊请求
                if self.control_state.reset_request:
                    self.reset()
                if self.control_state.pause_request:
                    if self.sim_state == SimulatorState.RUNNING:
                        self.pause()
                    else:
                        self.resume()

            # 固定时间步长更新
            while accumulator >= self.dt and self.sim_state == SimulatorState.RUNNING:
                self._physics_step()
                accumulator -= self.dt
                self.stats.physics_updates += 1

            # 更新统计
            fps_counter += 1
            if current_time - fps_timer >= 1.0:
                self.stats.fps = fps_counter / (current_time - fps_timer)
                fps_counter = 0
                fps_timer = current_time

            self.stats.frame_count += 1
            self.stats.real_time = current_time

            # 限制循环速率
            time.sleep(0.001)

    def _physics_step(self) -> None:
        """执行一个物理时间步"""
        # 转换控制输入
        inputs = self.control_state.to_control_inputs()

        # RK4积分
        with self._lock:
            self.state = self.solver.step(self.state, inputs, self.dt)
            self.sim_time += self.dt

        # 检查边界条件
        self._check_boundaries()

        # 更新统计
        self._update_stats()

        # 触发回调
        for callback in self._state_callbacks:
            try:
                callback(self.state.copy(), self.sim_time)
            except Exception as e:
                print(f"状态回调错误: {e}")

    def _check_boundaries(self) -> None:
        """检查边界条件"""
        # 地面碰撞
        if self.state[StateIndex.Z_E] > 0:
            self._trigger_event('ground_collision', {'time': self.sim_time})

            # 简单的地面处理：停止下降
            self.state[StateIndex.Z_E] = 0
            self.state[StateIndex.W] = 0
            # 减速
            self.state[StateIndex.U] *= 0.99

        # 失速警告
        u, v, w = self.state[StateIndex.VELOCITY]
        V = np.linalg.norm([u, v, w])
        if V > 1e-6:
            alpha = np.rad2deg(np.arctan2(w, u))
            if alpha > 15:
                self._trigger_event('stall_warning', {'alpha': alpha})

    def _update_stats(self) -> None:
        """更新统计信息"""
        self.stats.sim_time = self.sim_time
        self.stats.altitude = -self.state[StateIndex.Z_E]
        self.stats.airspeed = np.linalg.norm(self.state[StateIndex.VELOCITY])
        self.stats.vertical_speed = -self.state[StateIndex.W]
        self.stats.heading = np.rad2deg(self.state[StateIndex.PSI])

        if self.stats.real_time > 0:
            self.stats.time_ratio = self.stats.sim_time / self.stats.real_time

    def _network_loop(self) -> None:
        """网络发送循环"""
        interval = 1.0 / self.network_rate

        while self._running:
            if self.network and self.sim_state == SimulatorState.RUNNING:
                with self._lock:
                    state_copy = self.state.copy()
                    t = self.sim_time

                # 发送状态
                self.network.send_state(state_copy, t)
                self.stats.network_sends += 1

            time.sleep(interval)

    def _trigger_event(self, event_name: str, data: Any) -> None:
        """触发事件"""
        for callback in self._event_callbacks:
            try:
                callback(event_name, data)
            except Exception as e:
                print(f"事件回调错误: {e}")

    def add_state_callback(self, callback: Callable[[np.ndarray, float], None]) -> None:
        """添加状态更新回调"""
        self._state_callbacks.append(callback)

    def add_event_callback(self, callback: Callable[[str, Any], None]) -> None:
        """添加事件回调"""
        self._event_callbacks.append(callback)

    def get_state(self) -> np.ndarray:
        """获取当前状态"""
        with self._lock:
            return self.state.copy()

    def get_stats(self) -> SimulatorStats:
        """获取统计信息"""
        return self.stats

    def get_flight_data(self) -> FlightDataPacket:
        """获取飞行数据包"""
        with self._lock:
            return FlightDataPacket.from_state_vector(self.state, self.sim_time)

    def set_parameter(self, name: str, value: float) -> None:
        """
        设置可调参数

        用于模拟结冰、损伤等特殊飞行条件。

        Args:
            name: 参数名称
            value: 参数值
        """
        if name in self.adjustable_params:
            self.adjustable_params[name] = value

            # 更新气动系数
            if hasattr(self.aero_coefficients, name):
                setattr(self.aero_coefficients, name, value)

            # 重新创建气动模型
            self.solver.aero_model = create_aero_model(
                self.aircraft, self.environment, self.aero_coefficients
            )

            self._trigger_event('parameter_changed', {'name': name, 'value': value})

    def print_status(self) -> None:
        """打印当前状态"""
        stats = self.stats
        flight = self.get_flight_data()

        print(f"\n--- 模拟状态 [{self.sim_state.value}] ---")
        print(f"模拟时间: {stats.sim_time:.2f}s | FPS: {stats.fps:.1f} | 时间比: {stats.time_ratio:.2f}")
        print(f"高度: {flight.altitude:.1f}m | 空速: {flight.airspeed:.1f}m/s | 垂直: {flight.vertical_speed:+.1f}m/s")
        print(f"姿态: R={flight.roll:.1f}° P={flight.pitch:.1f}° Y={flight.yaw:.1f}°")
        print(f"控制: T={self.control_state.throttle:.0%} E={self.control_state.elevator:+.2f} "
              f"A={self.control_state.aileron:+.2f} R={self.control_state.rudder:+.2f}")


def run_realtime_simulation(
    duration: Optional[float] = None,
    enable_network: bool = False,
    network_host: str = '127.0.0.1',
    network_port: int = 5000
) -> None:
    """
    运行实时模拟的便捷函数

    Args:
        duration: 运行时长（秒），None为无限运行
        enable_network: 是否启用网络
        network_host: 网络目标地址
        network_port: 网络端口
    """
    # 创建模拟器
    sim = RealtimeSimulator()

    # 设置输入
    sim.set_input_handler(KeyboardInput())

    # 启用网络
    if enable_network:
        sim.enable_network(network_host, network_port)

    # 添加状态打印回调
    last_print = [0.0]

    def print_callback(state, t):
        if t - last_print[0] >= 1.0:
            sim.print_status()
            last_print[0] = t

    sim.add_state_callback(print_callback)

    # 启动
    try:
        sim.start()

        if duration:
            time.sleep(duration)
        else:
            print("按 Ctrl+C 停止模拟")
            while True:
                time.sleep(1)

    except KeyboardInterrupt:
        print("\n正在停止...")
    finally:
        sim.stop()
