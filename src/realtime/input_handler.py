"""
控制输入处理模块

该模块处理来自不同输入设备的飞行控制输入：
1. 键盘输入
2. 游戏手柄/摇杆输入
3. 网络输入（来自3D引擎）

支持输入映射、死区处理和平滑滤波。
"""

import time
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, Callable, Any, List
from enum import Enum
import numpy as np

# 尝试导入pygame（用于手柄支持）
try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False


class ControlAxis(Enum):
    """控制轴枚举"""
    THROTTLE = 'throttle'
    ELEVATOR = 'elevator'
    AILERON = 'aileron'
    RUDDER = 'rudder'
    FLAPS = 'flaps'
    BRAKE = 'brake'


@dataclass
class ControlState:
    """
    控制状态

    存储当前的所有控制输入值。
    """
    throttle: float = 0.5      # 油门 (0-1)
    elevator: float = 0.0      # 升降舵 (-1 to 1, 正值拉杆)
    aileron: float = 0.0       # 副翼 (-1 to 1, 正值右滚)
    rudder: float = 0.0        # 方向舵 (-1 to 1, 正值右偏)
    flaps: float = 0.0         # 襟翼 (0-1)
    brake: float = 0.0         # 刹车 (0-1)

    # 特殊按钮状态
    gear_toggle: bool = False  # 起落架切换
    reset_request: bool = False  # 重置请求
    pause_request: bool = False  # 暂停请求

    def to_control_inputs(self):
        """转换为ControlInputs对象"""
        from ..parameters import ControlInputs

        # 将-1到1的范围转换为弧度（假设最大偏转30度）
        max_deflection = np.deg2rad(30.0)

        return ControlInputs(
            throttle=np.clip(self.throttle, 0.0, 1.0),
            delta_e=-self.elevator * max_deflection,  # 负号：拉杆抬头
            delta_a=self.aileron * max_deflection,
            delta_r=self.rudder * max_deflection
        )

    def copy(self) -> 'ControlState':
        """创建副本"""
        return ControlState(
            throttle=self.throttle,
            elevator=self.elevator,
            aileron=self.aileron,
            rudder=self.rudder,
            flaps=self.flaps,
            brake=self.brake,
            gear_toggle=self.gear_toggle,
            reset_request=self.reset_request,
            pause_request=self.pause_request
        )


@dataclass
class AxisConfig:
    """轴配置"""
    deadzone: float = 0.05      # 死区
    sensitivity: float = 1.0    # 灵敏度
    invert: bool = False        # 反向
    smoothing: float = 0.0      # 平滑系数 (0-1)

    _prev_value: float = field(default=0.0, repr=False)

    def process(self, value: float) -> float:
        """处理输入值"""
        # 死区处理
        if abs(value) < self.deadzone:
            value = 0.0
        else:
            # 重新映射，去除死区
            sign = 1 if value > 0 else -1
            value = sign * (abs(value) - self.deadzone) / (1 - self.deadzone)

        # 灵敏度
        value *= self.sensitivity

        # 反向
        if self.invert:
            value = -value

        # 平滑
        if self.smoothing > 0:
            value = self._prev_value * self.smoothing + value * (1 - self.smoothing)
            self._prev_value = value

        return np.clip(value, -1.0, 1.0)


class InputHandler(ABC):
    """
    输入处理器基类

    定义了输入处理的通用接口。
    """

    def __init__(self):
        self.control_state = ControlState()
        self._running = False
        self._callbacks: List[Callable[[ControlState], None]] = []

    @abstractmethod
    def start(self) -> None:
        """启动输入处理"""
        pass

    @abstractmethod
    def stop(self) -> None:
        """停止输入处理"""
        pass

    @abstractmethod
    def update(self) -> None:
        """更新输入状态"""
        pass

    def get_state(self) -> ControlState:
        """获取当前控制状态"""
        return self.control_state.copy()

    def add_callback(self, callback: Callable[[ControlState], None]) -> None:
        """添加状态变化回调"""
        self._callbacks.append(callback)

    def _notify_callbacks(self) -> None:
        """通知所有回调"""
        for callback in self._callbacks:
            try:
                callback(self.control_state)
            except Exception as e:
                print(f"回调错误: {e}")


class KeyboardInput(InputHandler):
    """
    键盘输入处理器

    使用键盘控制飞机：
    - W/S: 俯仰（升降舵）
    - A/D: 滚转（副翼）
    - Q/E: 偏航（方向舵）
    - Shift/Ctrl: 油门增减
    - F: 襟翼
    - G: 起落架
    - B: 刹车
    - R: 重置
    - P: 暂停
    """

    def __init__(self, poll_rate: float = 100.0):
        """
        初始化

        Args:
            poll_rate: 轮询频率 (Hz)
        """
        super().__init__()
        self.poll_rate = poll_rate
        self._thread: Optional[threading.Thread] = None
        self._keys_pressed: set = set()

        # 轴配置
        self.axis_configs = {
            'elevator': AxisConfig(sensitivity=1.0),
            'aileron': AxisConfig(sensitivity=1.0),
            'rudder': AxisConfig(sensitivity=0.5),
        }

        # 键盘到控制的映射
        self.key_rate = 2.0  # 每秒变化率

    def start(self) -> None:
        """启动键盘监听"""
        if self._running:
            return

        self._running = True
        self._thread = threading.Thread(target=self._input_loop, daemon=True)
        self._thread.start()
        print("键盘输入已启动")
        print("控制说明: W/S-俯仰, A/D-滚转, Q/E-偏航, Shift/Ctrl-油门")

    def stop(self) -> None:
        """停止键盘监听"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)

    def update(self) -> None:
        """更新控制状态（基于当前按键）"""
        dt = 1.0 / self.poll_rate

        # 俯仰控制
        if 'w' in self._keys_pressed:
            self.control_state.elevator = min(1.0, self.control_state.elevator + self.key_rate * dt)
        elif 's' in self._keys_pressed:
            self.control_state.elevator = max(-1.0, self.control_state.elevator - self.key_rate * dt)
        else:
            # 回中
            self.control_state.elevator *= 0.95

        # 滚转控制
        if 'd' in self._keys_pressed:
            self.control_state.aileron = min(1.0, self.control_state.aileron + self.key_rate * dt)
        elif 'a' in self._keys_pressed:
            self.control_state.aileron = max(-1.0, self.control_state.aileron - self.key_rate * dt)
        else:
            self.control_state.aileron *= 0.95

        # 偏航控制
        if 'e' in self._keys_pressed:
            self.control_state.rudder = min(1.0, self.control_state.rudder + self.key_rate * dt)
        elif 'q' in self._keys_pressed:
            self.control_state.rudder = max(-1.0, self.control_state.rudder - self.key_rate * dt)
        else:
            self.control_state.rudder *= 0.95

        # 油门控制
        if 'shift' in self._keys_pressed:
            self.control_state.throttle = min(1.0, self.control_state.throttle + 0.5 * dt)
        elif 'ctrl' in self._keys_pressed:
            self.control_state.throttle = max(0.0, self.control_state.throttle - 0.5 * dt)

        # 清除单次触发标志
        self.control_state.gear_toggle = False
        self.control_state.reset_request = False
        self.control_state.pause_request = False

    def _input_loop(self) -> None:
        """输入循环（需要平台特定实现）"""
        # 注意：这里提供一个简化的实现
        # 实际使用时需要使用pynput或pygame等库

        print("注意: 键盘输入需要GUI窗口焦点")
        print("建议使用 realtime_sim.py 中的GUI版本")

        while self._running:
            self.update()
            self._notify_callbacks()
            time.sleep(1.0 / self.poll_rate)

    def set_key(self, key: str, pressed: bool) -> None:
        """设置按键状态（供外部调用）"""
        key = key.lower()
        if pressed:
            self._keys_pressed.add(key)

            # 处理单次触发按键
            if key == 'g':
                self.control_state.gear_toggle = True
            elif key == 'r':
                self.control_state.reset_request = True
            elif key == 'p':
                self.control_state.pause_request = True
        else:
            self._keys_pressed.discard(key)


class JoystickInput(InputHandler):
    """
    游戏手柄/摇杆输入处理器

    支持标准游戏手柄和飞行摇杆。
    """

    def __init__(self, joystick_id: int = 0, poll_rate: float = 100.0):
        """
        初始化

        Args:
            joystick_id: 手柄ID
            poll_rate: 轮询频率
        """
        super().__init__()
        self.joystick_id = joystick_id
        self.poll_rate = poll_rate
        self._thread: Optional[threading.Thread] = None
        self._joystick = None

        # 轴映射（根据手柄类型调整）
        self.axis_mapping = {
            0: 'aileron',    # 左摇杆X
            1: 'elevator',   # 左摇杆Y
            2: 'throttle',   # 左扳机/油门
            3: 'rudder',     # 右摇杆X
        }

        # 轴配置
        self.axis_configs = {
            'elevator': AxisConfig(deadzone=0.1, invert=True),
            'aileron': AxisConfig(deadzone=0.1),
            'rudder': AxisConfig(deadzone=0.15),
            'throttle': AxisConfig(deadzone=0.05),
        }

        # 按钮映射
        self.button_mapping = {
            0: 'gear_toggle',  # A按钮
            1: 'brake',        # B按钮
            6: 'reset',        # Back按钮
            7: 'pause',        # Start按钮
        }

    def start(self) -> None:
        """启动手柄输入"""
        if not PYGAME_AVAILABLE:
            print("警告: pygame未安装，手柄输入不可用")
            print("安装: pip install pygame")
            return

        if self._running:
            return

        # 初始化pygame
        pygame.init()
        pygame.joystick.init()

        # 检查手柄
        joystick_count = pygame.joystick.get_count()
        if joystick_count == 0:
            print("警告: 未检测到手柄")
            return

        if self.joystick_id >= joystick_count:
            print(f"警告: 手柄ID {self.joystick_id} 无效，可用: 0-{joystick_count-1}")
            return

        # 初始化手柄
        self._joystick = pygame.joystick.Joystick(self.joystick_id)
        self._joystick.init()

        print(f"手柄已连接: {self._joystick.get_name()}")
        print(f"  轴数: {self._joystick.get_numaxes()}")
        print(f"  按钮数: {self._joystick.get_numbuttons()}")

        self._running = True
        self._thread = threading.Thread(target=self._input_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """停止手柄输入"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)

        if PYGAME_AVAILABLE and self._joystick:
            pygame.joystick.quit()
            pygame.quit()

    def update(self) -> None:
        """更新控制状态"""
        if not self._joystick:
            return

        pygame.event.pump()

        # 读取轴
        for axis_id, axis_name in self.axis_mapping.items():
            if axis_id < self._joystick.get_numaxes():
                raw_value = self._joystick.get_axis(axis_id)

                if axis_name in self.axis_configs:
                    value = self.axis_configs[axis_name].process(raw_value)
                else:
                    value = raw_value

                # 特殊处理油门（从-1~1转换为0~1）
                if axis_name == 'throttle':
                    value = (value + 1) / 2

                setattr(self.control_state, axis_name, value)

        # 读取按钮
        self.control_state.gear_toggle = False
        self.control_state.reset_request = False
        self.control_state.pause_request = False

        for button_id, action in self.button_mapping.items():
            if button_id < self._joystick.get_numbuttons():
                pressed = self._joystick.get_button(button_id)
                if pressed:
                    if action == 'gear_toggle':
                        self.control_state.gear_toggle = True
                    elif action == 'reset':
                        self.control_state.reset_request = True
                    elif action == 'pause':
                        self.control_state.pause_request = True
                    elif action == 'brake':
                        self.control_state.brake = 1.0
                else:
                    if action == 'brake':
                        self.control_state.brake = 0.0

    def _input_loop(self) -> None:
        """输入循环"""
        while self._running:
            self.update()
            self._notify_callbacks()
            time.sleep(1.0 / self.poll_rate)


class CompositeInput(InputHandler):
    """
    复合输入处理器

    组合多个输入源，优先级从高到低。
    """

    def __init__(self, handlers: Optional[List[InputHandler]] = None):
        super().__init__()
        self.handlers = handlers or []

    def add_handler(self, handler: InputHandler) -> None:
        """添加输入处理器"""
        self.handlers.append(handler)

    def start(self) -> None:
        """启动所有处理器"""
        self._running = True
        for handler in self.handlers:
            try:
                handler.start()
            except Exception as e:
                print(f"启动失败: {e}")

    def stop(self) -> None:
        """停止所有处理器"""
        self._running = False
        for handler in self.handlers:
            try:
                handler.stop()
            except Exception:
                pass

    def update(self) -> None:
        """更新并合并所有输入"""
        for handler in self.handlers:
            handler.update()

        # 使用第一个有有效输入的处理器
        for handler in self.handlers:
            state = handler.get_state()
            # 检查是否有有效输入
            if (abs(state.elevator) > 0.01 or
                abs(state.aileron) > 0.01 or
                abs(state.rudder) > 0.01):
                self.control_state = state
                break

    def get_state(self) -> ControlState:
        """获取合并后的控制状态"""
        self.update()
        return self.control_state.copy()


def create_input_handler(
    use_joystick: bool = True,
    use_keyboard: bool = True
) -> InputHandler:
    """
    创建输入处理器的工厂函数

    Args:
        use_joystick: 是否使用手柄
        use_keyboard: 是否使用键盘

    Returns:
        InputHandler实例
    """
    handlers = []

    if use_joystick and PYGAME_AVAILABLE:
        pygame.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() > 0:
            handlers.append(JoystickInput())
        pygame.quit()

    if use_keyboard:
        handlers.append(KeyboardInput())

    if len(handlers) == 0:
        return KeyboardInput()
    elif len(handlers) == 1:
        return handlers[0]
    else:
        composite = CompositeInput(handlers)
        return composite
