#!/usr/bin/env python3
"""
实时飞行模拟器 - 带GUI控制面板

该脚本提供了一个带图形界面的实时飞行模拟器，包括：
1. 飞行状态显示（高度、速度、姿态等）
2. 控制输入滑块
3. 可调气动参数（模拟结冰、损伤）
4. 实时曲线图

运行方法：
    python realtime_gui.py

依赖：
    pip install matplotlib numpy
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.animation import FuncAnimation
import tkinter as tk
from tkinter import ttk
import threading
import time
from collections import deque

# 添加项目路径
sys.path.insert(0, '.')

from src.parameters import AircraftParameters, EnvironmentParameters, AeroCoefficients, StateIndex
from src.rk4_solver import create_rk4_solver
from src.realtime.input_handler import ControlState


class FlightInstruments:
    """飞行仪表显示"""

    def __init__(self, parent):
        self.frame = ttk.LabelFrame(parent, text="Flight Instruments", padding=10)

        # 创建标签
        self.labels = {}
        instruments = [
            ('altitude', 'Altitude', 'm'),
            ('airspeed', 'Airspeed', 'm/s'),
            ('vertical_speed', 'V/S', 'm/s'),
            ('heading', 'Heading', '°'),
            ('roll', 'Roll', '°'),
            ('pitch', 'Pitch', '°'),
            ('alpha', 'AoA', '°'),
            ('throttle', 'Throttle', '%'),
        ]

        for i, (key, name, unit) in enumerate(instruments):
            row = i // 2
            col = (i % 2) * 2

            ttk.Label(self.frame, text=f"{name}:").grid(row=row, column=col, sticky='e', padx=5)
            self.labels[key] = ttk.Label(self.frame, text=f"0.0 {unit}", width=12)
            self.labels[key].grid(row=row, column=col+1, sticky='w', padx=5)

    def update(self, state: np.ndarray, control: ControlState):
        """更新显示"""
        u, v, w = state[StateIndex.VELOCITY]
        phi, theta, psi = state[StateIndex.EULER_ANGLES]

        altitude = -state[StateIndex.Z_E]
        airspeed = np.linalg.norm([u, v, w])
        vs = -w * np.cos(theta) + u * np.sin(theta)

        if airspeed > 1e-6:
            alpha = np.rad2deg(np.arctan2(w, u))
        else:
            alpha = 0

        self.labels['altitude'].config(text=f"{altitude:.1f} m")
        self.labels['airspeed'].config(text=f"{airspeed:.1f} m/s")
        self.labels['vertical_speed'].config(text=f"{vs:+.1f} m/s")
        self.labels['heading'].config(text=f"{np.rad2deg(psi):.1f}°")
        self.labels['roll'].config(text=f"{np.rad2deg(phi):.1f}°")
        self.labels['pitch'].config(text=f"{np.rad2deg(theta):.1f}°")
        self.labels['alpha'].config(text=f"{alpha:.1f}°")
        self.labels['throttle'].config(text=f"{control.throttle*100:.0f}%")


class ControlPanel:
    """控制面板"""

    def __init__(self, parent, on_change_callback):
        self.frame = ttk.LabelFrame(parent, text="Flight Controls", padding=10)
        self.callback = on_change_callback

        self.controls = {}

        # 油门
        ttk.Label(self.frame, text="Throttle:").grid(row=0, column=0, sticky='e')
        self.controls['throttle'] = tk.Scale(
            self.frame, from_=0, to=100, orient='horizontal',
            command=lambda v: self._on_change('throttle', float(v)/100)
        )
        self.controls['throttle'].set(50)
        self.controls['throttle'].grid(row=0, column=1, sticky='ew')

        # 升降舵
        ttk.Label(self.frame, text="Elevator:").grid(row=1, column=0, sticky='e')
        self.controls['elevator'] = tk.Scale(
            self.frame, from_=-100, to=100, orient='horizontal',
            command=lambda v: self._on_change('elevator', float(v)/100)
        )
        self.controls['elevator'].set(0)
        self.controls['elevator'].grid(row=1, column=1, sticky='ew')

        # 副翼
        ttk.Label(self.frame, text="Aileron:").grid(row=2, column=0, sticky='e')
        self.controls['aileron'] = tk.Scale(
            self.frame, from_=-100, to=100, orient='horizontal',
            command=lambda v: self._on_change('aileron', float(v)/100)
        )
        self.controls['aileron'].set(0)
        self.controls['aileron'].grid(row=2, column=1, sticky='ew')

        # 方向舵
        ttk.Label(self.frame, text="Rudder:").grid(row=3, column=0, sticky='e')
        self.controls['rudder'] = tk.Scale(
            self.frame, from_=-100, to=100, orient='horizontal',
            command=lambda v: self._on_change('rudder', float(v)/100)
        )
        self.controls['rudder'].set(0)
        self.controls['rudder'].grid(row=3, column=1, sticky='ew')

        self.frame.columnconfigure(1, weight=1)

    def _on_change(self, name, value):
        if self.callback:
            self.callback(name, value)

    def get_state(self) -> ControlState:
        """获取当前控制状态"""
        return ControlState(
            throttle=self.controls['throttle'].get() / 100,
            elevator=self.controls['elevator'].get() / 100,
            aileron=self.controls['aileron'].get() / 100,
            rudder=self.controls['rudder'].get() / 100
        )


class ParameterPanel:
    """可调参数面板（模拟结冰、损伤等）"""

    def __init__(self, parent, on_change_callback):
        self.frame = ttk.LabelFrame(parent, text="Aerodynamic Parameters", padding=10)
        self.callback = on_change_callback

        self.params = {}
        param_configs = [
            ('CL_alpha', 'CL_α (Lift Slope)', 1.0, 8.0, 5.5),
            ('CD0', 'CD₀ (Zero-lift Drag)', 0.01, 0.1, 0.025),
            ('CM_alpha', 'CM_α (Pitch Stability)', -2.0, 0.0, -0.8),
        ]

        for i, (key, label, min_val, max_val, default) in enumerate(param_configs):
            ttk.Label(self.frame, text=f"{label}:").grid(row=i, column=0, sticky='e')

            scale = tk.Scale(
                self.frame,
                from_=min_val, to=max_val,
                resolution=0.01,
                orient='horizontal',
                command=lambda v, k=key: self._on_change(k, float(v))
            )
            scale.set(default)
            scale.grid(row=i, column=1, sticky='ew')
            self.params[key] = scale

        # 预设按钮
        btn_frame = ttk.Frame(self.frame)
        btn_frame.grid(row=len(param_configs), column=0, columnspan=2, pady=5)

        ttk.Button(btn_frame, text="Normal", command=self._set_normal).pack(side='left', padx=2)
        ttk.Button(btn_frame, text="Icing", command=self._set_icing).pack(side='left', padx=2)
        ttk.Button(btn_frame, text="Damage", command=self._set_damage).pack(side='left', padx=2)

        self.frame.columnconfigure(1, weight=1)

    def _on_change(self, name, value):
        if self.callback:
            self.callback(name, value)

    def _set_normal(self):
        self.params['CL_alpha'].set(5.5)
        self.params['CD0'].set(0.025)
        self.params['CM_alpha'].set(-0.8)

    def _set_icing(self):
        """模拟结冰：升力下降，阻力增加"""
        self.params['CL_alpha'].set(4.0)
        self.params['CD0'].set(0.05)
        self.params['CM_alpha'].set(-0.5)

    def _set_damage(self):
        """模拟损伤：气动特性恶化"""
        self.params['CL_alpha'].set(4.5)
        self.params['CD0'].set(0.04)
        self.params['CM_alpha'].set(-0.4)


class RealtimeGUI:
    """实时飞行模拟GUI"""

    def __init__(self):
        # 创建主窗口
        self.root = tk.Tk()
        self.root.title("Flight Simulator - Real-time Control")
        self.root.geometry("1200x800")

        # 模拟参数
        self.aircraft = AircraftParameters()
        self.environment = EnvironmentParameters()
        self.aero_coefficients = AeroCoefficients()

        # 创建求解器
        self.solver = create_rk4_solver(
            self.aircraft, self.environment, self.aero_coefficients,
            simple_aero=True
        )

        # 状态
        self.state = self._create_initial_state()
        self.sim_time = 0.0
        self.dt = 0.01
        self.running = False
        self.paused = False

        # 控制状态
        self.control_state = ControlState(throttle=0.5)

        # 历史数据（用于绘图）
        self.history_len = 500
        self.time_history = deque(maxlen=self.history_len)
        self.altitude_history = deque(maxlen=self.history_len)
        self.airspeed_history = deque(maxlen=self.history_len)
        self.pitch_history = deque(maxlen=self.history_len)

        # 创建UI
        self._create_ui()

        # 绑定键盘
        self.root.bind('<KeyPress>', self._on_key_press)
        self.root.bind('<KeyRelease>', self._on_key_release)
        self.keys_pressed = set()

    def _create_initial_state(self) -> np.ndarray:
        """创建初始状态 - 更接近配平状态"""
        return np.array([
            60.0, 0.0, 0.0,      # u, v, w - 增加速度以获得更好升力
            0.0, 0.0, 0.0,       # p, q, r
            0.0, 0.0, -1000.0,   # x_E, y_E, z_E
            0.0, 0.025, 0.0      # phi, theta, psi - 小的初始俯仰角
        ])

    def _create_ui(self):
        """创建UI组件"""
        # 主框架
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill='both', expand=True)

        # 左侧面板
        left_panel = ttk.Frame(main_frame)
        left_panel.pack(side='left', fill='y', padx=5)

        # 飞行仪表
        self.instruments = FlightInstruments(left_panel)
        self.instruments.frame.pack(fill='x', pady=5)

        # 控制面板
        self.control_panel = ControlPanel(left_panel, self._on_control_change)
        self.control_panel.frame.pack(fill='x', pady=5)

        # 参数面板
        self.param_panel = ParameterPanel(left_panel, self._on_param_change)
        self.param_panel.frame.pack(fill='x', pady=5)

        # 按钮
        btn_frame = ttk.Frame(left_panel)
        btn_frame.pack(fill='x', pady=5)

        self.start_btn = ttk.Button(btn_frame, text="Start", command=self._toggle_simulation)
        self.start_btn.pack(side='left', padx=2)

        ttk.Button(btn_frame, text="Reset", command=self._reset).pack(side='left', padx=2)
        ttk.Button(btn_frame, text="Quit", command=self._quit).pack(side='right', padx=2)

        # 状态标签
        self.status_label = ttk.Label(left_panel, text="Status: Stopped")
        self.status_label.pack(pady=5)

        # 右侧：图表
        right_panel = ttk.Frame(main_frame)
        right_panel.pack(side='right', fill='both', expand=True, padx=5)

        # 创建matplotlib图表
        self.fig, self.axes = plt.subplots(3, 1, figsize=(4, 6))
        self.fig.tight_layout(pad=3.0)

        self.canvas = FigureCanvasTkAgg(self.fig, master=right_panel)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)

        # 初始化图表线条
        self.lines = {
            'altitude': self.axes[0].plot([], [], 'b-')[0],
            'airspeed': self.axes[1].plot([], [], 'g-')[0],
            'pitch': self.axes[2].plot([], [], 'r-')[0],
        }

        self.axes[0].set_ylabel('Altitude (m)')
        self.axes[0].set_xlim(0, 30)
        self.axes[0].set_ylim(0, 2000)
        self.axes[0].grid(True)

        self.axes[1].set_ylabel('Airspeed (m/s)')
        self.axes[1].set_xlim(0, 30)
        self.axes[1].set_ylim(0, 300)
        self.axes[1].grid(True)

        self.axes[2].set_ylabel('Pitch (deg)')
        self.axes[2].set_xlabel('Time (s)')
        self.axes[2].set_xlim(0, 30)
        self.axes[2].set_ylim(-180, 180)
        self.axes[2].grid(True)

    def _on_control_change(self, name, value):
        """控制输入变化回调"""
        setattr(self.control_state, name, value)

    def _on_param_change(self, name, value):
        """参数变化回调"""
        if hasattr(self.aero_coefficients, name):
            setattr(self.aero_coefficients, name, value)
            # 重新创建求解器
            self.solver = create_rk4_solver(
                self.aircraft, self.environment, self.aero_coefficients,
                simple_aero=True
            )

    def _on_key_press(self, event):
        """键盘按下"""
        self.keys_pressed.add(event.keysym.lower())

    def _on_key_release(self, event):
        """键盘释放"""
        self.keys_pressed.discard(event.keysym.lower())

    def _process_keyboard(self):
        """处理键盘输入"""
        rate = 0.02

        # W/S - 俯仰
        if 'w' in self.keys_pressed:
            self.control_state.elevator = min(1.0, self.control_state.elevator + rate)
            self.control_panel.controls['elevator'].set(self.control_state.elevator * 100)
        elif 's' in self.keys_pressed:
            self.control_state.elevator = max(-1.0, self.control_state.elevator - rate)
            self.control_panel.controls['elevator'].set(self.control_state.elevator * 100)

        # A/D - 滚转
        if 'd' in self.keys_pressed:
            self.control_state.aileron = min(1.0, self.control_state.aileron + rate)
            self.control_panel.controls['aileron'].set(self.control_state.aileron * 100)
        elif 'a' in self.keys_pressed:
            self.control_state.aileron = max(-1.0, self.control_state.aileron - rate)
            self.control_panel.controls['aileron'].set(self.control_state.aileron * 100)

        # Q/E - 偏航
        if 'e' in self.keys_pressed:
            self.control_state.rudder = min(1.0, self.control_state.rudder + rate)
            self.control_panel.controls['rudder'].set(self.control_state.rudder * 100)
        elif 'q' in self.keys_pressed:
            self.control_state.rudder = max(-1.0, self.control_state.rudder - rate)
            self.control_panel.controls['rudder'].set(self.control_state.rudder * 100)

        # Shift/Control - 油门
        if 'shift_l' in self.keys_pressed or 'shift_r' in self.keys_pressed:
            self.control_state.throttle = min(1.0, self.control_state.throttle + rate * 0.5)
            self.control_panel.controls['throttle'].set(self.control_state.throttle * 100)
        elif 'control_l' in self.keys_pressed or 'control_r' in self.keys_pressed:
            self.control_state.throttle = max(0.0, self.control_state.throttle - rate * 0.5)
            self.control_panel.controls['throttle'].set(self.control_state.throttle * 100)

    def _toggle_simulation(self):
        """切换模拟状态"""
        if not self.running:
            self.running = True
            self.start_btn.config(text="Pause")
            self.status_label.config(text="Status: Running")
            self._simulation_loop()
        else:
            self.paused = not self.paused
            if self.paused:
                self.start_btn.config(text="Resume")
                self.status_label.config(text="Status: Paused")
            else:
                self.start_btn.config(text="Pause")
                self.status_label.config(text="Status: Running")

    def _reset(self):
        """重置模拟"""
        self.state = self._create_initial_state()
        self.sim_time = 0.0
        self.time_history.clear()
        self.altitude_history.clear()
        self.airspeed_history.clear()
        self.pitch_history.clear()

    def _quit(self):
        """退出"""
        self.running = False
        self.root.quit()
        self.root.destroy()

    def _simulation_loop(self):
        """模拟主循环"""
        if not self.running:
            return

        if not self.paused:
            # 处理键盘输入
            self._process_keyboard()

            # 物理更新
            for _ in range(10):  # 10个物理步/帧
                inputs = self.control_state.to_control_inputs()
                self.state = self.solver.step(self.state, inputs, self.dt)
                self.sim_time += self.dt

                # 地面碰撞检测
                if self.state[StateIndex.Z_E] > 0:
                    self.state[StateIndex.Z_E] = 0
                    self.state[StateIndex.W] = min(0, self.state[StateIndex.W])

            # 记录历史
            self.time_history.append(self.sim_time)
            self.altitude_history.append(-self.state[StateIndex.Z_E])
            self.airspeed_history.append(np.linalg.norm(self.state[StateIndex.VELOCITY]))
            self.pitch_history.append(np.rad2deg(self.state[StateIndex.THETA]))

            # 更新显示
            self.instruments.update(self.state, self.control_state)
            self._update_plots()

        # 继续循环
        self.root.after(33, self._simulation_loop)  # ~30 FPS

    def _update_plots(self):
        """更新图表"""
        if len(self.time_history) < 2:
            return

        times = list(self.time_history)
        t_min = max(0, times[-1] - 50)
        t_max = times[-1] + 1

        # 更新数据
        self.lines['altitude'].set_data(times, list(self.altitude_history))
        self.lines['airspeed'].set_data(times, list(self.airspeed_history))
        self.lines['pitch'].set_data(times, list(self.pitch_history))

        # 更新轴范围
        for ax in self.axes:
            ax.set_xlim(t_min, t_max)

        # 更新高度范围
        alt_data = list(self.altitude_history)
        if alt_data:
            self.axes[0].set_ylim(0, max(100, max(alt_data) * 1.2))

        self.canvas.draw_idle()

    def run(self):
        """运行GUI"""
        print("Flight Simulator GUI")
        print("Controls: W/S=Pitch, A/D=Roll, Q/E=Yaw, Shift/Ctrl=Throttle")
        self.root.mainloop()


def main():
    """主函数"""
    app = RealtimeGUI()
    app.run()


if __name__ == '__main__':
    main()
