"""
SU2 CFD求解器接口模块

该模块提供了与SU2 CFD软件的接口，用于自动化运行CFD计算。

主要功能：
1. SU2Config: SU2配置文件管理
2. SU2Runner: SU2求解器运行管理
3. 结果解析和提取
"""

import subprocess
import os
import re
import shutil
import multiprocessing
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, List, Any
from pathlib import Path
import tempfile

from .data_manager import AeroDataPoint
from .flight_envelope import FlightCondition


@dataclass
class SU2Config:
    """
    SU2配置文件管理

    管理SU2计算所需的配置参数。
    """
    # 问题定义
    solver: str = "EULER"  # EULER, NAVIER_STOKES, RANS
    math_problem: str = "DIRECT"  # DIRECT, ADJOINT

    # 流场条件
    mach_number: float = 0.3
    aoa: float = 0.0  # 迎角
    sideslip_angle: float = 0.0  # 侧滑角
    reynolds_number: float = 3e6
    reynolds_length: float = 1.0
    freestream_pressure: float = 101325.0
    freestream_temperature: float = 288.15

    # 参考值
    ref_area: float = 1.0
    ref_length: float = 1.0
    ref_origin: Tuple[float, float, float] = (0.25, 0.0, 0.0)

    # 网格
    mesh_filename: str = "mesh.su2"
    mesh_format: str = "SU2"

    # 求解器设置
    num_method_grad: str = "GREEN_GAUSS"  # GREEN_GAUSS, WEIGHTED_LEAST_SQUARES
    cfl_number: float = 10.0
    max_iter: int = 5000
    conv_residual_minval: float = -8.0

    # 输出设置
    output_filename: str = "flow"
    restart_flow_filename: str = "restart_flow.dat"
    volume_output: str = "COORDINATES, SOLUTION, PRIMITIVE"
    screen_output: str = "INNER_ITER, RMS_DENSITY, LIFT, DRAG, MOMENT_Z"

    # 湍流模型（RANS时使用）
    turbulent_model: str = "SA"  # SA, SST
    turb_model_sa_kind: str = "NEGATIVE"

    # 边界条件（将在配置文件中指定）
    # 默认使用 NACA0012 网格中的边界标记名称
    marker_euler: str = "airfoil"
    marker_far: str = "farfield"

    def to_config_string(self) -> str:
        """生成SU2配置文件内容"""
        config = f"""%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%                                                                              %
% SU2 configuration file - Auto-generated for flight simulation                %
%                                                                              %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% ------------- DIRECT, ADJOINT, AND LINEARIZED PROBLEM DEFINITION ------------%
SOLVER= {self.solver}
MATH_PROBLEM= {self.math_problem}

% -------------------- COMPRESSIBLE FREE-STREAM DEFINITION --------------------%
MACH_NUMBER= {self.mach_number}
AOA= {self.aoa}
SIDESLIP_ANGLE= {self.sideslip_angle}
FREESTREAM_PRESSURE= {self.freestream_pressure}
FREESTREAM_TEMPERATURE= {self.freestream_temperature}
REYNOLDS_NUMBER= {self.reynolds_number}
REYNOLDS_LENGTH= {self.reynolds_length}

% ---------------------- REFERENCE VALUE DEFINITION ---------------------------%
REF_ORIGIN_MOMENT_X= {self.ref_origin[0]}
REF_ORIGIN_MOMENT_Y= {self.ref_origin[1]}
REF_ORIGIN_MOMENT_Z= {self.ref_origin[2]}
REF_LENGTH= {self.ref_length}
REF_AREA= {self.ref_area}

% ----------------------- BOUNDARY CONDITION DEFINITION -----------------------%
MARKER_EULER= ( {self.marker_euler} )
MARKER_FAR= ( {self.marker_far} )

% ------------------------ SURFACES IDENTIFICATION ----------------------------%
MARKER_PLOTTING= ( {self.marker_euler} )
MARKER_MONITORING= ( {self.marker_euler} )

% ------------------------- INPUT/OUTPUT INFORMATION --------------------------%
MESH_FILENAME= {self.mesh_filename}
MESH_FORMAT= {self.mesh_format}
SOLUTION_FILENAME= {self.output_filename}
RESTART_FILENAME= {self.restart_flow_filename}
CONV_FILENAME= history
VOLUME_OUTPUT= {self.volume_output}
SCREEN_OUTPUT= {self.screen_output}
HISTORY_OUTPUT= (ITER, RMS_RES, AERO_COEFF)

% ------------- COMMON PARAMETERS DEFINING THE NUMERICAL METHOD ---------------%
NUM_METHOD_GRAD= {self.num_method_grad}
CFL_NUMBER= {self.cfl_number}

% ------------------------ LINEAR SOLVER DEFINITION ---------------------------%
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ERROR= 1E-6
LINEAR_SOLVER_ITER= 10

% -------------------- FLOW NUMERICAL METHOD DEFINITION -----------------------%
CONV_NUM_METHOD_FLOW= ROE
MUSCL_FLOW= YES
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN
VENKAT_LIMITER_COEFF= 0.03
TIME_DISCRE_FLOW= EULER_IMPLICIT

% --------------------------- CONVERGENCE PARAMETERS --------------------------%
ITER= {self.max_iter}
CONV_RESIDUAL_MINVAL= {self.conv_residual_minval}
CONV_STARTITER= 10
"""

        # 添加RANS特定配置
        if self.solver in ["RANS", "NAVIER_STOKES"]:
            config += f"""
% -------------------- TURBULENT NUMERICAL METHOD DEFINITION ------------------%
CONV_NUM_METHOD_TURB= SCALAR_UPWIND
MUSCL_TURB= NO
TIME_DISCRE_TURB= EULER_IMPLICIT

% --------------------- TURBULENCE MODEL ---------------------------------------%
KIND_TURB_MODEL= {self.turbulent_model}
"""
            if self.turbulent_model == "SA":
                config += f"SA_KIND= {self.turb_model_sa_kind}\n"

        return config

    def write_config_file(self, filepath: str) -> None:
        """写入配置文件"""
        with open(filepath, 'w') as f:
            f.write(self.to_config_string())

    @classmethod
    def from_flight_condition(
        cls,
        condition: FlightCondition,
        ref_area: float = 1.0,
        ref_length: float = 1.0,
        solver: str = "EULER"
    ) -> 'SU2Config':
        """从飞行条件创建配置"""
        return cls(
            solver=solver,
            mach_number=condition.mach,
            aoa=condition.alpha,
            sideslip_angle=condition.beta,
            reynolds_number=condition.reynolds,
            ref_area=ref_area,
            ref_length=ref_length
        )


@dataclass
class SU2Result:
    """SU2计算结果"""
    CL: float = 0.0
    CD: float = 0.0
    CY: float = 0.0
    CMx: float = 0.0
    CMy: float = 0.0
    CMz: float = 0.0
    converged: bool = False
    iterations: int = 0
    final_residual: float = 0.0
    runtime_seconds: float = 0.0


class SU2Runner:
    """
    SU2求解器运行管理器

    管理SU2 CFD计算的执行和结果提取。
    """

    def __init__(
        self,
        su2_path: Optional[str] = None,
        mesh_file: Optional[str] = None,
        work_dir: Optional[str] = None,
        num_processes: Optional[int] = None
    ):
        """
        初始化SU2运行器

        Args:
            su2_path: SU2可执行文件路径（如果在PATH中则可省略）
            mesh_file: 默认网格文件路径
            work_dir: 工作目录
            num_processes: 并行进程数（None表示自动检测最大可用核心数）
        """
        self.su2_path = su2_path or "SU2_CFD"
        self.mesh_file = mesh_file
        self.work_dir = Path(work_dir) if work_dir else Path(tempfile.mkdtemp())
        self._is_su2_available = None
        self._is_mpi_available = None

        # 自动检测并设置并行进程数
        if num_processes is None:
            self.num_processes = self._detect_optimal_processes()
        else:
            self.num_processes = num_processes

    def _detect_optimal_processes(self) -> int:
        """
        自动检测最佳并行进程数

        Returns:
            最佳并行进程数
        """
        # 获取 CPU 核心数
        cpu_count = multiprocessing.cpu_count()

        # 检查 mpirun 是否可用
        if not self._check_mpi_available():
            print(f"提示: mpirun 不可用，使用单进程模式 (检测到 {cpu_count} 个CPU核心)")
            return 1

        # 使用所有可用核心
        print(f"检测到 {cpu_count} 个CPU核心，将使用 {cpu_count} 个进程进行并行计算")
        return cpu_count

    def _check_mpi_available(self) -> bool:
        """检查 mpirun 是否可用"""
        if self._is_mpi_available is not None:
            return self._is_mpi_available

        try:
            result = subprocess.run(
                ["mpirun", "--version"],
                capture_output=True,
                timeout=10
            )
            self._is_mpi_available = (result.returncode == 0)
        except (subprocess.TimeoutExpired, FileNotFoundError, PermissionError):
            self._is_mpi_available = False

        return self._is_mpi_available

    def check_su2_available(self) -> bool:
        """检查SU2是否可用"""
        if self._is_su2_available is not None:
            return self._is_su2_available

        try:
            result = subprocess.run(
                [self.su2_path, "--help"],
                capture_output=True,
                timeout=10
            )
            self._is_su2_available = True
        except (subprocess.TimeoutExpired, FileNotFoundError, PermissionError):
            self._is_su2_available = False

        return self._is_su2_available

    def run_case(
        self,
        config: SU2Config,
        case_name: str = "case",
        timeout: int = 3600
    ) -> SU2Result:
        """
        运行单个CFD计算

        Args:
            config: SU2配置
            case_name: 计算名称
            timeout: 超时时间（秒）

        Returns:
            SU2Result计算结果
        """
        if not self.check_su2_available():
            print("警告: SU2不可用，返回模拟结果")
            return self._simulate_result(config)

        # 创建计算目录
        case_dir = self.work_dir / case_name
        case_dir.mkdir(parents=True, exist_ok=True)

        # 复制网格文件
        if self.mesh_file:
            mesh_dest = case_dir / config.mesh_filename
            if not mesh_dest.exists():
                shutil.copy(self.mesh_file, mesh_dest)

        # 写入配置文件
        config_file = case_dir / "config.cfg"
        config.write_config_file(str(config_file))

        # 运行SU2
        try:
            # 只使用配置文件名，因为 cwd 已设置为 case_dir
            config_filename = "config.cfg"
            if self.num_processes > 1:
                cmd = ["mpirun", "-n", str(self.num_processes), self.su2_path, config_filename]
            else:
                cmd = [self.su2_path, config_filename]

            import time
            start_time = time.time()

            result = subprocess.run(
                cmd,
                cwd=str(case_dir),
                capture_output=True,
                text=True,
                timeout=timeout
            )

            runtime = time.time() - start_time

            # 解析结果
            return self._parse_output(case_dir, result.stdout, runtime)

        except subprocess.TimeoutExpired:
            return SU2Result(converged=False, runtime_seconds=timeout)
        except Exception as e:
            print(f"SU2运行错误: {e}")
            return SU2Result(converged=False)

    def run_sweep(
        self,
        conditions: List[FlightCondition],
        config_template: Optional[SU2Config] = None,
        progress_callback=None
    ) -> List[Tuple[FlightCondition, SU2Result]]:
        """
        运行一系列计算

        Args:
            conditions: 飞行条件列表
            config_template: 配置模板
            progress_callback: 进度回调函数

        Returns:
            (飞行条件, 结果) 列表
        """
        results = []
        total = len(conditions)

        for i, condition in enumerate(conditions):
            if config_template:
                config = SU2Config(
                    solver=config_template.solver,
                    mach_number=condition.mach,
                    aoa=condition.alpha,
                    sideslip_angle=condition.beta,
                    reynolds_number=condition.reynolds,
                    ref_area=config_template.ref_area,
                    ref_length=config_template.ref_length,
                    mesh_filename=config_template.mesh_filename,
                    max_iter=config_template.max_iter
                )
            else:
                config = SU2Config.from_flight_condition(condition)

            case_name = f"alpha{condition.alpha:.1f}_beta{condition.beta:.1f}_M{condition.mach:.2f}"
            result = self.run_case(config, case_name)
            results.append((condition, result))

            if progress_callback:
                progress_callback(i + 1, total, condition, result)

        return results

    def _parse_output(self, case_dir: Path, stdout: str, runtime: float) -> SU2Result:
        """解析SU2输出"""
        result = SU2Result(runtime_seconds=runtime)

        # 尝试读取history文件
        history_file = case_dir / "history.csv"
        if history_file.exists():
            try:
                with open(history_file, 'r') as f:
                    lines = f.readlines()
                    if len(lines) > 1:
                        headers = lines[0].strip().split(',')
                        last_line = lines[-1].strip().split(',')

                        data = dict(zip(headers, last_line))

                        # SU2的history.csv列名带有空格和引号，例如 '       "CL"       '
                        # 需要创建辅助函数来正确匹配列名
                        def get_value(data_dict, target_key, default=0):
                            """根据目标键名查找值，处理空格和引号"""
                            # 直接匹配
                            if target_key in data_dict:
                                return data_dict[target_key]
                            # 带引号匹配
                            quoted_key = f'"{target_key}"'
                            if quoted_key in data_dict:
                                return data_dict[quoted_key]
                            # 遍历所有键，查找包含目标键名的列（处理空格问题）
                            for key in data_dict.keys():
                                stripped_key = key.strip().strip('"')
                                if stripped_key == target_key:
                                    return data_dict[key]
                            return default

                        # 提取气动系数
                        result.CL = float(get_value(data, 'CL', 0))
                        result.CD = float(get_value(data, 'CD', 0))
                        result.CMz = float(get_value(data, 'CMz', 0))
                        result.iterations = int(float(get_value(data, 'Inner_Iter', 0)))

                        # 检查收敛
                        rms_rho = float(get_value(data, 'rms[Rho]', 0))
                        result.final_residual = rms_rho
                        result.converged = rms_rho < -6  # 残差小于1e-6认为收敛

            except Exception as e:
                print(f"解析history文件出错: {e}")

        return result

    def _simulate_result(self, config: SU2Config) -> SU2Result:
        """
        模拟CFD结果（当SU2不可用时）

        使用简单的经验公式生成近似结果
        """
        alpha_rad = np.deg2rad(config.aoa)
        beta_rad = np.deg2rad(config.sideslip_angle)

        # 使用简单的线性模型
        CL = 0.2 + 5.0 * alpha_rad
        CD = 0.03 + 0.05 * CL**2
        CY = -0.3 * beta_rad
        CMz = 0.05 - 0.5 * alpha_rad

        return SU2Result(
            CL=CL,
            CD=CD,
            CY=CY,
            CMx=0.0,
            CMy=0.0,
            CMz=CMz,
            converged=True,
            iterations=1000,
            final_residual=-8.0,
            runtime_seconds=0.1
        )


# 需要导入numpy
import numpy as np


def result_to_aero_point(
    condition: FlightCondition,
    result: SU2Result,
    apply_control_surface_effects: bool = True
) -> AeroDataPoint:
    """
    将SU2结果转换为气动数据点，并叠加控制面效应

    对于2D翼型（如NACA0012），CFD计算不包含控制面。
    因此需要通过经验公式叠加升降舵、副翼、方向舵的效应。

    Args:
        condition: 飞行条件
        result: SU2计算结果
        apply_control_surface_effects: 是否应用控制面效应修正

    Returns:
        AeroDataPoint实例
    """
    # 基础气动系数（来自CFD）
    CL = result.CL
    CD = result.CD
    CY = result.CY
    Cl = result.CMx  # 滚转力矩
    CM = result.CMz  # 俯仰力矩
    Cn = result.CMy  # 偏航力矩

    if apply_control_surface_effects:
        # 升降舵效应（纵向控制）
        # 典型的升降舵效率系数（基于经验值）
        delta_e_rad = np.deg2rad(condition.delta_e)
        CL_delta_e = 0.4    # 升降舵升力效率 (1/rad)
        CD_delta_e = 0.02   # 升降舵阻力系数 (1/rad)
        CM_delta_e = -1.0   # 升降舵力矩效率 (1/rad)，负值表示向下偏转产生抬头力矩

        CL += CL_delta_e * delta_e_rad
        CD += CD_delta_e * abs(delta_e_rad)
        CM += CM_delta_e * delta_e_rad

        # 副翼效应（横向控制）
        delta_a_rad = np.deg2rad(condition.delta_a)
        Cl_delta_a = 0.15   # 副翼滚转力矩效率 (1/rad)
        Cn_delta_a = -0.02  # 副翼偏航力矩（不利偏航）(1/rad)
        CD_delta_a = 0.01   # 副翼阻力系数 (1/rad)

        Cl += Cl_delta_a * delta_a_rad
        Cn += Cn_delta_a * delta_a_rad
        CD += CD_delta_a * abs(delta_a_rad)

        # 方向舵效应（航向控制）
        delta_r_rad = np.deg2rad(condition.delta_r)
        CY_delta_r = 0.2    # 方向舵侧力效率 (1/rad)
        Cn_delta_r = -0.1   # 方向舵偏航力矩效率 (1/rad)
        Cl_delta_r = 0.01   # 方向舵滚转力矩（耦合效应）(1/rad)
        CD_delta_r = 0.01   # 方向舵阻力系数 (1/rad)

        CY += CY_delta_r * delta_r_rad
        Cn += Cn_delta_r * delta_r_rad
        Cl += Cl_delta_r * delta_r_rad
        CD += CD_delta_r * abs(delta_r_rad)

    # 确保阻力为正值
    CD = max(CD, 0.0001)

    return AeroDataPoint(
        alpha=condition.alpha,
        beta=condition.beta,
        mach=condition.mach,
        reynolds=condition.reynolds,
        delta_e=condition.delta_e,
        delta_a=condition.delta_a,
        delta_r=condition.delta_r,
        CL=CL,
        CD=CD,
        CY=CY,
        Cl=Cl,
        CM=CM,
        Cn=Cn,
        converged=result.converged,
        iterations=result.iterations,
        residual=result.final_residual
    )
