"""
CFD数据管理模块

该模块提供了CFD气动数据的存储、加载和管理功能。

主要功能：
1. AeroDataPoint: 单个气动数据点
2. CFDDataManager: CFD数据集管理器
3. 数据导入导出功能（CSV, JSON, HDF5）
"""

import numpy as np
import json
import csv
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple, Any
from pathlib import Path
import warnings


@dataclass
class AeroDataPoint:
    """
    单个CFD气动数据点

    存储特定飞行条件下的气动系数。

    Attributes:
        alpha: 迎角 (deg)
        beta: 侧滑角 (deg)
        mach: 马赫数
        reynolds: 雷诺数
        delta_e: 升降舵偏角 (deg)
        delta_a: 副翼偏角 (deg)
        delta_r: 方向舵偏角 (deg)
        CL: 升力系数
        CD: 阻力系数
        CY: 侧力系数
        Cl: 滚转力矩系数
        CM: 俯仰力矩系数
        Cn: 偏航力矩系数
        converged: CFD计算是否收敛
        iterations: CFD迭代次数
        residual: 最终残差
    """
    # 飞行条件
    alpha: float = 0.0
    beta: float = 0.0
    mach: float = 0.0
    reynolds: float = 1e6
    delta_e: float = 0.0
    delta_a: float = 0.0
    delta_r: float = 0.0

    # 气动系数
    CL: float = 0.0
    CD: float = 0.0
    CY: float = 0.0
    Cl: float = 0.0
    CM: float = 0.0
    Cn: float = 0.0

    # CFD求解信息
    converged: bool = True
    iterations: int = 0
    residual: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AeroDataPoint':
        """从字典创建"""
        return cls(**data)

    def get_condition_tuple(self) -> Tuple[float, ...]:
        """获取飞行条件元组（用于索引）"""
        return (self.alpha, self.beta, self.mach, self.delta_e, self.delta_a, self.delta_r)

    def get_coefficients(self) -> Tuple[float, float, float, float, float, float]:
        """获取气动系数元组"""
        return (self.CL, self.CD, self.CY, self.Cl, self.CM, self.Cn)


class CFDDataManager:
    """
    CFD数据集管理器

    管理大量CFD计算结果，提供数据的存储、查询和导出功能。
    """

    def __init__(self, data_dir: Optional[str] = None):
        """
        初始化数据管理器

        Args:
            data_dir: 数据存储目录
        """
        self.data_points: List[AeroDataPoint] = []
        self.data_dir = Path(data_dir) if data_dir else Path("cfd_data")
        self._index: Dict[Tuple, int] = {}  # 快速查找索引

    def add_point(self, point: AeroDataPoint) -> None:
        """添加数据点"""
        index = len(self.data_points)
        self.data_points.append(point)
        self._index[point.get_condition_tuple()] = index

    def add_points(self, points: List[AeroDataPoint]) -> None:
        """批量添加数据点"""
        for point in points:
            self.add_point(point)

    def get_point(
        self,
        alpha: float,
        beta: float = 0.0,
        mach: float = 0.0,
        delta_e: float = 0.0,
        delta_a: float = 0.0,
        delta_r: float = 0.0,
        tolerance: float = 1e-6
    ) -> Optional[AeroDataPoint]:
        """
        精确查找数据点

        Args:
            alpha, beta, mach, delta_e, delta_a, delta_r: 飞行条件
            tolerance: 匹配容差

        Returns:
            匹配的数据点，如果没找到返回None
        """
        key = (alpha, beta, mach, delta_e, delta_a, delta_r)
        if key in self._index:
            return self.data_points[self._index[key]]

        # 近似查找
        for point in self.data_points:
            if (abs(point.alpha - alpha) < tolerance and
                abs(point.beta - beta) < tolerance and
                abs(point.mach - mach) < tolerance and
                abs(point.delta_e - delta_e) < tolerance and
                abs(point.delta_a - delta_a) < tolerance and
                abs(point.delta_r - delta_r) < tolerance):
                return point

        return None

    def filter_points(
        self,
        alpha_range: Optional[Tuple[float, float]] = None,
        beta_range: Optional[Tuple[float, float]] = None,
        mach_range: Optional[Tuple[float, float]] = None,
        converged_only: bool = True
    ) -> List[AeroDataPoint]:
        """
        过滤数据点

        Args:
            alpha_range: 迎角范围 (min, max)
            beta_range: 侧滑角范围 (min, max)
            mach_range: 马赫数范围 (min, max)
            converged_only: 只返回收敛的结果

        Returns:
            满足条件的数据点列表
        """
        result = []
        for point in self.data_points:
            if converged_only and not point.converged:
                continue
            if alpha_range and not (alpha_range[0] <= point.alpha <= alpha_range[1]):
                continue
            if beta_range and not (beta_range[0] <= point.beta <= beta_range[1]):
                continue
            if mach_range and not (mach_range[0] <= point.mach <= mach_range[1]):
                continue
            result.append(point)
        return result

    def get_alpha_sweep(
        self,
        beta: float = 0.0,
        mach: float = 0.0,
        delta_e: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        获取迎角扫掠数据

        Args:
            beta, mach, delta_e: 固定的飞行条件

        Returns:
            (alpha_array, CL_array, CD_array, CM_array)
        """
        points = [p for p in self.data_points
                  if abs(p.beta - beta) < 0.01
                  and abs(p.mach - mach) < 0.01
                  and abs(p.delta_e - delta_e) < 0.01
                  and p.converged]

        if not points:
            return np.array([]), np.array([]), np.array([]), np.array([])

        # 按迎角排序
        points.sort(key=lambda p: p.alpha)

        alphas = np.array([p.alpha for p in points])
        CLs = np.array([p.CL for p in points])
        CDs = np.array([p.CD for p in points])
        CMs = np.array([p.CM for p in points])

        return alphas, CLs, CDs, CMs

    def to_numpy_arrays(self) -> Dict[str, np.ndarray]:
        """
        将所有数据转换为NumPy数组

        Returns:
            包含所有数据的字典，键为字段名，值为数组
        """
        if not self.data_points:
            return {}

        arrays = {
            'alpha': np.array([p.alpha for p in self.data_points]),
            'beta': np.array([p.beta for p in self.data_points]),
            'mach': np.array([p.mach for p in self.data_points]),
            'reynolds': np.array([p.reynolds for p in self.data_points]),
            'delta_e': np.array([p.delta_e for p in self.data_points]),
            'delta_a': np.array([p.delta_a for p in self.data_points]),
            'delta_r': np.array([p.delta_r for p in self.data_points]),
            'CL': np.array([p.CL for p in self.data_points]),
            'CD': np.array([p.CD for p in self.data_points]),
            'CY': np.array([p.CY for p in self.data_points]),
            'Cl': np.array([p.Cl for p in self.data_points]),
            'CM': np.array([p.CM for p in self.data_points]),
            'Cn': np.array([p.Cn for p in self.data_points]),
            'converged': np.array([p.converged for p in self.data_points]),
        }
        return arrays

    def save_csv(self, filepath: str) -> None:
        """保存到CSV文件"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, 'w', newline='') as f:
            if not self.data_points:
                return

            fieldnames = list(asdict(self.data_points[0]).keys())
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for point in self.data_points:
                writer.writerow(point.to_dict())

        print(f"已保存 {len(self.data_points)} 个数据点到 {filepath}")

    def load_csv(self, filepath: str) -> None:
        """从CSV文件加载"""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"文件不存在: {filepath}")

        with open(filepath, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # 转换类型
                point_data = {
                    'alpha': float(row['alpha']),
                    'beta': float(row['beta']),
                    'mach': float(row['mach']),
                    'reynolds': float(row['reynolds']),
                    'delta_e': float(row['delta_e']),
                    'delta_a': float(row['delta_a']),
                    'delta_r': float(row['delta_r']),
                    'CL': float(row['CL']),
                    'CD': float(row['CD']),
                    'CY': float(row['CY']),
                    'Cl': float(row['Cl']),
                    'CM': float(row['CM']),
                    'Cn': float(row['Cn']),
                    'converged': row['converged'].lower() == 'true',
                    'iterations': int(row['iterations']),
                    'residual': float(row['residual']),
                }
                self.add_point(AeroDataPoint(**point_data))

        print(f"已从 {filepath} 加载 {len(self.data_points)} 个数据点")

    def save_json(self, filepath: str) -> None:
        """保存到JSON文件"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        data = {
            'metadata': {
                'num_points': len(self.data_points),
                'version': '1.0'
            },
            'data_points': [p.to_dict() for p in self.data_points]
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"已保存到 {filepath}")

    def load_json(self, filepath: str) -> None:
        """从JSON文件加载"""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"文件不存在: {filepath}")

        with open(filepath, 'r') as f:
            data = json.load(f)

        for point_data in data['data_points']:
            self.add_point(AeroDataPoint.from_dict(point_data))

        print(f"已从 {filepath} 加载 {len(self.data_points)} 个数据点")

    def get_statistics(self) -> Dict[str, Any]:
        """获取数据集统计信息"""
        if not self.data_points:
            return {'num_points': 0}

        arrays = self.to_numpy_arrays()

        stats = {
            'num_points': len(self.data_points),
            'num_converged': sum(1 for p in self.data_points if p.converged),
            'alpha_range': (arrays['alpha'].min(), arrays['alpha'].max()),
            'beta_range': (arrays['beta'].min(), arrays['beta'].max()),
            'mach_range': (arrays['mach'].min(), arrays['mach'].max()),
            'CL_range': (arrays['CL'].min(), arrays['CL'].max()),
            'CD_range': (arrays['CD'].min(), arrays['CD'].max()),
        }

        return stats

    def __len__(self) -> int:
        return len(self.data_points)

    def __iter__(self):
        return iter(self.data_points)

    def __getitem__(self, index: int) -> AeroDataPoint:
        return self.data_points[index]


def create_sample_dataset() -> CFDDataManager:
    """
    创建示例数据集（用于测试）

    返回一个包含简单气动数据的管理器
    """
    manager = CFDDataManager()

    # 生成示例数据：迎角扫掠
    for alpha in np.linspace(-5, 20, 26):
        # 使用简单的线性/二次模型
        CL = 0.2 + 5.0 * np.deg2rad(alpha)
        CD = 0.03 + 0.05 * CL**2
        CM = 0.05 - 0.5 * np.deg2rad(alpha)

        point = AeroDataPoint(
            alpha=alpha,
            beta=0.0,
            mach=0.3,
            reynolds=3e6,
            CL=CL,
            CD=CD,
            CM=CM,
            converged=True
        )
        manager.add_point(point)

    return manager
