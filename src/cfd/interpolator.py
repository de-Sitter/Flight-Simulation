"""
气动数据插值器模块

该模块提供了从CFD数据点插值得到任意飞行条件下气动系数的功能。

主要功能：
1. AeroInterpolator: 多维气动数据插值
2. 支持线性插值、样条插值和径向基函数插值
"""

import numpy as np
from typing import Tuple, Optional, List, Dict, Any
from dataclasses import dataclass
from scipy.interpolate import (
    interp1d, LinearNDInterpolator, NearestNDInterpolator,
    RBFInterpolator
)
from scipy.spatial import Delaunay
import warnings

from .data_manager import CFDDataManager, AeroDataPoint


@dataclass
class InterpolationResult:
    """插值结果"""
    CL: float
    CD: float
    CY: float
    Cl: float
    CM: float
    Cn: float
    extrapolated: bool = False  # 是否外推
    confidence: float = 1.0     # 置信度 (0-1)


class AeroInterpolator:
    """
    气动数据插值器

    支持从离散CFD数据点插值得到任意飞行条件下的气动系数。
    """

    def __init__(
        self,
        data_manager: CFDDataManager,
        method: str = "linear",
        extrapolate: bool = False
    ):
        """
        初始化插值器

        Args:
            data_manager: CFD数据管理器
            method: 插值方法 ("linear", "nearest", "rbf", "spline")
            extrapolate: 是否允许外推
        """
        self.data_manager = data_manager
        self.method = method
        self.extrapolate = extrapolate

        # 插值器缓存
        self._interpolators: Dict[str, Any] = {}
        self._is_built = False

        # 数据边界
        self._bounds: Dict[str, Tuple[float, float]] = {}

    def build(self) -> None:
        """构建插值器"""
        if len(self.data_manager) == 0:
            raise ValueError("数据管理器中没有数据点")

        # 提取数据
        arrays = self.data_manager.to_numpy_arrays()

        # 计算边界
        self._bounds = {
            'alpha': (arrays['alpha'].min(), arrays['alpha'].max()),
            'beta': (arrays['beta'].min(), arrays['beta'].max()),
            'mach': (arrays['mach'].min(), arrays['mach'].max()),
            'delta_e': (arrays['delta_e'].min(), arrays['delta_e'].max()),
            'delta_a': (arrays['delta_a'].min(), arrays['delta_a'].max()),
            'delta_r': (arrays['delta_r'].min(), arrays['delta_r'].max()),
        }

        # 只使用收敛的数据点
        converged_mask = arrays['converged']
        if not np.any(converged_mask):
            warnings.warn("没有收敛的数据点，使用所有数据")
            converged_mask = np.ones(len(arrays['alpha']), dtype=bool)

        # 构建输入点
        points = np.column_stack([
            arrays['alpha'][converged_mask],
            arrays['beta'][converged_mask],
            arrays['mach'][converged_mask],
            arrays['delta_e'][converged_mask],
            arrays['delta_a'][converged_mask],
            arrays['delta_r'][converged_mask],
        ])

        # 对每个气动系数构建插值器
        coefficients = ['CL', 'CD', 'CY', 'Cl', 'CM', 'Cn']

        for coef in coefficients:
            values = arrays[coef][converged_mask]

            if self.method == "linear":
                try:
                    self._interpolators[coef] = LinearNDInterpolator(
                        points, values,
                        fill_value=np.nan if not self.extrapolate else None
                    )
                except Exception:
                    # 如果线性插值失败（点太少或共面），回退到最近邻
                    self._interpolators[coef] = NearestNDInterpolator(points, values)

            elif self.method == "nearest":
                self._interpolators[coef] = NearestNDInterpolator(points, values)

            elif self.method == "rbf":
                try:
                    self._interpolators[coef] = RBFInterpolator(
                        points, values,
                        kernel='thin_plate_spline',
                        smoothing=0.0
                    )
                except Exception as e:
                    warnings.warn(f"RBF插值器构建失败: {e}，使用最近邻")
                    self._interpolators[coef] = NearestNDInterpolator(points, values)

            else:
                raise ValueError(f"未知的插值方法: {self.method}")

        # 保存最近邻插值器用于外推
        for coef in coefficients:
            self._interpolators[f"{coef}_nearest"] = NearestNDInterpolator(
                points, arrays[coef][converged_mask]
            )

        self._is_built = True
        print(f"插值器构建完成: {len(points)} 个数据点, 方法={self.method}")

    def interpolate(
        self,
        alpha: float,
        beta: float = 0.0,
        mach: float = 0.3,
        delta_e: float = 0.0,
        delta_a: float = 0.0,
        delta_r: float = 0.0
    ) -> InterpolationResult:
        """
        插值得到气动系数

        Args:
            alpha: 迎角 (deg)
            beta: 侧滑角 (deg)
            mach: 马赫数
            delta_e: 升降舵偏角 (deg)
            delta_a: 副翼偏角 (deg)
            delta_r: 方向舵偏角 (deg)

        Returns:
            InterpolationResult实例
        """
        if not self._is_built:
            self.build()

        point = np.array([[alpha, beta, mach, delta_e, delta_a, delta_r]])

        # 检查是否在边界内
        extrapolated = self._check_extrapolation(alpha, beta, mach, delta_e, delta_a, delta_r)

        # 计算置信度
        confidence = self._compute_confidence(alpha, beta, mach, delta_e, delta_a, delta_r)

        # 插值
        results = {}
        for coef in ['CL', 'CD', 'CY', 'Cl', 'CM', 'Cn']:
            value = self._interpolators[coef](point)[0]

            # 处理NaN（外推情况）
            if np.isnan(value):
                if self.extrapolate:
                    # 使用最近邻外推
                    value = self._interpolators[f"{coef}_nearest"](point)[0]
                    extrapolated = True
                else:
                    value = 0.0

            results[coef] = value

        return InterpolationResult(
            CL=results['CL'],
            CD=results['CD'],
            CY=results['CY'],
            Cl=results['Cl'],
            CM=results['CM'],
            Cn=results['Cn'],
            extrapolated=extrapolated,
            confidence=confidence
        )

    def get_coefficients(
        self,
        alpha: float,
        beta: float = 0.0,
        mach: float = 0.3,
        delta_e: float = 0.0,
        delta_a: float = 0.0,
        delta_r: float = 0.0
    ) -> Tuple[float, float, float, float, float, float]:
        """
        获取气动系数元组

        Returns:
            (CL, CD, CY, Cl, CM, Cn)
        """
        result = self.interpolate(alpha, beta, mach, delta_e, delta_a, delta_r)
        return (result.CL, result.CD, result.CY, result.Cl, result.CM, result.Cn)

    def _check_extrapolation(
        self,
        alpha: float, beta: float, mach: float,
        delta_e: float, delta_a: float, delta_r: float
    ) -> bool:
        """检查是否外推"""
        if not self._bounds:
            return False

        checks = [
            (alpha, 'alpha'),
            (beta, 'beta'),
            (mach, 'mach'),
            (delta_e, 'delta_e'),
            (delta_a, 'delta_a'),
            (delta_r, 'delta_r'),
        ]

        for value, key in checks:
            if value < self._bounds[key][0] or value > self._bounds[key][1]:
                return True

        return False

    def _compute_confidence(
        self,
        alpha: float, beta: float, mach: float,
        delta_e: float, delta_a: float, delta_r: float
    ) -> float:
        """
        计算插值置信度

        基于查询点到边界的距离
        """
        if not self._bounds:
            return 1.0

        confidence = 1.0
        params = [
            (alpha, 'alpha'),
            (beta, 'beta'),
            (mach, 'mach'),
            (delta_e, 'delta_e'),
            (delta_a, 'delta_a'),
            (delta_r, 'delta_r'),
        ]

        for value, key in params:
            low, high = self._bounds[key]
            range_size = high - low

            if range_size < 1e-10:
                continue

            # 计算到边界的归一化距离
            if value < low:
                dist = (low - value) / range_size
                confidence *= np.exp(-dist)
            elif value > high:
                dist = (value - high) / range_size
                confidence *= np.exp(-dist)

        return confidence

    def get_bounds(self) -> Dict[str, Tuple[float, float]]:
        """获取数据边界"""
        return self._bounds.copy()


class AlphaSweepInterpolator:
    """
    迎角扫掠专用插值器

    用于仅变化迎角的简化情况，提供更高效的一维插值。
    """

    def __init__(
        self,
        alphas: np.ndarray,
        CLs: np.ndarray,
        CDs: np.ndarray,
        CMs: np.ndarray,
        kind: str = 'cubic'
    ):
        """
        初始化

        Args:
            alphas: 迎角数组 (deg)
            CLs: 升力系数数组
            CDs: 阻力系数数组
            CMs: 俯仰力矩系数数组
            kind: 插值类型 ('linear', 'cubic', 'quintic')
        """
        # 确保数据按迎角排序
        sort_idx = np.argsort(alphas)
        self.alphas = alphas[sort_idx]
        self.CLs = CLs[sort_idx]
        self.CDs = CDs[sort_idx]
        self.CMs = CMs[sort_idx]

        # 构建插值器
        self._interp_CL = interp1d(self.alphas, self.CLs, kind=kind,
                                    bounds_error=False, fill_value='extrapolate')
        self._interp_CD = interp1d(self.alphas, self.CDs, kind=kind,
                                    bounds_error=False, fill_value='extrapolate')
        self._interp_CM = interp1d(self.alphas, self.CMs, kind=kind,
                                    bounds_error=False, fill_value='extrapolate')

        # 计算导数（用于稳定性分析）
        self.CL_alpha = np.gradient(self.CLs, np.deg2rad(self.alphas))
        self.CD_alpha = np.gradient(self.CDs, np.deg2rad(self.alphas))
        self.CM_alpha = np.gradient(self.CMs, np.deg2rad(self.alphas))

    def __call__(self, alpha: float) -> Tuple[float, float, float]:
        """
        获取给定迎角的气动系数

        Args:
            alpha: 迎角 (deg)

        Returns:
            (CL, CD, CM)
        """
        return (
            float(self._interp_CL(alpha)),
            float(self._interp_CD(alpha)),
            float(self._interp_CM(alpha))
        )

    def get_CL_alpha(self, alpha: float) -> float:
        """获取升力斜率"""
        idx = np.searchsorted(self.alphas, alpha)
        idx = np.clip(idx, 0, len(self.CL_alpha) - 1)
        return self.CL_alpha[idx]

    def get_CM_alpha(self, alpha: float) -> float:
        """获取俯仰力矩斜率（静稳定性导数）"""
        idx = np.searchsorted(self.alphas, alpha)
        idx = np.clip(idx, 0, len(self.CM_alpha) - 1)
        return self.CM_alpha[idx]

    @classmethod
    def from_data_manager(
        cls,
        data_manager: CFDDataManager,
        beta: float = 0.0,
        mach: float = 0.3,
        delta_e: float = 0.0,
        kind: str = 'cubic'
    ) -> 'AlphaSweepInterpolator':
        """从数据管理器创建"""
        alphas, CLs, CDs, CMs = data_manager.get_alpha_sweep(beta, mach, delta_e)

        if len(alphas) == 0:
            raise ValueError("没有找到匹配的数据点")

        return cls(alphas, CLs, CDs, CMs, kind=kind)


def create_interpolator_from_csv(
    filepath: str,
    method: str = "linear"
) -> AeroInterpolator:
    """
    从CSV文件创建插值器

    Args:
        filepath: CSV文件路径
        method: 插值方法

    Returns:
        AeroInterpolator实例
    """
    manager = CFDDataManager()
    manager.load_csv(filepath)

    interpolator = AeroInterpolator(manager, method=method)
    interpolator.build()

    return interpolator
