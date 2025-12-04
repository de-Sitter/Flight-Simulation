"""
气动数据拟合模块

该模块提供了从CFD数据拟合气动系数的多种方法：
1. 多项式拟合
2. 样条拟合
3. 神经网络拟合（可选）

主要用于将离散的CFD数据点转换为连续的解析函数。
"""

import numpy as np
from typing import Tuple, Optional, List, Dict, Callable, Any
from dataclasses import dataclass
from scipy.optimize import curve_fit
from scipy.interpolate import RBFInterpolator
import warnings

from .data_manager import CFDDataManager


@dataclass
class FitResult:
    """拟合结果"""
    coefficients: np.ndarray    # 拟合系数
    r_squared: float            # R²决定系数
    rmse: float                 # 均方根误差
    max_error: float            # 最大误差
    fit_function: Callable      # 拟合函数


class PolynomialFitter:
    """
    多项式拟合器

    将气动系数拟合为迎角和控制面偏角的多项式函数。
    例如: CL = CL0 + CL_α*α + CL_α²*α² + CL_δe*δe + CL_α_δe*α*δe + ...
    """

    def __init__(self, degree: int = 3):
        """
        初始化

        Args:
            degree: 多项式阶数
        """
        self.degree = degree
        self.coefficients: Dict[str, np.ndarray] = {}
        self._feature_names: List[str] = []

    def _build_features(self, alpha: np.ndarray, delta_e: np.ndarray) -> np.ndarray:
        """构建多项式特征矩阵"""
        features = [np.ones_like(alpha)]  # 常数项
        self._feature_names = ['1']

        # 一阶项
        features.append(alpha)
        features.append(delta_e)
        self._feature_names.extend(['α', 'δe'])

        # 高阶项
        for i in range(2, self.degree + 1):
            features.append(alpha ** i)
            self._feature_names.append(f'α^{i}')

            features.append(delta_e ** i)
            self._feature_names.append(f'δe^{i}')

        # 交叉项
        for i in range(1, self.degree):
            for j in range(1, self.degree - i + 1):
                features.append((alpha ** i) * (delta_e ** j))
                self._feature_names.append(f'α^{i}*δe^{j}')

        return np.column_stack(features)

    def fit(self, data_manager: CFDDataManager) -> Dict[str, FitResult]:
        """
        拟合气动系数

        Args:
            data_manager: CFD数据管理器

        Returns:
            各气动系数的拟合结果字典
        """
        arrays = data_manager.to_numpy_arrays()

        # 过滤收敛的数据点
        mask = arrays['converged']
        alpha = np.deg2rad(arrays['alpha'][mask])  # 转为弧度
        delta_e = np.deg2rad(arrays['delta_e'][mask])

        # 构建特征矩阵
        X = self._build_features(alpha, delta_e)

        results = {}

        for coef_name in ['CL', 'CD', 'CM']:
            y = arrays[coef_name][mask]

            # 最小二乘拟合
            try:
                coeffs, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)
            except np.linalg.LinAlgError:
                warnings.warn(f"{coef_name}拟合失败")
                continue

            # 计算拟合质量指标
            y_pred = X @ coeffs
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            rmse = np.sqrt(np.mean((y - y_pred) ** 2))
            max_error = np.max(np.abs(y - y_pred))

            # 创建拟合函数
            def make_fit_func(c):
                def fit_func(alpha, delta_e):
                    X = self._build_features(
                        np.atleast_1d(alpha),
                        np.atleast_1d(delta_e)
                    )
                    return X @ c
                return fit_func

            self.coefficients[coef_name] = coeffs
            results[coef_name] = FitResult(
                coefficients=coeffs,
                r_squared=r_squared,
                rmse=rmse,
                max_error=max_error,
                fit_function=make_fit_func(coeffs)
            )

        return results

    def predict(self, coef_name: str, alpha: float, delta_e: float) -> float:
        """
        预测气动系数

        Args:
            coef_name: 系数名称 ('CL', 'CD', 'CM')
            alpha: 迎角 (rad)
            delta_e: 升降舵偏角 (rad)

        Returns:
            预测的气动系数值
        """
        if coef_name not in self.coefficients:
            raise ValueError(f"未拟合系数: {coef_name}")

        X = self._build_features(np.array([alpha]), np.array([delta_e]))
        return float(X @ self.coefficients[coef_name])

    def get_derivatives(self, coef_name: str) -> Dict[str, float]:
        """
        获取气动导数（线性项系数）

        Returns:
            气动导数字典，如 {'CL_alpha': 5.0, 'CL_delta_e': 0.5, ...}
        """
        if coef_name not in self.coefficients:
            return {}

        coeffs = self.coefficients[coef_name]

        # 提取线性项系数
        derivatives = {}
        for i, name in enumerate(self._feature_names):
            if name == 'α':
                derivatives[f'{coef_name}_alpha'] = coeffs[i]
            elif name == 'δe':
                derivatives[f'{coef_name}_delta_e'] = coeffs[i]
            elif name == '1':
                derivatives[f'{coef_name}0'] = coeffs[i]

        return derivatives

    def print_coefficients(self, coef_name: str):
        """打印拟合系数"""
        if coef_name not in self.coefficients:
            print(f"未拟合系数: {coef_name}")
            return

        coeffs = self.coefficients[coef_name]
        print(f"\n{coef_name} 拟合公式:")
        print(f"{coef_name} = ", end="")

        terms = []
        for i, (c, name) in enumerate(zip(coeffs, self._feature_names)):
            if abs(c) > 1e-10:
                if name == '1':
                    terms.append(f"{c:.6f}")
                else:
                    terms.append(f"{c:+.6f}*{name}")

        print(" ".join(terms[:5]))  # 只显示前5项
        if len(terms) > 5:
            print(f"  ... (共{len(terms)}项)")


class PhysicsBasedFitter:
    """
    基于物理的气动拟合器

    使用已知的气动方程形式进行拟合，确保物理意义正确。
    """

    def __init__(self):
        self.params: Dict[str, Dict[str, float]] = {}

    @staticmethod
    def lift_model(X, CL0, CL_alpha, CL_delta_e, CL_alpha2):
        """升力系数模型: CL = CL0 + CL_α*α + CL_δe*δe + CL_α²*α²"""
        alpha, delta_e = X
        return CL0 + CL_alpha * alpha + CL_delta_e * delta_e + CL_alpha2 * alpha**2

    @staticmethod
    def drag_model(X, CD0, K, CD_delta_e):
        """阻力系数模型: CD = CD0 + K*CL² + CD_δe*|δe|"""
        alpha, delta_e, CL = X
        return CD0 + K * CL**2 + CD_delta_e * np.abs(delta_e)

    @staticmethod
    def moment_model(X, CM0, CM_alpha, CM_delta_e, CM_alpha2):
        """俯仰力矩模型: CM = CM0 + CM_α*α + CM_δe*δe + CM_α²*α²"""
        alpha, delta_e = X
        return CM0 + CM_alpha * alpha + CM_delta_e * delta_e + CM_alpha2 * alpha**2

    def fit(self, data_manager: CFDDataManager) -> Dict[str, Dict[str, float]]:
        """
        拟合气动参数

        Returns:
            各气动系数的参数字典
        """
        arrays = data_manager.to_numpy_arrays()
        mask = arrays['converged']

        alpha = np.deg2rad(arrays['alpha'][mask])
        delta_e = np.deg2rad(arrays['delta_e'][mask])
        CL_data = arrays['CL'][mask]
        CD_data = arrays['CD'][mask]
        CM_data = arrays['CM'][mask]

        # 拟合升力
        try:
            popt_CL, _ = curve_fit(
                self.lift_model,
                (alpha, delta_e),
                CL_data,
                p0=[0.2, 5.0, 0.5, 0.0],
                maxfev=5000
            )
            self.params['CL'] = {
                'CL0': popt_CL[0],
                'CL_alpha': popt_CL[1],
                'CL_delta_e': popt_CL[2],
                'CL_alpha2': popt_CL[3]
            }
        except Exception as e:
            warnings.warn(f"CL拟合失败: {e}")

        # 使用拟合的CL计算CD
        if 'CL' in self.params:
            CL_pred = self.lift_model((alpha, delta_e), **{k: v for k, v in zip(
                ['CL0', 'CL_alpha', 'CL_delta_e', 'CL_alpha2'],
                [self.params['CL'][k] for k in ['CL0', 'CL_alpha', 'CL_delta_e', 'CL_alpha2']]
            )})
        else:
            CL_pred = CL_data

        # 拟合阻力
        try:
            popt_CD, _ = curve_fit(
                self.drag_model,
                (alpha, delta_e, CL_pred),
                CD_data,
                p0=[0.03, 0.05, 0.001],
                maxfev=5000
            )
            self.params['CD'] = {
                'CD0': popt_CD[0],
                'K': popt_CD[1],
                'CD_delta_e': popt_CD[2]
            }
        except Exception as e:
            warnings.warn(f"CD拟合失败: {e}")

        # 拟合俯仰力矩
        try:
            popt_CM, _ = curve_fit(
                self.moment_model,
                (alpha, delta_e),
                CM_data,
                p0=[0.05, -0.5, -1.0, 0.0],
                maxfev=5000
            )
            self.params['CM'] = {
                'CM0': popt_CM[0],
                'CM_alpha': popt_CM[1],
                'CM_delta_e': popt_CM[2],
                'CM_alpha2': popt_CM[3]
            }
        except Exception as e:
            warnings.warn(f"CM拟合失败: {e}")

        return self.params

    def predict_CL(self, alpha: float, delta_e: float) -> float:
        """预测升力系数"""
        p = self.params.get('CL', {})
        return (p.get('CL0', 0) +
                p.get('CL_alpha', 0) * alpha +
                p.get('CL_delta_e', 0) * delta_e +
                p.get('CL_alpha2', 0) * alpha**2)

    def predict_CD(self, alpha: float, delta_e: float) -> float:
        """预测阻力系数"""
        CL = self.predict_CL(alpha, delta_e)
        p = self.params.get('CD', {})
        return (p.get('CD0', 0) +
                p.get('K', 0) * CL**2 +
                p.get('CD_delta_e', 0) * abs(delta_e))

    def predict_CM(self, alpha: float, delta_e: float) -> float:
        """预测俯仰力矩系数"""
        p = self.params.get('CM', {})
        return (p.get('CM0', 0) +
                p.get('CM_alpha', 0) * alpha +
                p.get('CM_delta_e', 0) * delta_e +
                p.get('CM_alpha2', 0) * alpha**2)

    def print_parameters(self):
        """打印拟合参数"""
        print("\n拟合得到的气动参数:")
        print("=" * 40)

        if 'CL' in self.params:
            print("\n升力系数 CL:")
            print(f"  CL = {self.params['CL']['CL0']:.4f} "
                  f"+ {self.params['CL']['CL_alpha']:.4f}*α "
                  f"+ {self.params['CL']['CL_delta_e']:.4f}*δe "
                  f"+ {self.params['CL']['CL_alpha2']:.4f}*α²")

        if 'CD' in self.params:
            print("\n阻力系数 CD:")
            print(f"  CD = {self.params['CD']['CD0']:.5f} "
                  f"+ {self.params['CD']['K']:.5f}*CL² "
                  f"+ {self.params['CD']['CD_delta_e']:.5f}*|δe|")

        if 'CM' in self.params:
            print("\n俯仰力矩 CM:")
            print(f"  CM = {self.params['CM']['CM0']:.4f} "
                  f"+ {self.params['CM']['CM_alpha']:.4f}*α "
                  f"+ {self.params['CM']['CM_delta_e']:.4f}*δe "
                  f"+ {self.params['CM']['CM_alpha2']:.4f}*α²")

    def to_aero_coefficients(self):
        """
        转换为AeroCoefficients对象

        可以直接用于阶段一的简易气动模型
        """
        from ..parameters import AeroCoefficients

        return AeroCoefficients(
            CL0=self.params.get('CL', {}).get('CL0', 0.2),
            CL_alpha=self.params.get('CL', {}).get('CL_alpha', 5.0),
            CL_delta_e=self.params.get('CL', {}).get('CL_delta_e', 0.5),
            CD0=self.params.get('CD', {}).get('CD0', 0.03),
            K=self.params.get('CD', {}).get('K', 0.05),
            CM0=self.params.get('CM', {}).get('CM0', 0.05),
            CM_alpha=self.params.get('CM', {}).get('CM_alpha', -0.5),
            CM_delta_e=self.params.get('CM', {}).get('CM_delta_e', -1.0)
        )


class RBFFitter:
    """
    径向基函数(RBF)拟合器

    使用RBF进行高维插值，适合复杂的非线性气动特性。
    """

    def __init__(self, kernel: str = 'thin_plate_spline', smoothing: float = 0.0):
        """
        初始化

        Args:
            kernel: RBF核函数类型
            smoothing: 平滑参数
        """
        self.kernel = kernel
        self.smoothing = smoothing
        self.interpolators: Dict[str, RBFInterpolator] = {}

    def fit(self, data_manager: CFDDataManager) -> None:
        """拟合数据"""
        arrays = data_manager.to_numpy_arrays()
        mask = arrays['converged']

        # 构建输入点
        points = np.column_stack([
            arrays['alpha'][mask],
            arrays['delta_e'][mask]
        ])

        for coef_name in ['CL', 'CD', 'CM', 'CY', 'Cl', 'Cn']:
            values = arrays[coef_name][mask]

            try:
                self.interpolators[coef_name] = RBFInterpolator(
                    points, values,
                    kernel=self.kernel,
                    smoothing=self.smoothing
                )
            except Exception as e:
                warnings.warn(f"{coef_name} RBF拟合失败: {e}")

    def predict(self, coef_name: str, alpha: float, delta_e: float) -> float:
        """预测气动系数"""
        if coef_name not in self.interpolators:
            return 0.0

        point = np.array([[alpha, delta_e]])
        return float(self.interpolators[coef_name](point)[0])


def fit_cfd_data(
    data_manager: CFDDataManager,
    method: str = 'physics'
) -> Dict[str, Any]:
    """
    拟合CFD数据的工厂函数

    Args:
        data_manager: CFD数据管理器
        method: 拟合方法 ('polynomial', 'physics', 'rbf')

    Returns:
        拟合结果
    """
    if method == 'polynomial':
        fitter = PolynomialFitter(degree=3)
        results = fitter.fit(data_manager)
        return {'fitter': fitter, 'results': results}

    elif method == 'physics':
        fitter = PhysicsBasedFitter()
        params = fitter.fit(data_manager)
        return {'fitter': fitter, 'params': params}

    elif method == 'rbf':
        fitter = RBFFitter()
        fitter.fit(data_manager)
        return {'fitter': fitter}

    else:
        raise ValueError(f"未知的拟合方法: {method}")
