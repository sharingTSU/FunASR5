#!/usr/bin/env python3
# -*- encoding: utf-8 -*-

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import math

import numpy as np

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


@dataclass
class RegressionModel:
    type: str
    formula: str
    r_squared: float
    parameters: Dict[str, float]
    predict_func: Any


class RegressionAnalyzer:
    def __init__(self):
        self.model: Optional[RegressionModel] = None
        
    def fit(
        self, 
        x: List[float], 
        y: List[float],
        model_type: str = "auto"
    ) -> Dict[str, Any]:
        x_arr = np.array(x, dtype=float)
        y_arr = np.array(y, dtype=float)
        
        if len(x_arr) < 2 or len(y_arr) < 2:
            return {
                "type": "invalid",
                "formula": "N/A (insufficient data)",
                "r_squared": 0.0,
                "parameters": {}
            }
        
        models = []
        
        linear_model = self._fit_linear(x_arr, y_arr)
        models.append(linear_model)
        
        if len(x_arr) >= 3:
            logistic_model = self._fit_logistic(x_arr, y_arr)
            models.append(logistic_model)
            
            poly_model = self._fit_polynomial(x_arr, y_arr, degree=2)
            models.append(poly_model)
        
        if len(x_arr) >= 4:
            poly3_model = self._fit_polynomial(x_arr, y_arr, degree=3)
            models.append(poly3_model)
        
        best_model = max(models, key=lambda m: m["r_squared"])
        
        self.model = RegressionModel(
            type=best_model["type"],
            formula=best_model["formula"],
            r_squared=best_model["r_squared"],
            parameters=best_model["parameters"],
            predict_func=best_model.get("predict_func")
        )
        
        return best_model
    
    def _fit_linear(self, x: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        n = len(x)
        sum_x = np.sum(x)
        sum_y = np.sum(y)
        sum_xy = np.sum(x * y)
        sum_x2 = np.sum(x ** 2)
        
        slope = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x ** 2)
        intercept = (sum_y - slope * sum_x) / n
        
        y_pred = intercept + slope * x
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
        
        def predict(x_val):
            return intercept + slope * x_val
        
        return {
            "type": "linear",
            "formula": f"y = {slope:.4f} * x + {intercept:.4f}",
            "r_squared": r_squared,
            "parameters": {"slope": slope, "intercept": intercept},
            "predict_func": predict
        }
    
    def _fit_logistic(self, x: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        y_clipped = np.clip(y, 0.001, 0.999)
        y_transformed = np.log(y_clipped / (1 - y_clipped))
        
        linear_model = self._fit_linear(x, y_transformed)
        k = linear_model["parameters"]["slope"]
        x0 = -linear_model["parameters"]["intercept"] / k if k != 0 else 0
        
        def logistic_func(x_val):
            return 1.0 / (1.0 + np.exp(-k * (x_val - x0)))
        
        y_pred = logistic_func(x)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
        
        return {
            "type": "logistic",
            "formula": f"y = 1 / (1 + e^(-{k:.4f}*(x - {x0:.4f})))",
            "r_squared": r_squared,
            "parameters": {"k": k, "x0": x0},
            "predict_func": logistic_func
        }
    
    def _fit_polynomial(self, x: np.ndarray, y: np.ndarray, degree: int = 2) -> Dict[str, Any]:
        if len(x) <= degree:
            return {
                "type": f"polynomial_degree_{degree}",
                "formula": "N/A (insufficient data)",
                "r_squared": 0.0,
                "parameters": {},
                "predict_func": lambda x_val: 0
            }
        
        coeffs = np.polyfit(x, y, degree)
        poly = np.poly1d(coeffs)
        
        y_pred = poly(x)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
        
        terms = []
        for i, coeff in enumerate(coeffs):
            power = degree - i
            if abs(coeff) < 1e-6:
                continue
            if power == 0:
                terms.append(f"{coeff:.4f}")
            elif power == 1:
                terms.append(f"{coeff:.4f}*x")
            else:
                terms.append(f"{coeff:.4f}*x^{power}")
        
        formula = "y = " + " + ".join(terms) if terms else "y = 0"
        
        return {
            "type": f"polynomial_degree_{degree}",
            "formula": formula,
            "r_squared": r_squared,
            "parameters": {f"coeff_{degree - i}": coeff for i, coeff in enumerate(coeffs)},
            "predict_func": poly
        }
    
    def predict(self, x: float) -> float:
        if self.model is None or self.model.predict_func is None:
            raise ValueError("Model not fitted yet")
        return self.model.predict_func(x)
    
    def find_optimal_weight(
        self,
        target_accuracy: float,
        min_weight: float,
        max_weight: float,
        tolerance: float = 1e-6
    ) -> Optional[float]:
        if self.model is None or self.model.predict_func is None:
            return None
        
        pred_min = self.predict(min_weight)
        pred_max = self.predict(max_weight)
        
        if pred_max < target_accuracy:
            if self.model.type == "logistic" or pred_max > pred_min:
                return None
        
        if pred_min >= target_accuracy:
            return min_weight
        
        low = min_weight
        high = max_weight
        best_weight = None
        
        for _ in range(100):
            mid = (low + high) / 2
            pred = self.predict(mid)
            
            if abs(pred - target_accuracy) < tolerance:
                return mid
            
            if pred < target_accuracy:
                if self.model.type == "linear" and self.model.parameters.get("slope", 0) > 0:
                    low = mid
                elif self.model.type == "linear" and self.model.parameters.get("slope", 0) < 0:
                    high = mid
                else:
                    low = mid
            else:
                high = mid
                best_weight = mid
        
        return best_weight if best_weight is not None else high


class Visualizer:
    def __init__(self):
        pass
    
    def plot_ascii(
        self,
        x: List[float],
        y: List[float],
        x_label: str = "X",
        y_label: str = "Y",
        width: int = 60,
        height: int = 20
    ) -> str:
        if len(x) == 0 or len(y) == 0:
            return "No data to plot"
        
        x_arr = np.array(x)
        y_arr = np.array(y)
        
        x_min, x_max = x_arr.min(), x_arr.max()
        y_min, y_max = y_arr.min(), y_arr.max()
        
        x_range = x_max - x_min if x_max != x_min else 1
        y_range = y_max - y_min if y_max != y_min else 1
        
        canvas = [[' ' for _ in range(width + 10)] for _ in range(height + 2)]
        
        for row in range(height + 1):
            canvas[row][0] = '|'
        
        for col in range(width + 1):
            canvas[height][col + 2] = '-'
        canvas[height][0] = '+'
        canvas[height][1] = '-'
        
        data_points = set()
        for xi, yi in zip(x_arr, y_arr):
            col = int(((xi - x_min) / x_range) * (width - 1)) + 2
            row = height - int(((yi - y_min) / y_range) * (height - 1))
            data_points.add((row, col))
            if 0 <= row < height and 2 <= col < width + 2:
                canvas[row][col] = '*'
        
        sorted_indices = np.argsort(x_arr)
        x_sorted = x_arr[sorted_indices]
        y_sorted = y_arr[sorted_indices]
        
        for i in range(len(x_sorted) - 1):
            x1, y1 = x_sorted[i], y_sorted[i]
            x2, y2 = x_sorted[i + 1], y_sorted[i + 1]
            
            col1 = int(((x1 - x_min) / x_range) * (width - 1)) + 2
            row1 = height - int(((y1 - y_min) / y_range) * (height - 1))
            col2 = int(((x2 - x_min) / x_range) * (width - 1)) + 2
            row2 = height - int(((y2 - y_min) / y_range) * (height - 1))
            
            steps = max(abs(col2 - col1), abs(row2 - row1))
            for step in range(steps + 1):
                t = step / steps if steps > 0 else 0
                col = int(round(col1 + t * (col2 - col1)))
                row = int(round(row1 + t * (row2 - row1)))
                if (row, col) not in data_points and 0 <= row < height and 2 <= col < width + 2:
                    canvas[row][col] = '·'
        
        result = []
        result.append(f"  {y_label}")
        result.append(f"    +{'-' * width}+")
        
        for row in range(height):
            y_val = y_max - (row / height) * y_range
            line = ''.join(canvas[row])
            if row == 0:
                result.append(f"{y_val:5.2f}|{line[1:]}")
            elif row == height // 2:
                result.append(f"{y_val:5.2f}|{line[1:]}")
            else:
                result.append(f"     |{line[1:]}")
        
        result.append(f"    +{'-' * width}+ {x_label}")
        
        x_ticks = [x_min, (x_min + x_max) / 2, x_max]
        tick_str = "     "
        for tick in x_ticks:
            tick_label = f"{tick:.1f}"
            pos = int(((tick - x_min) / x_range) * (width - 1))
            while len(tick_str) < pos + 5:
                tick_str += ' '
            tick_str = tick_str[:pos + 5] + tick_label + tick_str[pos + 5 + len(tick_label):]
        result.append(tick_str)
        
        result.append("\n  Data points:")
        for xi, yi in zip(x, y):
            result.append(f"    ({xi:.2f}, {yi:.4f})")
        
        return '\n'.join(result)
    
    def plot_matplotlib(
        self,
        x: List[float],
        y_exact: List[float],
        y_partial: Optional[List[float]] = None,
        title: str = "Weight vs Recognition Rate",
        x_label: str = "Weight",
        y_label: str = "Recognition Rate",
        save_path: Optional[str] = None,
        show: bool = False
    ):
        if not HAS_MATPLOTLIB:
            raise ImportError("Matplotlib is not installed")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        x_arr = np.array(x)
        y_exact_arr = np.array(y_exact)
        
        sort_idx = np.argsort(x_arr)
        x_sorted = x_arr[sort_idx]
        y_exact_sorted = y_exact_arr[sort_idx]
        
        ax.plot(x_sorted, y_exact_sorted, 'bo-', linewidth=2, markersize=8, label='Exact Match Rate')
        
        if y_partial is not None:
            y_partial_arr = np.array(y_partial)[sort_idx]
            ax.plot(x_sorted, y_partial_arr, 'gs--', linewidth=2, markersize=8, label='Partial Match Rate')
        
        ax.set_xlabel(x_label, fontsize=12)
        ax.set_ylabel(y_label, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([-0.05, 1.05])
        
        for xi, yi in zip(x_sorted, y_exact_sorted):
            ax.annotate(f'{yi:.1%}', (xi, yi), textcoords="offset points", xytext=(0, 10), ha='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        plt.close(fig)
    
    def plot_regression(
        self,
        x: List[float],
        y: List[float],
        regression_model: Dict[str, Any],
        title: str = "Regression Analysis",
        x_label: str = "Weight",
        y_label: str = "Recognition Rate",
        save_path: Optional[str] = None,
        show: bool = False
    ):
        if not HAS_MATPLOTLIB:
            raise ImportError("Matplotlib is not installed")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        x_arr = np.array(x)
        y_arr = np.array(y)
        
        ax.scatter(x_arr, y_arr, color='blue', s=100, alpha=0.7, label='Data Points')
        
        x_smooth = np.linspace(min(x_arr), max(x_arr), 100)
        
        model_type = regression_model.get("type", "unknown")
        params = regression_model.get("parameters", {})
        
        if model_type == "linear":
            slope = params.get("slope", 0)
            intercept = params.get("intercept", 0)
            y_smooth = intercept + slope * x_smooth
        elif model_type == "logistic":
            k = params.get("k", 1)
            x0 = params.get("x0", 0)
            y_smooth = 1.0 / (1.0 + np.exp(-k * (x_smooth - x0)))
        elif model_type.startswith("polynomial"):
            coeffs = [params.get(f"coeff_{i}", 0) for i in range(len(params))]
            if coeffs:
                poly = np.poly1d(coeffs)
                y_smooth = poly(x_smooth)
            else:
                y_smooth = x_smooth * 0
        else:
            y_smooth = x_smooth * 0
        
        ax.plot(x_smooth, y_smooth, 'r-', linewidth=2, label=f'{model_type.capitalize()} Regression')
        
        ax.set_xlabel(x_label, fontsize=12)
        ax.set_ylabel(y_label, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        r_squared = regression_model.get("r_squared", 0)
        formula = regression_model.get("formula", "N/A")
        
        text_str = f"Model: {model_type}\n"
        text_str += f"Formula: {formula}\n"
        text_str += f"R² = {r_squared:.4f}"
        
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        ax.text(0.05, 0.95, text_str, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)
        
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([-0.05, 1.05])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        plt.close(fig)
    
    def plot_false_positive_trend(
        self,
        x: List[float],
        fp_counts: List[int],
        title: str = "False Positive Trend",
        x_label: str = "Weight",
        y_label: str = "False Positive Count",
        save_path: Optional[str] = None,
        show: bool = False
    ):
        if not HAS_MATPLOTLIB:
            raise ImportError("Matplotlib is not installed")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        x_arr = np.array(x)
        fp_arr = np.array(fp_counts)
        
        sort_idx = np.argsort(x_arr)
        x_sorted = x_arr[sort_idx]
        fp_sorted = fp_arr[sort_idx]
        
        ax.bar(range(len(x_sorted)), fp_sorted, color='orange', alpha=0.7)
        ax.set_xticks(range(len(x_sorted)))
        ax.set_xticklabels([f'{w:.1f}' for w in x_sorted])
        
        ax.set_xlabel(x_label, fontsize=12)
        ax.set_ylabel(y_label, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        for i, count in enumerate(fp_sorted):
            ax.annotate(f'{count}', (i, count), textcoords="offset points", xytext=(0, 5), ha='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        if show:
            plt.show()
        
        plt.close(fig)
