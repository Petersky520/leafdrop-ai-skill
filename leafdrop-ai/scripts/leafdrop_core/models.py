"""JSON-compatible records. Pixel buffers are transient attributes, never JSON fields."""
import math

import numpy as np

SIDE_VIEW = "SIDE_VIEW"
OBLIQUE_CORRECTED = "OBLIQUE_CORRECTED"
TOP_DOWN_FALLBACK = "TOP_DOWN_FALLBACK"
FIT_METHOD = "ellipse"
FIT_METHODS = ("ellipse", "circle", "height_width", "polynomial")
TOUCHES_BOUNDARY = "液滴轮廓触及图像或 ROI 边界，请保留完整液滴。"


class Result(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def bounded(value, low, high, label):
    if isinstance(value, bool) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{label}须为 {low} 到 {high} 之间的有限数值。")
    return value


def least_squares(residual, initial, lower, upper, iterations=150):
    """Projected Levenberg–Marquardt with a scaled diagonal and finite differences."""
    x = np.asarray(initial, dtype=float)
    damping = 1e-3
    r = residual(x)
    for _ in range(iterations):
        jac = np.column_stack([(residual(x + delta) - r) / 1e-6
                               for delta in np.eye(x.size) * 1e-6])
        h = jac.T @ jac
        step = np.linalg.solve(h + damping * np.diag(np.maximum(np.diag(h), 1e-10)), -jac.T @ r)
        y = np.clip(x + step, lower, upper)
        if np.max(abs(y - x)) < 1e-9:
            break
        trial = residual(y)
        if trial @ trial < r @ r:
            x, r = y, trial
            damping = max(damping / 3, 1e-10)
        else:
            damping *= 6
    if not np.isfinite(r).all():
        raise ValueError("拟合失败，请检查轮廓和输入数值。")
    return x
