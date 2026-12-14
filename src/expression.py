"""安全的表达式求值工具。

配置文件中的初始条件、边界条件既可以是常数，也可以是 Python 风格的数学
表达式。求值环境只暴露数学函数，屏蔽内置函数，避免误执行任意代码。

可用变量：x, y, t；可用函数：sin/cos/tan/exp/log/sqrt/abs/min/max/pow 等。
"""

from __future__ import annotations

import math
from typing import Callable

_SAFE_NAMES = (
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
    "sinh", "cosh", "tanh", "exp", "log", "log10", "sqrt",
    "fabs", "floor", "ceil", "pow",
)
_ENV = {name: getattr(math, name) for name in _SAFE_NAMES}
_ENV.update({
    "pi": math.pi,
    "e": math.e,
    "abs": abs,
    "min": min,
    "max": max,
})

ScalarFunction = Callable[[float, float, float], float]


def compile_scalar(spec, context: str = "value") -> ScalarFunction:
    """把常数或字符串表达式编译成 f(x, y, t) -> float。"""
    if isinstance(spec, bool):
        raise ValueError(f"{context}: 布尔值不是合法的数值/表达式")
    if isinstance(spec, (int, float)):
        value = float(spec)
        return lambda x=0.0, y=0.0, t=0.0: value
    if not isinstance(spec, str):
        raise ValueError(f"{context}: 期望数值或字符串表达式，得到 {type(spec).__name__}")

    try:
        code = compile(spec, f"<{context}>", "eval")
    except SyntaxError as exc:
        raise ValueError(f"{context}: 表达式 {spec!r} 语法错误: {exc.msg}") from exc

    def evaluate(x: float = 0.0, y: float = 0.0, t: float = 0.0) -> float:
        local = dict(_ENV, x=x, y=y, t=t)
        try:
            return float(eval(code, {"__builtins__": {}}, local))  # noqa: S307 - 白名单环境
        except Exception as exc:  # 除零、变量名拼错等
            raise ValueError(f"{context}: 表达式 {spec!r} 在 x={x}, y={y}, t={t} 处求值失败: {exc}") from exc

    # 提前检查表达式是否只用到白名单变量
    try:
        evaluate(0.0, 0.0, 0.0)
    except ValueError as exc:
        if "求值失败" in str(exc) and "name" in str(exc).lower():
            raise ValueError(f"{context}: 表达式 {spec!r} 使用了未定义的变量或函数") from exc
    return evaluate
