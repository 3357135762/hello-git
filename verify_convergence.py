#!/usr/bin/env python3
"""网格收敛性验证：一维 sin(pi*x) 衰减问题与解析解对比。

理论解：T(x,t) = exp(-alpha*pi^2*t) * sin(pi*x)
改变网格数 nx（时间步由稳定性条件自动确定），检查最大误差的收敛阶。
"""

from __future__ import annotations

import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import build_config, run  # noqa: E402


def error_for_nx(nx: int, t_end: float = 0.01) -> float:
    cfg = build_config({
        "case_name": f"convergence_nx{nx}",
        "dimension": 1,
        "domain": {"x": [0.0, 1.0]},
        "grid": {"nx": nx},
        "material": {"rho": 1.0, "cp": 1.0, "k": 1.0},
        "time": {"t_end": t_end, "dt": None, "safety": 0.9, "output_interval": 10 ** 9},
        "initial_condition": {"type": "expression", "expression": "sin(pi*x)"},
        "boundary_conditions": {
            "x_left": {"type": "dirichlet", "value": 0.0},
            "x_right": {"type": "dirichlet", "value": 0.0},
        },
        "output": {"directory": tempfile.gettempdir(), "prefix": "conv", "formats": []},
    }, base_dir=tempfile.gettempdir())
    result = run(cfg, verbose=False)
    exact = math.exp(-math.pi ** 2 * t_end)
    return max(
        abs(actual - exact * math.sin(math.pi * result.grid.x(i)))
        for i, actual in enumerate(result.field.current)
    )


def main() -> None:
    print("nx       max|T_num - T_exact|    order")
    previous = None
    for nx in (21, 41, 81, 161):
        err = error_for_nx(nx)
        order = "" if previous is None else f"{math.log(previous / err, 2):.2f}"
        print(f"{nx:4d}    {err:.6e}          {order}")
        previous = err


if __name__ == "__main__":
    main()
