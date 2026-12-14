"""传热方程求解器包（零第三方依赖）。

模块对应关系（与培训课件第 49 页一致）：
  config.py    输入模块
  grid.py      结构初始化（网格、边界类型、初值）
  field.py     数据管理
  kernel.py    计算内核
  output.py    输出模块
  solver.py    主流程编排
"""

from .config import ConfigError, SimulationConfig, build_config, load_config
from .solver import RunResult, run

__all__ = [
    "ConfigError",
    "SimulationConfig",
    "build_config",
    "load_config",
    "RunResult",
    "run",
]
