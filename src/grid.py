"""结构初始化模块：网格坐标、边界类型与初始场。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Tuple

from .config import SimulationConfig


@dataclass
class Grid:
    """结构化笛卡尔网格（节点居中，行优先存储，x 变化最快）。

    非周期方向: dx = (xmax - xmin) / (nx - 1)，首尾节点落在边界上。
    周期方向:   dx = (xmax - xmin) / nx，首尾节点相差一个网格间距。
    """

    dimension: int
    nx: int
    ny: int
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    dx: float
    dy: float
    periodic_x: bool = False
    periodic_y: bool = False

    @classmethod
    def from_config(cls, cfg: SimulationConfig) -> "Grid":
        px = cfg.boundaries["x_left"].kind == "periodic"
        py = cfg.dimension == 2 and cfg.boundaries["y_bottom"].kind == "periodic"
        xmin, xmax = cfg.x_bounds
        ymin, ymax = cfg.y_bounds if cfg.y_bounds is not None else (0.0, 1.0)
        nx, ny = cfg.nx, cfg.ny or 1
        return cls(
            dimension=cfg.dimension,
            nx=nx,
            ny=ny,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            dx=(xmax - xmin) / (nx if px else nx - 1),
            dy=(ymax - ymin) / (ny if py else ny - 1) if cfg.dimension == 2 else 1.0,
            periodic_x=px,
            periodic_y=py,
        )

    @property
    def size(self) -> int:
        return self.nx * self.ny

    def x(self, i: int) -> float:
        return self.xmin + i * self.dx

    def y(self, j: int) -> float:
        return self.ymin + j * self.dy

    def index(self, i: int, j: int = 0) -> int:
        """一维用 index(i)，二维用 index(i, j)；i 为 x 方向索引。"""
        return j * self.nx + i

    def nodes(self) -> Iterator[Tuple[int, int, int]]:
        """遍历所有内部网格点，产出 (扁平索引, i, j)。"""
        for j in range(self.ny):
            base = j * self.nx
            for i in range(self.nx):
                yield base + i, i, j

    def describe(self) -> str:
        if self.dimension == 1:
            return f"1D: nx={self.nx}, x=[{self.xmin}, {self.xmax}], dx={self.dx:.6g}"
        return (
            f"2D: nx={self.nx}, ny={self.ny}, "
            f"x=[{self.xmin}, {self.xmax}], y=[{self.ymin}, {self.ymax}], "
            f"dx={self.dx:.6g}, dy={self.dy:.6g}"
        )
