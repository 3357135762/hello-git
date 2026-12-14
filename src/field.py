"""数据管理模块：管理网格标量场（双缓冲）与 Dirichlet 边界施加。"""

from __future__ import annotations

from typing import Dict, Tuple

from .config import BoundarySpec
from .grid import Grid


class ScalarField:
    """温度场 T，按行优先展平为一维列表：二维时 index = j * nx + i。"""

    def __init__(
        self,
        grid: Grid,
        initial_fn,
        boundaries: Dict[str, BoundarySpec],
        time: float = 0.0,
    ) -> None:
        self.grid = grid
        self.boundaries = boundaries
        size = grid.size
        self._buffers = [[0.0] * size, [0.0] * size]
        self._active = 0

        for idx, i, j in grid.nodes():
            x, y = grid.x(i), grid.y(j)
            self._buffers[0][idx] = initial_fn(x, y, 0.0)
        self.apply_dirichlet(time)

    @property
    def current(self) -> list:
        """当前时间层的场（只读用途）。"""
        return self._buffers[self._active]

    @property
    def next(self) -> list:
        """写入下一时间层的缓冲区。"""
        return self._buffers[1 - self._active]

    def swap(self) -> None:
        self._active = 1 - self._active

    def apply_dirichlet(self, time: float) -> None:
        """在指定时刻把所有 Dirichlet 边界节点设为给定值。"""
        g = self.grid
        data = self.current
        bc = self.boundaries
        for j in range(g.ny):
            if bc["x_left"].kind == "dirichlet":
                data[g.index(0, j)] = bc["x_left"].fn(g.x(0), g.y(j), time)
            if bc["x_right"].kind == "dirichlet":
                data[g.index(g.nx - 1, j)] = bc["x_right"].fn(g.x(g.nx - 1), g.y(j), time)
        if g.dimension == 2:
            for i in range(g.nx):
                if bc["y_bottom"].kind == "dirichlet":
                    data[g.index(i, 0)] = bc["y_bottom"].fn(g.x(i), g.y(0), time)
                if bc["y_top"].kind == "dirichlet":
                    data[g.index(i, g.ny - 1)] = bc["y_top"].fn(g.x(i), g.y(g.ny - 1), time)

    def stats(self) -> Tuple[float, float, float]:
        data = self.current
        total = sum(data)
        return min(data), max(data), total / len(data)
