"""计算内核：显式 FTCS 时间推进、稳定性控制与边界离散。

控制方程:  rho * cp * dT/dt = k * Laplacian(T)  =>  dT/dt = alpha * Laplacian(T)
其中 alpha = k / (rho * cp)。

边界处理（虚节点 / 镜像法）：
  Dirichlet: 边界节点直接给定 T，且不参与时间推进。
  Neumann:   q_n = -k*dT/dn 先换算为 dT/dn，再用中心差分得到虚节点：
             左/下边界  T_ghost = T_inner + 2*dx*dT/dn
             右/上边界  T_ghost = T_inner + 2*dx*dT/dn
             代入后  Lap = 2*(T_inner - T_boundary)/dx^2 + 2*(dT/dn)/dx
  Periodic:  首尾节点互不重复，虚节点取对侧的内部节点。

稳定性：显式格式要求 alpha*dt*(sum 1/h^2) <= 1/2。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

from .config import SimulationConfig
from .field import ScalarField
from .grid import Grid


class StabilityError(ValueError):
    """用户要求严格稳定性检查且 dt 超过显式格式上限。"""


@dataclass
class TimePlan:
    dt: float
    nsteps: int
    dt_stable_max: float
    messages: List[str]


def maximum_stable_dt(cfg: SimulationConfig, grid: Grid) -> float:
    """返回显式格式允许的最大时间步；alpha=0 时返回 inf。"""
    alpha = cfg.alpha
    if alpha <= 0:
        return math.inf
    inv_h2 = 1.0 / (grid.dx * grid.dx)
    if grid.dimension == 2:
        inv_h2 += 1.0 / (grid.dy * grid.dy)
    return 1.0 / (2.0 * alpha * inv_h2)


def plan_timesteps(cfg: SimulationConfig, grid: Grid) -> TimePlan:
    """根据稳定性条件规划实际时间步，保证最后一步恰好落在 t_end。"""
    dt_max = maximum_stable_dt(cfg, grid)
    messages: List[str] = []

    if math.isinf(dt_max):
        requested = cfg.dt if cfg.dt is not None else cfg.t_end
    else:
        auto = cfg.safety * dt_max
        requested = auto if cfg.dt is None else cfg.dt
        if requested > dt_max * (1.0 + 1e-12):
            if cfg.strict_stability:
                raise StabilityError(
                    f"dt={cfg.dt:.6g} 超过稳定性上限 dt_max={dt_max:.6g}；"
                    f"请减小 dt、增大网格间距，或设置 strict_stability=false 自动调整"
                )
            messages.append(
                f"dt={cfg.dt:.6g} 超过稳定性上限 {dt_max:.6g}，已自动改为 {auto:.6g}（safety={cfg.safety}）"
            )
            requested = auto

    nsteps = max(1, math.ceil(cfg.t_end / requested - 1e-12))
    if nsteps > cfg.max_steps:
        raise StabilityError(
            f"需要 {nsteps} 步才能到达 t_end={cfg.t_end}，超过 time.max_steps={cfg.max_steps}；"
            f"请增大 dt 或缩短 t_end"
        )
    dt = cfg.t_end / nsteps  # 最后一步精确落在 t_end
    return TimePlan(dt=dt, nsteps=nsteps, dt_stable_max=dt_max, messages=messages)


def advance(field: ScalarField, cfg: SimulationConfig, grid: Grid, dt: float, t_next: float) -> None:
    """推进一个时间步：T^{n+1} = T^n + alpha*dt*Laplacian(T^n)。"""
    T = field.current
    Tn = field.next
    bc = field.boundaries
    alpha = cfg.alpha
    coef = alpha * dt
    nx, ny = grid.nx, grid.ny
    inv_dx2 = 1.0 / (grid.dx * grid.dx)
    inv_dy2 = 1.0 / (grid.dy * grid.dy) if grid.dimension == 2 else 0.0
    left_n = bc["x_left"].kind == "neumann"
    right_n = bc["x_right"].kind == "neumann"
    left_d = bc["x_left"].kind == "dirichlet"
    right_d = bc["x_right"].kind == "dirichlet"
    bottom_n = grid.dimension == 2 and bc["y_bottom"].kind == "neumann"
    top_n = grid.dimension == 2 and bc["y_top"].kind == "neumann"
    bottom_d = grid.dimension == 2 and bc["y_bottom"].kind == "dirichlet"
    top_d = grid.dimension == 2 and bc["y_top"].kind == "dirichlet"

    for j in range(ny):
        y = grid.y(j)
        row = j * nx
        for i in range(nx):
            idx = row + i
            x = grid.x(i)

            # Dirichlet 边界直接赋值（角点处 Dirichlet 优先于 Neumann）
            if i == 0 and left_d:
                Tn[idx] = bc["x_left"].fn(grid.x(0), y, t_next)
                continue
            if i == nx - 1 and right_d:
                Tn[idx] = bc["x_right"].fn(grid.x(nx - 1), y, t_next)
                continue
            if grid.dimension == 2 and j == 0 and bottom_d:
                Tn[idx] = bc["y_bottom"].fn(x, grid.y(0), t_next)
                continue
            if grid.dimension == 2 and j == ny - 1 and top_d:
                Tn[idx] = bc["y_top"].fn(x, grid.y(ny - 1), t_next)
                continue

            center = T[idx]

            # x 方向离散
            if grid.periodic_x:
                il = nx - 1 if i == 0 else i - 1
                ir = 0 if i == nx - 1 else i + 1
                lap_x = (T[row + ir] - 2.0 * center + T[row + il]) * inv_dx2
            elif i == 0:  # 左 Neumann（左 Dirichlet 已在上面跳过）
                grad = bc["x_left"].fn(grid.x(0), y, t_next) if left_n else 0.0
                lap_x = 2.0 * (T[idx + 1] - center) * inv_dx2 + 2.0 * grad / grid.dx
            elif i == nx - 1:  # 右 Neumann
                grad = bc["x_right"].fn(grid.x(nx - 1), y, t_next) if right_n else 0.0
                lap_x = 2.0 * (T[idx - 1] - center) * inv_dx2 + 2.0 * grad / grid.dx
            else:
                lap_x = (T[idx + 1] - 2.0 * center + T[idx - 1]) * inv_dx2

            lap = lap_x

            # y 方向离散（二维）
            if grid.dimension == 2:
                if grid.periodic_y:
                    jl = ny - 1 if j == 0 else j - 1
                    jr = 0 if j == ny - 1 else j + 1
                    lap_y = (T[jr * nx + i] - 2.0 * center + T[jl * nx + i]) * inv_dy2
                elif j == 0:
                    grad = bc["y_bottom"].fn(x, grid.y(0), t_next) if bottom_n else 0.0
                    lap_y = 2.0 * (T[nx + i] - center) * inv_dy2 + 2.0 * grad / grid.dy
                elif j == ny - 1:
                    grad = bc["y_top"].fn(x, grid.y(ny - 1), t_next) if top_n else 0.0
                    lap_y = 2.0 * (T[(ny - 2) * nx + i] - center) * inv_dy2 + 2.0 * grad / grid.dy
                else:
                    lap_y = (T[(j + 1) * nx + i] - 2.0 * center + T[(j - 1) * nx + i]) * inv_dy2
                lap += lap_y

            Tn[idx] = center + coef * lap

    field.swap()
