#!/usr/bin/env python3


"""传热方程求解器：单文件版，由 src/ 各模块合并生成，零第三方依赖。
直接运行 python heat_solver_single.py 即可执行内置示例；也可传 --config <json>。
"""


from __future__ import annotations


"""安全的表达式求值工具。

配置文件中的初始条件、边界条件既可以是常数，也可以是 Python 风格的数学
表达式。求值环境只暴露数学函数，屏蔽内置函数，避免误执行任意代码。

可用变量：x, y, t；可用函数：sin/cos/tan/exp/log/sqrt/abs/min/max/pow 等。
"""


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


"""输入模块：读取 JSON 配置、校验并规整为求解器可直接使用的对象。"""


import json
import os
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple



BC_KEYS_1D = ("x_left", "x_right")
BC_KEYS_2D = ("x_left", "x_right", "y_bottom", "y_top")


class ConfigError(ValueError):
    """配置文件格式或内容不合法。"""


@dataclass
class BoundarySpec:
    """单个边界的条件描述。

    kind: dirichlet / neumann / periodic
    kind = dirichlet -> fn(x, y, t) 给出边界温度 T
    kind = neumann   -> fn(x, y, t) 给出法向导数 dT/dn（flux 模式已换算）
    kind = periodic  -> fn 为 None
    """

    kind: str
    fn: Optional[ScalarFunction] = None
    source: str = ""


@dataclass
class SimulationConfig:
    case_name: str
    dimension: int
    x_bounds: Tuple[float, float]
    y_bounds: Optional[Tuple[float, float]]
    nx: int
    ny: Optional[int]
    rho: float
    cp: float
    k: float
    t_end: float
    dt: Optional[float]
    safety: float
    strict_stability: bool
    max_steps: int
    output_interval: int
    initial: ScalarFunction
    boundaries: Dict[str, BoundarySpec]
    output_dir: str
    output_prefix: str
    formats: Tuple[str, ...]
    write_initial: bool
    write_final: bool
    base_dir: str = "."

    @property
    def alpha(self) -> float:
        """热扩散率 k / (rho * cp)。"""
        return self.k / (self.rho * self.cp)

    @property
    def bc_keys(self) -> Tuple[str, ...]:
        return BC_KEYS_1D if self.dimension == 1 else BC_KEYS_2D


def _get(mapping: dict, key: str, ctx: str, default=None):
    if key not in mapping:
        if default is None:
            raise ConfigError(f"{ctx}: 缺少必需字段 '{key}'")
        return default
    return mapping[key]


def _number(value, ctx: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{ctx}: 期望数值，得到 {value!r}")
    return float(value)


def _bounds(value, ctx: str) -> Tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ConfigError(f"{ctx}: 期望 [min, max] 两个数")
    lo, hi = _number(value[0], ctx), _number(value[1], ctx)
    if not hi > lo:
        raise ConfigError(f"{ctx}: 必须满足 min < max")
    return lo, hi


def _parse_boundary(spec, key: str, k: float) -> BoundarySpec:
    ctx = f"boundary_conditions.{key}"
    if isinstance(spec, str):
        spec = {"type": spec}
    if not isinstance(spec, dict):
        raise ConfigError(f"{ctx}: 期望对象或字符串")

    kind = str(spec.get("type", "")).strip().lower()
    if kind in ("dirichlet", "fixed", "temperature"):
        raw = spec.get("value", spec.get("expression", 0.0))
        return BoundarySpec("dirichlet", compile_scalar(raw, f"{ctx}.value"), f"dirichlet:{raw}")

    if kind in ("neumann", "flux", "gradient"):
        if "flux" in spec and "gradient" in spec:
            raise ConfigError(f"{ctx}: flux 与 gradient 只能指定一个")
        if "flux" in spec:
            # q_n = -k * dT/dn  =>  dT/dn = -q_n / k
            if k <= 0:
                raise ConfigError(f"{ctx}: k=0 时无法把热流换算成温度梯度")
            raw_fn = compile_scalar(spec["flux"], f"{ctx}.flux")
            fn = lambda x, y, t, f=raw_fn: -f(x, y, t) / k
            return BoundarySpec("neumann", fn, f"flux:{spec['flux']}")
        raw = spec.get("gradient", 0.0)
        return BoundarySpec("neumann", compile_scalar(raw, f"{ctx}.gradient"), f"gradient:{raw}")

    if kind == "periodic":
        return BoundarySpec("periodic", None, "periodic")

    raise ConfigError(f"{ctx}: 不支持的边界类型 {kind!r}（支持 dirichlet/neumann/periodic）")


def load_config(path: str) -> SimulationConfig:
    """从 JSON 文件加载配置。"""
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise ConfigError(f"配置文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        try:
            raw = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"JSON 语法错误: {exc}") from exc
    return build_config(raw, base_dir=os.path.dirname(path))


def build_config(raw: dict, base_dir: str = ".") -> SimulationConfig:
    """把字典形式的配置规整为 SimulationConfig（供程序化调用与测试使用）。"""
    if not isinstance(raw, dict):
        raise ConfigError("配置根节点必须是 JSON 对象")

    case_name = str(raw.get("case_name", "heat_case"))
    dimension = int(_get(raw, "dimension", "root"))
    if dimension not in (1, 2):
        raise ConfigError(f"dimension 只能是 1 或 2，得到 {dimension}")

    domain = _get(raw, "domain", "root")
    if not isinstance(domain, dict):
        raise ConfigError("domain 必须是对象")
    x_bounds = _bounds(_get(domain, "x", "domain"), "domain.x")
    y_bounds = _bounds(_get(domain, "y", "domain"), "domain.y") if dimension == 2 else None

    grid = _get(raw, "grid", "root")
    if not isinstance(grid, dict):
        raise ConfigError("grid 必须是对象")
    nx = int(_number(_get(grid, "nx", "grid"), "grid.nx"))
    if nx < 3:
        raise ConfigError("grid.nx 至少为 3")
    ny = None
    if dimension == 2:
        ny = int(_number(_get(grid, "ny", "grid"), "grid.ny"))
        if ny < 3:
            raise ConfigError("grid.ny 至少为 3")

    material = _get(raw, "material", "root")
    if not isinstance(material, dict):
        raise ConfigError("material 必须是对象")
    rho = _number(_get(material, "rho", "material"), "material.rho")
    cp = _number(_get(material, "cp", "material"), "material.cp")
    k = _number(_get(material, "k", "material"), "material.k")
    if rho <= 0 or cp <= 0:
        raise ConfigError("material.rho 与 material.cp 必须为正数")
    if k < 0:
        raise ConfigError("material.k 不能为负数")

    time_cfg = _get(raw, "time", "root")
    if not isinstance(time_cfg, dict):
        raise ConfigError("time 必须是对象")
    t_end = _number(_get(time_cfg, "t_end", "time"), "time.t_end")
    if t_end <= 0:
        raise ConfigError("time.t_end 必须为正数")
    dt_raw = time_cfg.get("dt")
    dt = None if dt_raw is None else _number(dt_raw, "time.dt")
    if dt is not None and dt <= 0:
        raise ConfigError("time.dt 必须为正数或 null")
    safety = _number(time_cfg.get("safety", 0.9), "time.safety")
    if not 0 < safety <= 1:
        raise ConfigError("time.safety 必须在 (0, 1] 内")
    strict_stability = bool(time_cfg.get("strict_stability", False))
    max_steps = int(_number(time_cfg.get("max_steps", 1000000), "time.max_steps"))
    if max_steps < 1:
        raise ConfigError("time.max_steps 至少为 1")
    output_interval = int(_number(time_cfg.get("output_interval", 1), "time.output_interval"))
    if output_interval < 1:
        raise ConfigError("time.output_interval 至少为 1")

    ic = _get(raw, "initial_condition", "root")
    if isinstance(ic, dict):
        ic_type = str(ic.get("type", "expression")).lower()
        if ic_type in ("const", "constant"):
            value = _get(ic, "value", "initial_condition")
            initial = compile_scalar(value, "initial_condition.value")
        elif ic_type in ("expr", "expression", "function"):
            initial = compile_scalar(_get(ic, "expression", "initial_condition"), "initial_condition.expression")
        else:
            raise ConfigError(f"initial_condition.type 不支持: {ic_type!r}")
    else:
        initial = compile_scalar(ic, "initial_condition")

    bc_raw = _get(raw, "boundary_conditions", "root")
    if not isinstance(bc_raw, dict):
        raise ConfigError("boundary_conditions 必须是对象")
    keys = BC_KEYS_1D if dimension == 1 else BC_KEYS_2D
    boundaries = {}
    for key in keys:
        if key not in bc_raw:
            raise ConfigError(f"boundary_conditions: 缺少 {key}（{dimension}D 必须指定所有边界）")
        boundaries[key] = _parse_boundary(bc_raw[key], key, k)
    for axis, left, right in (("x", "x_left", "x_right"), ("y", "y_bottom", "y_top")):
        if left not in boundaries:  # 1D 没有 y 边界
            continue
        if (boundaries[left].kind == "periodic") != (boundaries[right].kind == "periodic"):
            raise ConfigError(f"{axis} 方向的两个边界必须同时为 periodic")

    out = raw.get("output", {})
    if not isinstance(out, dict):
        raise ConfigError("output 必须是对象")
    output_dir = str(out.get("directory", "results"))
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(base_dir, output_dir)
    formats = tuple(str(f).lower() for f in out.get("formats", ["vtk", "csv"]))
    unknown = set(formats) - {"vtk", "csv"}
    if unknown:
        raise ConfigError(f"output.formats 含不支持的格式: {sorted(unknown)}")

    return SimulationConfig(
        case_name=case_name,
        dimension=dimension,
        x_bounds=x_bounds,
        y_bounds=y_bounds,
        nx=nx,
        ny=ny,
        rho=rho,
        cp=cp,
        k=k,
        t_end=t_end,
        dt=dt,
        safety=safety,
        strict_stability=strict_stability,
        max_steps=max_steps,
        output_interval=output_interval,
        initial=initial,
        boundaries=boundaries,
        output_dir=output_dir,
        output_prefix=str(out.get("prefix", "T")),
        formats=formats,
        write_initial=bool(out.get("write_initial", True)),
        write_final=bool(out.get("write_final", True)),
        base_dir=base_dir,
    )


"""结构初始化模块：网格坐标、边界类型与初始场。"""


from typing import Iterator, Tuple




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


"""数据管理模块：管理网格标量场（双缓冲）与 Dirichlet 边界施加。"""


from typing import Dict, Tuple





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


from typing import List, Tuple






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


"""输出模块：VTK（ParaView 可直接打开）、CSV 场数据与统计历史。"""


from typing import Dict, List, Optional






def write_vtk(path: str, grid: Grid, values: List[float], title: str = "temperature") -> None:
    """写出 legacy ASCII VTK STRUCTURED_POINTS 文件。"""
    nx, ny = grid.nx, grid.ny
    with open(path, "w", encoding="ascii") as handle:
        handle.write("# vtk DataFile Version 3.0\n")
        handle.write(f"{title}\n")
        handle.write("ASCII\n")
        handle.write("DATASET STRUCTURED_POINTS\n")
        handle.write(f"DIMENSIONS {nx} {ny} 1\n")
        if grid.dimension == 1:
            handle.write(f"ORIGIN {grid.xmin:.12g} 0 0\n")
            handle.write(f"SPACING {grid.dx:.12g} 1 1\n")
        else:
            handle.write(f"ORIGIN {grid.xmin:.12g} {grid.ymin:.12g} 0\n")
            handle.write(f"SPACING {grid.dx:.12g} {grid.dy:.12g} 1\n")
        handle.write(f"POINT_DATA {nx * ny}\n")
        handle.write("SCALARS T float 1\n")
        handle.write("LOOKUP_TABLE default\n")
        for j in range(ny):
            row = j * nx
            for i in range(nx):
                handle.write(f"{values[row + i]:.12g}\n")


def write_field_csv(path: str, grid: Grid, values: List[float]) -> None:
    """写出当前时刻的场快照：二维 i,j,x,y,T；一维 i,x,T。"""
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        if grid.dimension == 1:
            handle.write("i,x,T\n")
            for i in range(grid.nx):
                handle.write(f"{i},{grid.x(i):.12g},{values[i]:.12g}\n")
        else:
            handle.write("i,j,x,y,T\n")
            for j in range(grid.ny):
                for i in range(grid.nx):
                    idx = j * grid.nx + i
                    handle.write(
                        f"{i},{j},{grid.x(i):.12g},{grid.y(j):.12g},{values[idx]:.12g}\n"
                    )


class OutputManager:
    """按步数间隔输出场，并汇总历史与运行摘要。"""

    def __init__(self, cfg: SimulationConfig, grid: Grid) -> None:
        self.cfg = cfg
        self.grid = grid
        self.directory = cfg.output_dir
        os.makedirs(self.directory, exist_ok=True)
        self.history: List[dict] = []
        self.files: List[str] = []

    def write_snapshot(self, step: int, time: float, field: ScalarField) -> None:
        values = field.current
        stem = f"{self.cfg.output_prefix}_step{step:06d}"
        if "vtk" in self.cfg.formats:
            path = os.path.join(self.directory, stem + ".vtk")
            write_vtk(path, self.grid, values, f"{self.cfg.case_name} step={step} t={time:.6g}")
            self.files.append(path)
        if "csv" in self.cfg.formats:
            path = os.path.join(self.directory, stem + ".csv")
            write_field_csv(path, self.grid, values)
            self.files.append(path)
        lo, hi, mean = field.stats()
        self.history.append({
            "step": step,
            "time": time,
            "T_min": lo,
            "T_max": hi,
            "T_mean": mean,
        })

    def finalize(self, messages: List[str], dt: float, nsteps: int, dt_max: float) -> str:
        history_path = os.path.join(self.directory, "history.csv")
        with open(history_path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("step,time,T_min,T_max,T_mean\n")
            for row in self.history:
                handle.write(
                    f"{row['step']},{row['time']:.12g},"
                    f"{row['T_min']:.12g},{row['T_max']:.12g},{row['T_mean']:.12g}\n"
                )

        summary: Dict[str, object] = {
            "case_name": self.cfg.case_name,
            "dimension": self.cfg.dimension,
            "grid": self.grid.describe(),
            "alpha": self.cfg.alpha,
            "dt_used": dt,
            "nsteps": nsteps,
            "dt_stable_max": None if math.isinf(dt_max) else dt_max,
            "output_steps": [row["step"] for row in self.history],
            "messages": messages,
        }
        summary_path = os.path.join(self.directory, "summary.json")
        with open(summary_path, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
        return summary_path


"""主流程编排：输入 -> 初始化 -> 数据管理 -> 计算内核 -> 输出。"""


from typing import List, Optional








@dataclass
class RunResult:
    grid: Grid
    field: ScalarField
    dt: float
    nsteps: int
    dt_stable_max: float
    messages: List[str]
    summary_path: str
    files: List[str]


def run(cfg: SimulationConfig, verbose: bool = True) -> RunResult:
    """按配置完整运行一次传热方程求解。"""
    grid = Grid.from_config(cfg)
    plan = plan_timesteps(cfg, grid)
    if verbose:
        print(f"[{cfg.case_name}] {grid.describe()}")
        print(f"[time] t_end={cfg.t_end:g}, dt={plan.dt:.6g}, steps={plan.nsteps}, "
              f"alpha={cfg.alpha:.6g}, dt_max={plan.dt_stable_max:.6g}")
        for msg in plan.messages:
            print(f"[warning] {msg}")

    field = ScalarField(grid, cfg.initial, cfg.boundaries, time=0.0)
    out = OutputManager(cfg, grid)
    if cfg.write_initial:
        out.write_snapshot(0, 0.0, field)

    report_every = max(1, plan.nsteps // 10)
    for step in range(1, plan.nsteps + 1):
        t_next = step * plan.dt
        advance(field, cfg, grid, plan.dt, t_next)
        if step % report_every == 0 or step == plan.nsteps:
            if verbose:
                lo, hi, mean = field.stats()
                print(f"[step {step:6d}/{plan.nsteps}] t={t_next:.6g}  "
                      f"T_min={lo:.6g} T_max={hi:.6g} T_mean={mean:.6g}")
        if step % cfg.output_interval == 0 or (step == plan.nsteps and cfg.write_final):
            out.write_snapshot(step, t_next, field)

    summary_path = out.finalize(plan.messages, plan.dt, plan.nsteps, plan.dt_stable_max)
    if verbose:
        print(f"[done] 输出目录: {cfg.output_dir}")
        print(f"[done] 运行摘要: {summary_path}")
    return RunResult(
        grid=grid,
        field=field,
        dt=plan.dt,
        nsteps=plan.nsteps,
        dt_stable_max=plan.dt_stable_max,
        messages=plan.messages,
        summary_path=summary_path,
        files=out.files,
    )



DEFAULT_CONFIG = {
    "case_name": "1d_dirichlet_single_file",
    "dimension": 1,
    "domain": {"x": [0.0, 1.0]},
    "grid": {"nx": 101},
    "material": {"rho": 1.0, "cp": 1.0, "k": 1.0},
    "time": {"t_end": 0.05, "dt": None, "safety": 0.9, "output_interval": 250},
    "initial_condition": {"type": "expression", "expression": "sin(pi*x)"},
    "boundary_conditions": {
        "x_left": {"type": "dirichlet", "value": 0.0},
        "x_right": {"type": "dirichlet", "value": 0.0},
    },
    "output": {"directory": "results_single", "prefix": "T", "formats": ["vtk", "csv"]},
}

if __name__ == "__main__":
    import sys
    cfg = load_config(sys.argv[sys.argv.index("--config") + 1]) if "--config" in sys.argv else build_config(DEFAULT_CONFIG)
    run(cfg, verbose=True)
