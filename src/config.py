"""输入模块：读取 JSON 配置、校验并规整为求解器可直接使用的对象。"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

from .expression import ScalarFunction, compile_scalar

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
