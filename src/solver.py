"""主流程编排：输入 -> 初始化 -> 数据管理 -> 计算内核 -> 输出。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .config import SimulationConfig
from .field import ScalarField
from .grid import Grid
from .kernel import advance, plan_timesteps
from .output import OutputManager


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
