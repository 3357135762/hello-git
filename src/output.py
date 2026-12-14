"""输出模块：VTK（ParaView 可直接打开）、CSV 场数据与统计历史。"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional

from .config import SimulationConfig
from .field import ScalarField
from .grid import Grid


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
