#!/usr/bin/env python3
"""命令行入口：python heat_solver.py --config examples/1d_dirichlet.json"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import ConfigError, load_config, run  # noqa: E402
from src.kernel import StabilityError  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="一维/二维传热方程通用求解器 rho*cp*dT/dt = k*Laplacian(T)"
    )
    parser.add_argument("--config", "-c", required=True, help="JSON 配置文件路径")
    parser.add_argument("--quiet", "-q", action="store_true", help="不打印进度信息")
    parser.add_argument("--output-dir", "-o", help="覆盖配置中的输出目录")
    parser.add_argument("--formats", help="覆盖输出格式，逗号分隔，如 vtk 或 vtk,csv")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
        if args.output_dir:
            cfg.output_dir = os.path.abspath(args.output_dir)
        if args.formats:
            cfg.formats = tuple(f.strip().lower() for f in args.formats.split(",") if f.strip())
            if not cfg.formats or set(cfg.formats) - {"vtk", "csv"}:
                raise ConfigError("--formats 只能是 vtk 和/或 csv 的逗号分隔列表")
        run(cfg, verbose=not args.quiet)
    except (ConfigError, StabilityError, ValueError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
