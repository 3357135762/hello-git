#!/usr/bin/env python3
"""一键运行 examples/ 下的全部算例，并打印每个算例的摘要。"""

from __future__ import annotations

import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import load_config, run  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    configs = sorted(glob.glob(os.path.join(HERE, "examples", "*.json")))
    if not configs:
        print("没有找到示例配置")
        return 1
    for path in configs:
        cfg = load_config(path)
        result = run(cfg, verbose=False)
        with open(result.summary_path, "r", encoding="utf-8") as handle:
            summary = json.load(handle)
        print(
            f"{cfg.case_name:32s} steps={summary['nsteps']:6d} "
            f"dt={summary['dt_used']:.4g} outputs={len(summary['output_steps'])} "
            f"-> {os.path.relpath(result.summary_path, HERE)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
