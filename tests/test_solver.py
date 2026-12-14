"""单元与回归测试：python -m unittest discover -s tests -v"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import build_config, run  # noqa: E402
from src.config import ConfigError  # noqa: E402
from src.kernel import StabilityError, maximum_stable_dt, plan_timesteps  # noqa: E402
from src.grid import Grid  # noqa: E402


def make_config(**overrides) -> dict:
    """生成一份最小可用的二维配置，再用 overrides 覆盖。"""
    cfg = {
        "case_name": "unit_test",
        "dimension": 1,
        "domain": {"x": [0.0, 1.0]},
        "grid": {"nx": 21},
        "material": {"rho": 1.0, "cp": 1.0, "k": 1.0},
        "time": {"t_end": 0.01, "dt": None, "safety": 0.9, "output_interval": 10},
        "initial_condition": {"type": "expression", "expression": "sin(pi*x)"},
        "boundary_conditions": {
            "x_left": {"type": "dirichlet", "value": 0.0},
            "x_right": {"type": "dirichlet", "value": 0.0},
        },
        "output": {"directory": tempfile.gettempdir(), "prefix": "test", "formats": []},
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key].update(value)
        else:
            cfg[key] = value
    return cfg


class SolverTests(unittest.TestCase):
    def test_1d_steady_linear_profile(self):
        cfg = make_config(
            initial_condition={"type": "expression", "expression": "x"},
            boundary_conditions={
                "x_left": {"type": "dirichlet", "value": 0.0},
                "x_right": {"type": "dirichlet", "value": 1.0},
            },
        )
        result = run(build_config(cfg, base_dir=tempfile.gettempdir()), verbose=False)
        for i in range(result.grid.nx):
            self.assertAlmostEqual(result.field.current[i], result.grid.x(i), places=12)

    def test_1d_sine_decay_matches_analytic(self):
        cfg = make_config(
            grid={"nx": 101},
            time={"t_end": 0.01, "dt": None, "safety": 0.9, "output_interval": 10},
            initial_condition={"type": "expression", "expression": "sin(pi*x)"},
        )
        result = run(build_config(cfg, base_dir=tempfile.gettempdir()), verbose=False)
        expected = math.exp(-math.pi ** 2 * cfg["time"]["t_end"])
        for i in range(result.grid.nx):
            self.assertAlmostEqual(result.field.current[i], expected * math.sin(math.pi * result.grid.x(i)), delta=1e-4)

    def test_1d_neumann_zero_flux_conserves_mean(self):
        cfg = make_config(
            grid={"nx": 51},
            time={"t_end": 0.02, "dt": None, "safety": 0.9, "output_interval": 10},
            initial_condition={"type": "expression", "expression": "exp(-100*(x-0.5)*(x-0.5))"},
            boundary_conditions={
                "x_left": {"type": "neumann", "flux": 0.0},
                "x_right": {"type": "neumann", "flux": 0.0},
            },
        )
        result = run(build_config(cfg, base_dir=tempfile.gettempdir()), verbose=False)
        g = result.grid
        weights = [0.5 if i in (0, g.nx - 1) else 1.0 for i in range(g.nx)]
        initial_mean = sum(
            w * math.exp(-100 * (g.x(i) - 0.5) ** 2) for i, w in enumerate(weights)
        ) / sum(weights)
        final_mean = sum(w * t for w, t in zip(weights, result.field.current)) / sum(weights)
        # 零通量边界守恒的是梯形积分（节点算术平均不是守恒量）
        self.assertAlmostEqual(final_mean, initial_mean, delta=1e-10)

    def test_2d_neumann_zero_flux_conserves_mean(self):
        cfg = make_config(
            dimension=2,
            domain={"y": [0.0, 1.0]},
            grid={"nx": 21, "ny": 17},
            time={"t_end": 0.005, "dt": None, "safety": 0.9, "output_interval": 10},
            initial_condition={"type": "expression", "expression": "x*y + 0.1*sin(2*pi*x)*cos(2*pi*y)"},
            boundary_conditions={
                "x_left": {"type": "neumann", "gradient": 0.0},
                "x_right": {"type": "neumann", "gradient": 0.0},
                "y_bottom": {"type": "neumann", "gradient": 0.0},
                "y_top": {"type": "neumann", "gradient": 0.0},
            },
        )
        config = build_config(cfg, base_dir=tempfile.gettempdir())
        grid = Grid.from_config(config)
        wx = [0.5 if i in (0, grid.nx - 1) else 1.0 for i in range(grid.nx)]
        wy = [0.5 if j in (0, grid.ny - 1) else 1.0 for j in range(grid.ny)]

        def weighted_mean(values):
            total = sum(wx[i] * wy[j] * values[j * grid.nx + i]
                        for j in range(grid.ny) for i in range(grid.nx))
            return total / (sum(wx) * sum(wy))

        initial_values = [
            grid.x(i) * grid.y(j)
            + 0.1 * math.sin(2 * math.pi * grid.x(i)) * math.cos(2 * math.pi * grid.y(j))
            for j in range(grid.ny) for i in range(grid.nx)
        ]
        result = run(config, verbose=False)
        self.assertAlmostEqual(weighted_mean(result.field.current),
                               weighted_mean(initial_values), delta=1e-10)

    def test_2d_periodic_mode_decay(self):
        cfg = make_config(
            dimension=2,
            domain={"y": [0.0, 1.0]},
            grid={"nx": 48, "ny": 48},
            time={"t_end": 0.005, "dt": None, "safety": 0.9, "output_interval": 10},
            initial_condition={"type": "expression", "expression": "sin(2*pi*x)*cos(2*pi*y)"},
            boundary_conditions={
                "x_left": {"type": "periodic"},
                "x_right": {"type": "periodic"},
                "y_bottom": {"type": "periodic"},
                "y_top": {"type": "periodic"},
            },
        )
        result = run(build_config(cfg, base_dir=tempfile.gettempdir()), verbose=False)
        expected = math.exp(-8 * math.pi ** 2 * cfg["time"]["t_end"])
        for idx, i, j in result.grid.nodes():
            want = expected * math.sin(2 * math.pi * result.grid.x(i)) * math.cos(2 * math.pi * result.grid.y(j))
            self.assertAlmostEqual(result.field.current[idx], want, delta=5e-3)

    def test_time_step_stability_guard(self):
        cfg = make_config(time={"t_end": 0.01, "dt": 10.0, "strict_stability": False, "output_interval": 10})
        config = build_config(cfg, base_dir=tempfile.gettempdir())
        plan = plan_timesteps(config, Grid.from_config(config))
        self.assertLessEqual(plan.dt, plan.dt_stable_max * (1 + 1e-12))
        self.assertTrue(plan.messages)

        cfg["time"]["strict_stability"] = True
        with self.assertRaises(StabilityError):
            plan_timesteps(build_config(cfg, base_dir=tempfile.gettempdir()), Grid.from_config(config))

        self.assertTrue(math.isinf(maximum_stable_dt(build_config({
            **make_config(), "material": {"rho": 1.0, "cp": 1.0, "k": 0.0}
        }), Grid.from_config(config))))

    def test_vtk_output_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_config(
                grid={"nx": 5},
                time={"t_end": 0.001, "dt": None, "safety": 0.9, "output_interval": 1},
                output={"directory": tmp, "prefix": "snap", "formats": ["vtk"]},
            )
            result = run(build_config(cfg, base_dir=tmp), verbose=False)
            self.assertTrue(os.path.isfile(result.summary_path))
            vtk_path = result.files[0]
            with open(vtk_path, "r", encoding="ascii") as handle:
                lines = handle.read().splitlines()
            self.assertTrue(lines[0].startswith("# vtk DataFile Version"))
            self.assertIn("DIMENSIONS 5 1 1", lines)
            self.assertIn("POINT_DATA 5", lines)
            self.assertEqual(len(lines) - lines.index("LOOKUP_TABLE default") - 1, 5)

    def test_config_validation(self):
        bad = make_config()
        del bad["boundary_conditions"]["x_right"]
        with self.assertRaises(ConfigError):
            build_config(bad, base_dir=tempfile.gettempdir())

        bad = make_config(boundary_conditions={
            "x_left": {"type": "periodic"},
            "x_right": {"type": "dirichlet", "value": 0.0},
        })
        with self.assertRaises(ConfigError):
            build_config(bad, base_dir=tempfile.gettempdir())


if __name__ == "__main__":
    unittest.main(verbosity=2)
