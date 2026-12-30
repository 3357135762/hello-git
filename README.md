# 一维 / 二维传热方程通用求解器

相场法培训第三节作业实现。求解经典传热初值问题

$$\rho c_p \frac{\partial T}{\partial t} = k \nabla^2 T, \qquad \alpha = \frac{k}{\rho c_p}$$

支持一维、二维、任意初值条件、三种边界条件（Dirichlet / Neumann / 周期），可输出 VTK 文件供 ParaView 可视化。**只依赖 Python 标准库**，无需安装 numpy / scipy。

## 1. 项目内容与设计思路

课件第 49 页要求把求解器拆成 5 个模块，本项目的对应关系如下：

| 课件要求 | 代码位置 | 职责 |
| --- | --- | --- |
| 输入模块 | `src/config.py` | 读取 JSON、校验参数、编译初边值表达式 |
| 结构初始化 | `src/grid.py` | 生成节点坐标与网格间距，判断周期方向，初始化温度场 |
| 数据管理 | `src/field.py` | 双缓冲标量场，施加 Dirichlet 边界，统计极值/均值 |
| 计算内核 | `src/kernel.py` | FTCS 时间推进、虚节点边界离散、稳定性步长规划 |
| 输出模块 | `src/output.py` | VTK / CSV 场快照、历史统计、运行摘要 |
| 流程编排 | `src/solver.py` | 串起上述模块，提供 `run(cfg)` API |

### 数值方法

- 时间：一阶显式 FTCS，`T^{n+1} = T^n + α·Δt·∇²T^n`
- 空间：二阶中心差分；均匀结构化网格，节点位于网格线上，x 变化最快（行优先展平）
- 稳定性：`α·Δt·(1/Δx² + 1/Δy²) ≤ 1/2`。`dt = null` 时自动取 `safety × dt_max`；若用户给定 `dt` 超过上限，默认自动收紧并打印警告，`strict_stability = true` 时直接报错；最后一步自动缩短，恰好落在 `t_end`
- Dirichlet：边界节点直接赋值，不参与推进；角点处 Dirichlet 优先于 Neumann
- Neumann：以向外法向为准，`q_n = -k ∂T/∂n`。用虚节点镜像消去后，边界处

  `∂²T/∂n² ≈ 2(T_inner - T_boundary)/h² + 2(∂T/∂n)/h`

  零通量边界下守恒的是**梯形加权积分**（边界节点权重 1/2），不是节点算术平均
- 周期边界：周期方向网格间距取 `L/N` 而非 `L/(N-1)`，首尾节点不重复；虚节点取对侧真实节点
- 表达式：初边值可写常数或数学表达式，变量 `x, y, t`，函数 `sin/cos/tan/exp/log/sqrt/abs/min/max/pow` 等；求值在白名单环境中进行，不开放内置函数

### 已知边界

当前版本面向均匀网格、常系数（ρ、cₚ、k 为标量）问题；显式格式在小网格下步数较多。这些限制不影响作业要求，但可作为后续扩展方向（自适应步长、隐式格式、非均匀/变系数、MPI 并行）。

## 2. 依赖与环境

```bash
python --version    # Python 3.9+ 即可（开发验证环境：3.13）
```

无第三方依赖。可视化推荐安装 [ParaView](https://www.paraview.org/)，直接打开输出的 `.vtk` 文件。

## 3. 如何运行

```bash
# 单个算例
python heat_solver.py --config examples/1d_dirichlet.json

# 安静模式 / 覆盖输出目录 / 只输出 VTK
python heat_solver.py -c examples/2d_gaussian.json -q -o ./my_results --formats vtk

# 一键跑全部示例
python run_all_examples.py

# 单元测试
python -m unittest discover -s tests -v

# 网格收敛性验证（与解析解对比）
python verify_convergence.py
```

也可在 Python 中直接调用：

```python
from src import load_config, run
result = run(load_config("examples/1d_dirichlet.json"))
print(result.field.stats())  # (T_min, T_max, T_mean)
```

## 4. 输入格式（JSON）

完整字段如下，`domain.y`、`grid.ny` 仅二维需要；输出目录为相对路径时，相对**配置文件所在目录**解析：

```json
{
  "case_name": "2d_gaussian_mixed_bc",
  "dimension": 2,
  "domain": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
  "grid": {"nx": 61, "ny": 61},
  "material": {"rho": 1.0, "cp": 1.0, "k": 1.0},
  "time": {
    "t_end": 0.02,
    "dt": null,
    "safety": 0.9,
    "strict_stability": false,
    "output_interval": 100,
    "max_steps": 1000000
  },
  "initial_condition": {
    "type": "expression",
    "expression": "exp(-50*((x-0.5)*(x-0.5)+(y-0.5)*(y-0.5)))"
  },
  "boundary_conditions": {
    "x_left":   {"type": "dirichlet", "value": 0.0},
    "x_right":  {"type": "dirichlet", "value": 0.0},
    "y_bottom": {"type": "neumann", "gradient": 0.0},
    "y_top":    {"type": "neumann", "flux": 0.0}
  },
  "output": {
    "directory": "results/2d_gaussian",
    "prefix": "T",
    "formats": ["vtk", "csv"],
    "write_initial": true,
    "write_final": true
  }
}
```

字段说明：

| 字段 | 含义 |
| --- | --- |
| `dimension` | 1 或 2 |
| `domain.x/y` | 坐标区间 `[min, max]` |
| `grid.nx/ny` | 节点数，至少 3；周期方向不包含重复的终点 |
| `material` | 密度 ρ、恒压热容 cₚ、导热系数 k；ρ、cₚ > 0，k ≥ 0 |
| `time.t_end` | 终止时刻（> 0） |
| `time.dt` | 时间步；`null` 表示按稳定性自动选取 |
| `time.safety` | 自动步长安全系数，默认 0.9 |
| `time.strict_stability` | `true` 时 dt 超限直接报错，默认自动收紧 |
| `time.output_interval` | 每隔多少步输出一次场快照 |
| `time.max_steps` | 步数上限保护，默认 1000000 |
| `initial_condition` | `{"type":"expression","expression":"..."}`、`{"type":"constant","value":...}`，也可直接写数字或表达式字符串 |
| `boundary_conditions` | 一维需 `x_left/x_right`；二维还需 `y_bottom/y_top` |
| `output.formats` | `vtk`、`csv` 可任选其一或两者 |
| `output.write_initial/write_final` | 是否输出初始/最终时刻，默认 true |

边界条件写法：

- 固定温度：`{"type": "dirichlet", "value": 0.0}`，`value` 可含 `x, y, t`，例如 `"1 + 0.5*sin(2*pi*t/0.01)"`
- 给定法向梯度：`{"type": "neumann", "gradient": 0.0}`，含义是 `∂T/∂n`
- 给定向外热流：`{"type": "neumann", "flux": 0.0}`，含义是 `q_n = -k·∂T/∂n`，内部自动换算为梯度
- 周期：`{"type": "periodic"}`，同一方向两端必须同时设置

## 5. 输出格式

每次输出生成：

- `T_step000000.vtk`：legacy ASCII VTK `STRUCTURED_POINTS`，可直接拖进 ParaView；1D 文件 `DIMENSIONS nx 1 1`，2D 为 `DIMENSIONS nx ny 1`
- `T_step000000.csv`：一维列 `i,x,T`；二维列 `i,j,x,y,T`
- `history.csv`：每次输出的 `step,time,T_min,T_max,T_mean`
- `summary.json`：算例名、网格、α、实际 dt、步数、dt 上限、输出步与警告信息

ParaView 打开方式：File → Open → 选择 `*.vtk` → Apply；多帧可用打开时的文件组（勾选多个 step 文件）播放时间演化。

## 6. 算例与验证结果

| 配置文件 | 覆盖内容 | 步数 |
| --- | --- | --- |
| `examples/1d_dirichlet.json` | 一维正弦叠加初值、两端 Dirichlet | 1112 |
| `examples/1d_neumann.json` | 一维高斯初值、两端零热流 Neumann | 1112 |
| `examples/2d_gaussian.json` | 二维高斯、Dirichlet + Neumann 混合边界 | 320 |
| `examples/2d_periodic.json` | 二维周期边界、波模衰减 | 103 |
| `examples/2d_time_dependent_bc.json` | 二维随时间变化的 Dirichlet 边界 | 72 |

`python -m unittest discover -s tests -v`：**8 项测试全部通过**，包括稳态线性解、正弦衰减解析解、1D/2D 零通量守恒、周期波模衰减、稳定性保护、配置校验、VTK 格式。

`python verify_convergence.py` 的一维网格收敛结果（t = 0.01，与解析解比较）：

| nx | 最大误差 | 收敛阶 |
| --- | --- | --- |
| 21 | 3.081170e-04 | — |
| 41 | 7.671411e-05 | 2.01 |
| 81 | 1.937338e-05 | 1.99 |
| 161 | 4.882777e-06 | 1.99 |

空间二阶精度得到验证。

## 7. 提交为 GitHub 仓库

```bash
git init
git add .
git commit -m "Implement 1D/2D heat equation solver with VTK output"
git branch -M main
git remote add origin <你的仓库地址>
git push -u origin main
```

仓库至少包含本 README、源码、示例配置、测试。`examples/results/` 为示例运行产物，已加入 `.gitignore`，无需提交。

## 8. 其它版本

- `heat_solver_single.py`：把 5 个模块合并成的单文件版本，接口与 `heat_solver.py` 完全一致
  （`python heat_solver_single.py -c examples/1d_dirichlet.json`），便于只拷一个文件运行。
- `mindes_version/`：**MInDes（MInDesOSv2）版**。MInDes 是中南大学开发的相场/微观组织智能设计软件（C++），
  自带温度求解器，因此该版本不改求解器，而是把本作业的物理问题写成 MInDes 的 `.mindes` 输入文件：
  1D/2D、Dirichlet（`FIXED` + `Temperature.Fix.boundary`）、绝热 Neumann（`ADIABATIC`）、周期（`PERIODIC`），
  输出 ParaView 可读的 `.vts`；另附可选 C++ 头文件补丁支持解析型初始温度场、`check_vts.py` 校验脚本。
  详细参数对照、运行方法与校验见 [`mindes_version/README.md`](mindes_version/README.md)。
