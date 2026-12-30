# MInDes 版热传导方程求解器（作业的 MInDes 可运行版本）

本目录把热传导方程作业（`ρcₚ ∂T/∂t = k∇²T`，1D/2D、多种边界条件、VTK 输出）改写成
**MInDesOSv2**（中南大学开发的相场/微观组织智能设计软件）可以直接读取的 `.mindes` 输入文件。

- 仓库：`https://github.com/Microstructure-Intelligent-Design/MInDesOSv2`（C++/OpenMP，GPL-3.0）
- 程序名：`MInDes_EXE`（Windows 下为 `MInDes_EXE.exe`）
- 用法：`MInDes_EXE.exe <输入文件.mindes>`（不带参数时可以交互输入路径）

> 原来的 Python 版本（`heat_solver.py`）自己实现了显式有限差分求解器；
> MInDes 自带 `TemperatureSolver`，**不需要重写求解器**，只需要把物理问题“翻译”成 MInDes 的输入文件。
> 目录里的 4 个 `.mindes` 文件用**原版（未修改的）MInDes 就能直接运行**；另附 1 个可选 C++ 小补丁，
> 用于解析型（sin/高斯）初始温度场。

---

## 1. 目录结构

```
mindes_version/
├── README.md                      本文件
├── inputs/                        MInDes 输入文件（直接给 MInDes_EXE.exe 运行）
│   ├── heat_1d_dirichlet.mindes            1D，两端 Dirichlet（T=0），初始 T=1        [原版可用]
│   ├── heat_1d_mixed.mindes                1D，左 Dirichlet(T=1) + 右绝热，初始 T=0   [原版可用]
│   ├── heat_2d_mixed.mindes                2D，x Dirichlet(T=0) + y 绝热，初始 T=1    [原版可用]
│   ├── heat_2d_periodic_hotspot.mindes     2D，全周期边界 + 椭球热点初始场           [原版可用]
│   ├── heat_1d_sine_analytic.mindes        1D，Dirichlet + T(x,0)=sin(πx) 解析初值    [需补丁]
│   └── heat_2d_gaussian_analytic.mindes    2D，绝热 + 高斯解析初值                   [需补丁]
├── cpp_patch/                     可选 C++ 补丁（解析初始温度场）
│   ├── AnalyticTemperature.h               新增头文件（只有头文件，无需改工程文件）
│   └── SimPreprocess.h                     修改后的 modules/SimPreprocess.h（整文件覆盖）
└── check_vts.py                   读取 MInDes 输出的 .vts 并统计/对比解析解
```

---

## 2. 物理量与方程在 MInDes 中的对应关系

MInDes 的温度求解器（`solvers/Solver_Temperature.cpp`）求解：

```
dT/dt = ∇·(D ∇T) + Source ,   D = D_temp(node)
```

当 `D` 为常数、`Source = 0` 时即 `∂T/∂t = D ∇²T`，对应 `α = k/(ρcₚ)`。取 `ρ=1, cₚ=1, k=1`
则 `α = D = 1.0`。

| Python 版 JSON 字段 | 含义 | MInDes `.mindes` 键 | 说明 |
|---|---|---|---|
| `dimension: 1` | 1D | `Solver.Mesh.Nx = 101`、`Ny = 1`、`Nz = 1` | MInDes 用 `Ny=1, Nz=1` 表示 1D |
| `dimension: 2` | 2D | `Nx = 51`、`Ny = 51`、`Nz = 1` | `Nz=1` 即 2D |
| `grid.nx`, `domain.x` | 网格 | `Solver.Mesh.dr = 0.01`，`Nx = (x_max-x_min)/dr + 1` | 计算域固定为 `[0, (N-1)·dr]`，取 `dr=1/N` 使节点恰好覆盖 `[0,1]` |
| `material.rho/cp/k` | 材料 | `ModelsManager.Temp.Dtemp = (1.0)` | 直接给 `α = k/(ρcₚ)`；`equation = 1` 为标准温度方程 |
| `boundary: dirichlet` | 第一类边界 | `BoundaryCondition.x_down = 0`（FIXED） + `Temperature.Fix.boundary = [(0,0.0),(1,0.0)]` | 边界编号：0=x下,1=x上,2=y下,3=y上,4=z下,5=z上；每步更新后强制把边界节点 T 设回给定值 |
| `boundary: neumann`（0 通量/绝热） | 第二类边界 | `BoundaryCondition.x_down = 2`（ADIABATIC） | MInDes 的 ADIABATIC 用镜像 ghost 节点实现 `∂T/∂n = 0`，与 Python 版零通量处理完全一致 |
| `boundary: periodic` | 周期边界 | `BoundaryCondition.x_down = 1`（PERIODIC） | 左右/上下成对设置 |
| `initial_condition: 常数` | 初始场 | `Preprocess.Microstructure.matrix = {[(0),(medium),()],[()],[(T0)]}` | 第三段 `[(T0)]` 即初始温度 |
| 空间局部初值 | 初始场 | `Preprocess.Microstructure.geometry_layer_*`（`.T`） | 用几何区域给局部温度（如椭球热点），见 `heat_2d_periodic_hotspot.mindes` |
| 解析初值 `f(x,y)` | 初始场 | `Preprocess.AnalyticT.*` | 需安装 `cpp_patch` 补丁 |
| `time.t_end = n·dt` | 终止时间 | `Solver.Loop.end_step = n`、`Solver.PCT.TimeInterval.dt = dt` | MInDes 从 `begin_step+1` 循环到 `end_step`，共 `end_step` 步，因此 `t_end = end_step × dt` |
| `time.output_interval` | 输出间隔 | `Solver.Loop.vts_output_step`、`screen_output_step` | `step0` 与最后一步总会输出 |
| `output.formats: vtk` | VTK 输出 | `Postprocess.PCT.VTS.temperature = true` | 输出 XML 格式`.vts`（StructuredGrid），ParaView 可直接打开 |

### 稳定性（显式格式）

MInDes 的温度方程是显式欧拉 + 5 点差分，与 Python 版相同，稳定性条件：

```
1D:  α·dt / dr²      ≤ 1/2      →  dt ≤ 0.5·dr²/α
2D:  α·dt·(1/dx²+1/dy²) ≤ 1/2   →  dt ≤ 0.25·dr²/α  (dx=dy)
```

输入文件里统一取 `safety = 0.9`：

| 算例 | dr | dt | 稳定上限 |
|---|---|---|---|
| 1D (dr=0.01) | 0.01 | 4.5e-5 | 5.0e-5 |
| 1D (dr=0.02) | 0.02 | 1.8e-4 | 2.0e-4 |
| 2D (dr=0.02) | 0.02 | 9.0e-5 | 1.0e-4 |

---

## 3. 如何运行

1. 准备 MInDes 可执行程序 `MInDes_EXE.exe`：
   - 如果已有编译好的版本，直接在它的目录下运行；
   - 自行编译（Windows）：用 Visual Studio 打开 `MInDesOSv2/MInDesOSv2.sln`，选 `x64 | Release` 生成；
     或安装 CMake 后执行：
     ```bash
     cmake -S MInDesOSv2 -B build -DCMAKE_BUILD_TYPE=Release
     cmake --build build --config Release
     ```
     （仓库的 `lib/` 已自带 FFTW 静态库，无需额外装依赖。）
2. 运行（命令行，路径按实际修改）：
   ```bash
   MInDes_EXE.exe inputs\heat_1d_dirichlet.mindes
   ```
   也可以在 MInDes 目录下不带参数运行，按提示输入 `.mindes` 文件路径（会写入 `path.in` 记住上次输入）。
3. 输出位置：MInDes 在**输入文件所在目录**下新建与输入文件同名的文件夹，例如
   `inputs/heat_1d_dirichlet/`，里面包含：
   - `log.txt`：日志（每 `screen_output_step` 步打印最大温度增量等）
   - `scalar_variables_step000000.vts`、`scalar_variables_step000250.vts` ...：标量场（含 `temperature` DataArray）
   - `vec3_variables_step*.vts`：矢量场（本算例没有开启，内容为空）
4. 用 ParaView 打开 `.vts`：`File → Open`，选择 `scalar_variables_stepXXXXXX.vts`，点 Apply，
   Coloring 选 `temperature`（1D 时可切到 `Plot Over Line` 或 `Line Chart View`）。

> 注意：MInDes 输出的是 XML 格式的 `.vts`（StructuredGrid），不是旧版 `.vtk`；
> Python 版的 `T_stepXXXXXX.vtk` 仍是 legacy VTK，两者都能在 ParaView 里显示。

---

## 4. 各输入文件说明与校验参考

| 文件 | 维度 | 边界条件 | 初始条件 | 网格 / 步长 / 步数 | 理论校验 |
|---|---|---|---|---|---|
| `heat_1d_dirichlet.mindes` | 1D | 两端 Dirichlet `T=0` | 均匀 `T=1` | 101 点，dr=0.01，dt=4.5e-5，1111 步（t=0.049995） | 解析级数 `T(x,t)=Σ 4/(nπ)·sin(nπx)·exp(-n²π²t)`（n 奇数）；t=0.049995 时中点 T≈0.7723，中心线呈余弦状衰减 |
| `heat_1d_mixed.mindes` | 1D | 左 Dirichlet `T=1`，右绝热 `∂T/∂x=0` | 均匀 `T=0` | 51 点，dr=0.02，dt=1.8e-4，5000 步（t=0.9） | 稳态为均匀 `T=1`；首模态衰减因子 `exp(-π²t/4)≈0.108`，t=0.9 时中点约 0.90、平均约 0.91 |
| `heat_2d_mixed.mindes` | 2D | x 两端 Dirichlet `T=0`，y 两端绝热 | 均匀 `T=1` | 51×51，dr=0.02，dt=9e-5，222 步（t=0.01998） | 与 y 无关，同 1D 级数 `Σ 4/(nπ)·sin(nπx)·exp(-n²π²t)`；t=0.01998 时中点 T≈0.975 |
| `heat_2d_periodic_hotspot.mindes` | 2D | x、y 全部周期 | 背景 0，椭球（格点中心 (25,25)，半径 8 格）内 `T=1` | 51×51，dr=0.02，dt=9e-5，222 步 | 周期边界下**面积平均值守恒**（VTS 的平均值不随时间变化，初始为 197/2601≈0.07574） |
| `heat_1d_sine_analytic.mindes` | 1D | 两端 Dirichlet `T=0` | `T(x,0)=sin(πx)`（补丁） | 101 点，dr=0.01，dt=4.5e-5，1111 步 | 精确解 `T=exp(-π²t)·sin(πx)`，t=0.049995 时中点 0.61053 |
| `heat_2d_gaussian_analytic.mindes` | 2D | 四周绝热 | 高斯 `exp(-((x-0.5)²+(y-0.5)²)/(2·0.12²))`（补丁） | 51×51，dr=0.02，dt=9e-5，222 步 | 绝热边界下积分守恒；峰高随时间下降、宽度展宽 |

### 用 `check_vts.py` 自动检查

```bash
# 查看每个输出步的温度 min/max/mean
python check_vts.py inputs/heat_1d_dirichlet

# 和解析解对比（解析解表达式里可用 x, y, t, sin, cos, exp, pi, sqrt 等）
python check_vts.py inputs/heat_1d_sine_analytic --dt 4.5e-5 --dr 0.01 \
    --exact "exp(-pi**2*t)*sin(pi*x)"
```

脚本只依赖 Python 标准库；每行输出 `step, time, min, max, mean[, max|err|, rms(err)]`。

---

## 5. MInDes 版与原 Python 版的差异（注意事项）

1. **网格坐标**：MInDes 节点坐标为 `x = i·dr`，`i = 0..N-1`，即计算域 `[0, (N-1)·dr]`。
   取 `dr = 1/N`（例如 `N=101, dr=0.01`）时节点落在 `[0, 1]` 上，与 Python 版一致。
   几何区域（`geometry_layer_*.ellipsoid/polyhedron`）用的是**格点索引坐标**，不是物理坐标 `i·dr`。
2. **零通量 Neumann**：MInDes 只内置 `ADIABATIC`（`∂T/∂n=0`）。非零通量 `q = -k∂T/∂n`
   无法在输入文件里表达，需要改 C++（在 `boundary_condition_temp` 之后给边界节点加减梯度对应的温度修正）。
3. **Dirichlet 边界的实现**：MInDes 的 `FIXED` 边界在差分里按“自身镜像”（零梯度）取 ghost，
   但每个时间步结束后 `BoundaryCondition(node)` 会把边界节点强制改写为给定值；
   对内部相邻节点而言等价于标准 Dirichlet 处理，与 Python 版结果一致（差一个时间步的边界更新先后，O(dt) 量级）。
4. **拼写注意**：z 负方向边界的键名在 MInDes 源码里是 `z_dowm`（不是 `z_down`），
   输入文件中必须写 `Solver.Mesh.BoundaryCondition.z_dowm`，否则该键会被忽略而保持默认值。详见
   `modules/input/MeshStructure.h`。
5. **时间步长**：MInDes 不会根据稳定性条件自动调整 dt，也不会在最后一步截断到 `t_end`；
   需要像本目录输入文件那样自己按 `dt ≤ safety·dr²/(α·d)` 选好 dt，并用 `end_step` 控制总步数。
6. **输出**：MInDes 输出 `.vts`（XML）与日志，不含 CSV；需要 CSV 时可用 `check_vts.py` 读 `.vts` 再导出。
7. **`geometry_layer` 的温度是分段常数**：形状由椭球/多面体/圆柱定义，
   适合做局部热点初值，但做不了平滑解析初值（如 `sin(πx)`、高斯）——这时用第 6 节的补丁。

---

## 6. 可选 C++ 补丁：解析初始温度场

原版 MInDes 的初始温度只能通过 `Preprocess.Microstructure.matrix`（全场常数）或
`geometry_layer_*.T`（几何区域常数）设置，无法直接写 `T(x,y,0)=sin(πx)` 或高斯函数。
`cpp_patch/` 增加了一个只有头文件的小模块，补上这一能力（不改求解器内核）。

### 安装（3 步）

假设 MInDes 源码根目录是 `<MInDesOSv2>/`（即包含 `MInDes_EXE.cpp`、`modules/`、`solvers/` 的那一层）：

1. 复制 `cpp_patch/AnalyticTemperature.h` 到 `<MInDesOSv2>/modules/sim_preprocess/AnalyticTemperature.h`
2. 用 `cpp_patch/SimPreprocess.h` 覆盖 `<MInDesOSv2>/modules/SimPreprocess.h`
   （相对原版只多了两行：`#include "sim_preprocess/AnalyticTemperature.h"` 和
   `pf::analytic_temperature::exec_pre(phaseMesh);`）
3. 重新编译 MInDes（Visual Studio 打开 `MInDesOSv2.sln`，`x64 | Release`，生成；或 CMake 同上）。
   头文件不需要加入 `.vcxproj` 文件列表，MSVC 会通过 `#include` 自动编译。

> 不装补丁也不影响前 4 个输入文件，它们直接用原版即可运行。

### 补丁提供的输入键

| 键 | 含义 | 默认值 |
|---|---|---|
| `Preprocess.AnalyticT.type` | 0=不启用；1=均匀；2=1D 正弦；3=1D 高斯；4=2D 高斯；5=2D 模态 | 0 |
| `Preprocess.AnalyticT.offset` | 常数偏置 | 0.0 |
| `Preprocess.AnalyticT.amplitude` | 振幅 | 1.0 |
| `Preprocess.AnalyticT.kx`, `.ky` | 波数（物理坐标，1/长度） | 0.0 |
| `Preprocess.AnalyticT.x0`, `.y0` | 高斯中心（物理坐标） | 0.0 |
| `Preprocess.AnalyticT.sigma` | 高斯宽度（物理坐标） | 1.0 |

对应公式（`x = i·dr, y = j·dr`）：

```
type 1: T = offset
type 2: T = offset + amplitude * sin(kx*x)
type 3: T = offset + amplitude * exp(-(x-x0)^2 / (2*sigma^2))
type 4: T = offset + amplitude * exp(-((x-x0)^2 + (y-y0)^2) / (2*sigma^2))
type 5: T = offset + amplitude * sin(kx*x) * cos(ky*y)
```

该函数在 `sim_preprocess::exec_pre` 的最后调用，会覆盖整个网格的初始 T（包括几何层设置的温度），
因此使用 `Preprocess.AnalyticT.*` 时不需要再写 `geometry_layer`。

### 使用补丁的算例

- `inputs/heat_1d_sine_analytic.mindes`：`type=2, kx=π, amplitude=1` → `T(x,0)=sin(πx)`，
  两端 Dirichlet 0，精确解 `exp(-π²t)·sin(πx)`。编译补丁后可直接与解析解定量核对：
  ```bash
  MInDes_EXE.exe inputs\heat_1d_sine_analytic.mindes
  python check_vts.py inputs/heat_1d_sine_analytic --dt 4.5e-5 --dr 0.01 \
      --exact "exp(-pi**2*t)*sin(pi*x)"
  ```
- `inputs/heat_2d_gaussian_analytic.mindes`：`type=4, x0=y0=0.5, sigma=0.12`，四周绝热。

---

## 7. 与课程作业要求的对应

| 作业要求 | MInDes 版对应 |
|---|---|
| 1D 与 2D | `heat_1d_*`（Nx>1, Ny=Nz=1）与 `heat_2d_*`（Nx,Ny>1, Nz=1） |
| 任意初始条件 | 常数（`matrix`）、局部几何（`geometry_layer_*.T`）、解析函数（补丁 `Preprocess.AnalyticT.*`） |
| 至少两种边界条件 | Dirichlet（`FIXED` + `Temperature.Fix.boundary`）、绝热 Neumann（`ADIABATIC`）、周期（`PERIODIC`） |
| 模块化结构 | 复用 MInDes 的输入模块 / 结构初始化 / 数据管理 / 计算内核（`TemperatureSolver`）/ 输出模块；补丁仅新增一个预处理模块 `analytic_temperature`，通过 `create_a_new_module` 挂接 |
| VTK 输出 | `Postprocess.PCT.VTS.temperature = true` → `scalar_variables_step*.vts`，ParaView 可视化 |
| GitHub + README | 本目录随仓库提交，README 含运行步骤、参数映射与校验方法 |
