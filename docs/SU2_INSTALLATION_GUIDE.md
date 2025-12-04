# SU2 CFD 安装和使用指南

## 1. 安装SU2

### macOS (使用Homebrew)

```bash
# 安装Homebrew（如果没有）
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# 安装SU2
brew install su2

# 验证安装
SU2_CFD --help
```

### macOS (使用Conda)

```bash
# 创建新环境
conda create -n cfd python=3.10
conda activate cfd

# 通过conda-forge安装
conda install -c conda-forge su2
```

### macOS/Linux (从源码编译)

```bash
# 安装依赖
brew install cmake openmpi  # macOS
# sudo apt install cmake openmpi-bin libopenmpi-dev  # Ubuntu

# 下载源码
git clone https://github.com/su2code/SU2.git
cd SU2

# 编译
./meson.py build -Dwith-mpi=enabled --prefix=/usr/local
./ninja -C build install

# 设置环境变量
export SU2_RUN=/usr/local/bin
export PATH=$PATH:$SU2_RUN
```

### Windows

1. 从 https://su2code.github.io/download.html 下载预编译版本
2. 解压到 `C:\SU2`
3. 添加到系统PATH

---

## 2. 准备飞机网格文件

CFD计算需要飞机的计算网格。有几种获取方式：

### 方式A：使用开源网格（推荐新手）

SU2官方提供了一些测试网格：
- ONERA M6 机翼
- NACA 0012 翼型
- DLR-F6 飞机

```bash
# 下载SU2测试案例
git clone https://github.com/su2code/TestCases.git
```

### 方式B：自己生成网格

使用开源网格生成工具：
- **Gmsh**: https://gmsh.info/ (推荐)
- **SALOME**: https://www.salome-platform.org/
- **OpenFOAM snappyHexMesh**

### 方式C：从CAD模型生成

1. 在CAD软件中建立飞机模型 (SolidWorks, CATIA, FreeCAD)
2. 导出为 STL 或 STEP 格式
3. 使用Gmsh生成体网格

---

## 3. SU2网格文件格式

SU2使用 `.su2` 格式的网格文件，基本结构如下：

```
NDIME= 3
NPOIN= 10000
0.0 0.0 0.0
0.1 0.0 0.0
...
NELEM= 50000
5 0 1 2 3 4
5 1 2 3 4 5
...
NMARK= 2
MARKER_TAG= WING
MARKER_ELEMS= 1000
3 0 1 2
...
MARKER_TAG= FARFIELD
MARKER_ELEMS= 500
...
```

---

## 4. 运行CFD计算

### 4.1 配置文件

创建 `config.cfg`:

```ini
% ------------- 求解器设置 ------------%
SOLVER= EULER
MATH_PROBLEM= DIRECT

% ------------- 流场条件 ------------%
MACH_NUMBER= 0.3
AOA= 5.0
SIDESLIP_ANGLE= 0.0
FREESTREAM_PRESSURE= 101325.0
FREESTREAM_TEMPERATURE= 288.15

% ------------- 参考值 ------------%
REF_ORIGIN_MOMENT_X= 0.25
REF_ORIGIN_MOMENT_Y= 0.0
REF_ORIGIN_MOMENT_Z= 0.0
REF_LENGTH= 1.0
REF_AREA= 1.0

% ------------- 边界条件 ------------%
MARKER_EULER= ( WING )
MARKER_FAR= ( FARFIELD )
MARKER_PLOTTING= ( WING )
MARKER_MONITORING= ( WING )

% ------------- 数值方法 ------------%
NUM_METHOD_GRAD= GREEN_GAUSS
CFL_NUMBER= 10.0
ITER= 5000

% ------------- 输出 ------------%
MESH_FILENAME= mesh.su2
OUTPUT_FILES= (RESTART, PARAVIEW)
CONV_FILENAME= history
SCREEN_OUTPUT= (INNER_ITER, RMS_DENSITY, LIFT, DRAG, MOMENT_Z)
```

### 4.2 运行求解器

```bash
# 单进程运行
SU2_CFD config.cfg

# 并行运行（4核）
mpirun -n 4 SU2_CFD config.cfg
```

### 4.3 查看结果

运行后会生成：
- `history.csv`: 收敛历史和气动系数
- `flow.vtu`: 流场可视化文件（可用ParaView查看）

---

## 5. 与本项目集成

安装SU2后，修改项目代码：

```python
# demo_cfd_workflow.py

# 修改第2步，启用真实CFD
data_manager = step2_run_cfd_calculations(
    conditions,
    use_real_cfd=True  # 改为True
)
```

确保指定正确的网格文件路径：

```python
runner = SU2Runner(
    su2_path="SU2_CFD",           # SU2可执行文件路径
    mesh_file="path/to/mesh.su2", # 网格文件路径
    work_dir="cfd_runs",          # 工作目录
    num_processes=4               # 并行进程数
)
```

---

## 6. 典型CFD计算时间

| 网格规模 | 单个工况时间 | 182个工况总时间 |
|---------|------------|---------------|
| 10万网格 | 5-10分钟 | 15-30小时 |
| 50万网格 | 30-60分钟 | 4-8天 |
| 100万网格 | 2-4小时 | 2-4周 |

**建议**：先用粗网格测试流程，确认无误后再用细网格计算。

---

## 7. 替代方案

如果不想安装SU2，还有其他选择：

### 7.1 使用预计算数据

从文献或数据库获取气动数据：
- UIUC Airfoil Data Site
- NASA风洞试验数据

### 7.2 使用其他CFD软件

- **OpenFOAM** (开源，功能更强但更复杂)
- **XFLR5** (翼型/机翼分析，图形界面，适合入门)
- **AVL** (涡格法，快速但精度较低)

### 7.3 使用在线CFD服务

- SimScale (云端CFD)
- Onshape + SimScale

