# OpenSim Plot Editor

一个基于 PyQt6 + Matplotlib 的 OpenSim 数据可视化与轻量编辑工具，主要用于查看和处理 `.mot` / `.sto` 文件（支持多标签页绘图、分组对比、列重命名/删除、时间裁剪、归一化、另存为等操作）。

## 项目功能简介

- 加载 OpenSim 文件：支持 `.mot` 和 `.sto`
- 多标签页绘图：可在不同 Tab 中保留不同勾选状态
- 分组对比：将多个文件分组后按列求平均，并可显示标准差带（SD band）
- 数据编辑：
  - 列重命名（普通替换/正则）
  - 批量删除列（支持通配符）
  - 时间区间裁剪（可对齐到 0）
  - 点数归一化与反归一化
- 文件导出：`Save As...` 另存为新的 `.mot` / `.sto` 文件
- 操作撤销/重做（Undo / Redo）

## Conda 环境配置

建议使用 Python 3.10+。

```bash
conda create -n osim-plot python=3.11 -y
conda activate osim-plot
```

## 安装依赖库

本项目使用到的第三方库：

- `numpy`
- `pandas`
- `matplotlib`
- `PyQt6`

安装方式（推荐）：

```bash
conda install -c conda-forge numpy pandas matplotlib -y
pip install PyQt6
```

## 运行方式

在项目根目录执行：

```bash
python osim_plot.py
```

程序启动后可通过左侧文件树加载和管理数据，右侧标签页显示曲线图。项目中的 `icon.png` 会作为窗口图标自动加载。
