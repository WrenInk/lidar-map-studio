# nav2-map-editor

面向 ROS 2 / Nav2（尤其是由 3D 点云导出的 `.yaml` + `.pgm` 占据栅格地图）的轻量级桌面像素微调工具。

## 核心特点

- **严格 ROS 2 / Nav2 三值无损编辑**：所有绘制工具均采用零抗锯齿整数像素操作；保存时自动备份原图（`.bak`），严格写出标准 8-bit 二进制 `P5` PGM（默认 `0 / 205 / 254`）及完整原始 YAML 参数（`resolution / origin / negate / occupied_thresh / free_thresh`），并自动执行落盘回读校验。
- **全左置图标化极简界面**：
  - **绘制工具**：画笔 (`B`，按住 `Shift` 拖拽拉直线)、矩形填充 (`R`)、区域填充 (`G`)
  - **栅格颜色**：黑（不可通行 `1`）、灰（未探索 `2`）、白（可通行 `3`），画笔粗细滑条自动同步当前颜色
  - **测距尺 (`M`)**：左键拖拽测量两点真实距离（米 / 像素），松开保留读数，`Esc` 清除
  - **三态互斥显示模式**（按当前模式动态显示对应参数，互不叠加干扰）：
    1. **纯栅格视图**：无额外叠加
    2. **膨胀半径预览 (`I`)**：按机器人半径 `R`（红）与膨胀半径 `I`（黄）实时预览 Nav2 净空（仅需填数值，无需导入机器人模型）
    3. **3D 点云参考 (`P`，严格只读)**：自动关联同目录同名 `.pcd`（绝不修改点云文件），支持垂直双滑块高度切层条（中段可整体上下平移）、垂直透明度条及像素级 `Z` 高度悬停显示
- **便捷交互与安全防护**：
  - **按住对比原图**（顶部眼睛按钮或长按 `V` 键）：按住瞬间看原图，松开恢复当前修改
  - **拖放打开**：直接将 `.yaml` / `.pgm` / `.png` / `.pcd` 拖入窗口即可加载
  - **未保存提醒**：关闭窗口或切换地图前自动弹窗提示保存 / 不保存 / 取消

## 目录结构

```text
nav2-map-editor/
├── map_optimizer/
│   ├── app.py           # CLI 与 GUI 入口
│   ├── map_model.py     # ROS 2 PGM/YAML 读写、三值编解码、只读 PCD 解析投影
│   ├── canvas.py        # 像素级画布、工具绘制与预览渲染
│   ├── main_window.py   # 全左置图标化主窗口
│   ├── pcd_controls.py  # 垂直高度切层条与垂直透明度条
│   └── icons.py         # 矢量图标绘制
├── tests/
│   └── test_map_optimizer.py
├── pyproject.toml
├── requirements.txt
├── run.sh
├── README.md
└── ROADMAP.md
```

## 安装与启动

### 方式一：直接运行

```bash
git clone https://github.com/WrenInk/nav2-map-editor.git
cd nav2-map-editor
./run.sh /path/to/map.yaml
```

### 方式二：安装为命令行工具 (`pip`)

```bash
pip install git+https://github.com/WrenInk/nav2-map-editor.git
# 或克隆后本地安装
pip install .

# 安装后可在任意目录直接启动
nav2-map-editor /path/to/map.yaml
```

## 常用快捷键

| 按键 | 功能 |
| --- | --- |
| `B` / `R` / `G` / `M` | 画笔 / 矩形 / 区域填充 / 测距尺 |
| `Shift + 左键拖拽` | 画笔模式下直接拉笔直像素线 |
| `1` / `2` / `3` | 黑色(不可通行) / 灰色(未探索) / 白色(可通行) |
| `[` / `]` | 减小 / 增大画笔粗细 |
| `I` / `P` | 切换膨胀预览 / 3D 点云参考 |
| 长按 `V` | 按住对比原图，松开恢复当前 |
| `Ctrl+Z` / `Ctrl+Y` / `Ctrl+S` | 撤销 / 重做 / 保存 |
| 滚轮 / 右键·中键·空格拖动 / `F` | 缩放 / 平移画布 / 适应窗口 |

## 运行测试

```bash
python3 -m unittest discover -s tests -v
```
