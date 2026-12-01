# DicomReader AI Agent 自动化配置与接入指南

> 本文档面向 AI Agent（Claude Code、Antigravity、Cursor、Windsurf、ZCode、Codex CLI 等）。  
> 当用户将 DicomReader 分发包交给你部署时，**请严格按以下清单顺序执行**，仅在必要路径确认时询问用户，其余步骤全部自动完成并验证通过。

---

## 0. 安全与隐私原则（必须遵守）

1. **原始 DICOM 源目录（`data_root`）严格只读**：任何脚本、命令、工具不得向 DICOM 源目录写入、重命名或修改任何文件。
2. **禁止外传患者数据**：所有索引缓存、导出文件、测量结果、截图均保存在用户指定的本地目录中。
3. **不要使用旧版系统 Python 2.x**：始终使用本目录创建的 `.venv\Scripts\python.exe`。

---

## 1. 第一步：向用户确认路径偏好（建议一次问清）

在运行部署脚本或生成 `config.json` 之前，向用户确认以下 3 项（若用户未指定其他位置，使用本目录下的 `workspace_data\` 默认目录即可）：

1. **DICOM 影像根目录（`data_root`）**：存放各患者/检查 DICOM 文件夹的路径（例如 `E:\Lumbar_MRI_DICOM`）。
2. **测量与导出保存目录**：
   - `measurement_root`：勾画与 Excel 总表保存位置（默认 `<PACKAGE_DIR>\workspace_data\measurements`）。
   - `export_root`：NRRD / NPY / PNG 导出位置（默认 `<PACKAGE_DIR>\workspace_data\exports`）。
   - `legacy_measurement_root`（可选）：如无历史 3D Slicer 勾画目录可留空或省略。
3. **是否需要额外集成**：
   - 是否在桌面创建快捷方式（`重吸收阅片器.lnk`）？
   - 是否将 DicomReader 的 **MCP Server** 接入当前使用的 AI 客户端 / IDE？

---

## 2. 第二步：自动化环境部署

在当前项目根目录 `<PACKAGE_DIR>` 下执行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\bootstrap.ps1
```

该脚本会自动完成：
- 搜索本机 `Python 3.10+`（依次尝试 `py -3.12`/`3.11`/`3.10`/`-3`/`python`/`python3`）；
- 创建虚拟环境 `.venv`；
- 按 `requirements.txt` 安装全部依赖（`pydicom`, `numpy`, `SimpleITK`, `PySide6`, `pillow`, `pylibjpeg*`, `python-gdcm`, `openpyxl`, `mcp>=2.0`）；
- 若同级无 `..\图像` 目录且尚无 `config.json`，自动初始化 `workspace_data\` 与初始 `config.json`；
- 校验 `pydicom, numpy, SimpleITK, PySide6, PIL, openpyxl, mcp` 全部可导入。

> **注意事项**：`spine_reader/config.py` 会按以下优先级解析 `dhv_logic`（选序与缓存规则模块 `dicom_catalog.py`）：
> 1. 环境变量 `DHV_LOGIC`
> 2. `config.json` 中的 `dhv_logic`
> 3. 同级 `..\Slicer-DiscHerniationVolume_20260905\DiscHerniationVolume\Logic`（若存在）
> 4. 本包内置 `<PACKAGE_DIR>\dhv_logic`（分发包中已自带 `dicom_catalog.py`）

---

## 3. 第三步：写入或更新 `config.json`

在 `<PACKAGE_DIR>\config.json` 写入 UTF-8（无 BOM）JSON，示例：

```json
{
  "data_root": "E:\\Lumbar_MRI_DICOM",
  "export_root": "E:\\DicomReader_Workspace\\exports",
  "measurement_root": "E:\\DicomReader_Workspace\\measurements",
  "dhv_logic": "<PACKAGE_DIR>\\dhv_logic"
}
```

可用环境变量覆盖任意同名大写键：`DATA_ROOT`、`EXPORT_ROOT`、`MEASUREMENT_ROOT`、`LEGACY_MEASUREMENT_ROOT`、`DHV_LOGIC`、`DHV_CACHE_DIR`（索引缓存默认在 `%USERPROFILE%\DiscHerniationVolume\cache`）。

如用户在桌面需要快捷方式，执行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\make_shortcut.ps1
```

---

## 4. 第四步：运行全链路离线自检（必跑）

在告知用户“配置完成”前，务必用 `.venv\Scripts\python.exe` 运行以下 4 个零外部依赖测试，全部退出码为 `0` 方可交付：

```powershell
.\.venv\Scripts\python.exe tests\test_smoke_portable.py
.\.venv\Scripts\python.exe tests\test_measurements.py
.\.venv\Scripts\python.exe tests\test_gui_offscreen.py
.\.venv\Scripts\python.exe tests\test_prior_evidence_offscreen.py
```

若用户已提供真实 DICOM 根目录，可先做一次索引缓存（或直接让用户在 GUI 内自动索引）：

```powershell
.\.venv\Scripts\python.exe cli.py index "<用户的data_root>"
```

---

## 5. 第五步（可选）：接入 MCP Server，让 AI 代理操作阅片器

本软件内置基于 `stdio` 的 MCP Server（`mcp_server/server.py`），以及桌面窗口实时控制端口（默认 `127.0.0.1:18765`，状态文件位于 `outputs/gui_remote.json`）。

### MCP 客户端配置示例

将以下 JSON 加入用户的 MCP 配置文件（如 `.zcode/config.json`、`.mcp.json`、`claude_desktop_config.json`、Cursor `.cursor/mcp.json` 或 Antigravity MCP 设置），注意把 `<PACKAGE_DIR>` 替换为实际绝对路径（Windows 路径反斜杠转义为 `\\`）：

```json
{
  "mcpServers": {
    "dicom-reader": {
      "command": "<PACKAGE_DIR>\\.venv\\Scripts\\python.exe",
      "args": ["<PACKAGE_DIR>\\mcp_server\\server.py"]
    }
  }
}
```

> 说明：ZCode 使用 `"mcp": { "servers": { "dicom-reader": { "type": "stdio", "command": "...", "args": [...], "timeoutMs": 120000 } } }`；其余主流 MCP 客户端一般使用 `"mcpServers"`。

### 可用 MCP 工具列表（11 个）

| 工具名 | 功能 |
|---|---|
| `catalog_index` | 构建或刷新患者-检查-序列缓存索引 |
| `catalog_list` | 列出/筛选患者、检查日期与各相位首选序列（T2/T2压脂/T1/增强+C） |
| `exam_series` | 列出某次检查下的全部 DICOM 序列及几何/评分详情 |
| `series_info` | 读取序列几何（`t` / `g` / 像素间距）、朝向、元数据与损坏统计 |
| `series_render` | 渲染指定切片为 PNG 预览 |
| `series_export` | 按几何校验导出 NRRD（规则网格）或 NPY + 逐层 `geometry.json`（斜轴位）+ PNG + CSV |
| `exam_export_best` | 一键导出检查的首选矢状位与轴位序列 |
| `find_series` | 根据 `SeriesInstanceUID` 前缀反查序列路径 |
| `repair_check` | 只读扫描损坏的 8-bit 错标文件 |
| `volume_recompute` | 校验并复算已保存突出物分割的物理体积 |
| `gui_control` | 实时控制已打开的桌面 GUI 窗口（跳转患者/检查、切序列、切相位、换布局、翻层、点选联动定位、调窗、截图） |

### CLI 与实时 GUI 操控命令参考

```powershell
# 查看/搜索患者、检查与导出
.\.venv\Scripts\python.exe cli.py list "<data_root>" --limit 20
.\.venv\Scripts\python.exe cli.py info "<series_dir>"
.\.venv\Scripts\python.exe cli.py export "<series_dir>" --prefix sagittal

# 当桌面 GUI 已启动时，直接通过本地端口实时操控并查看状态
.\.venv\Scripts\python.exe cli.py gui status
.\.venv\Scripts\python.exe cli.py gui open-exam --query "患者名或检查文件夹"
.\.venv\Scripts\python.exe cli.py gui switch-phase --phase ce      # 可选 t2 / t2_fs / t1 / ce
.\.venv\Scripts\python.exe cli.py gui goto-slice --role sagittal --slice-number 6
.\.venv\Scripts\python.exe cli.py gui set-layout --mode three        # single / horizontal / vertical / three
.\.venv\Scripts\python.exe cli.py gui screenshot --out outputs\snap.png
```

### 外部 AI 标注服务（MONAI Label，可选）

若用户需要用 MONAI Label 等外部分割服务产出预标注来扩充训练集，**先读
[MONAI_Label_服务器部署.md](MONAI_Label_服务器部署.md)**，里面记录了服务器端部署结果、
三个必踩的坑（PyTorch 的 CUDA 版本对齐、PATH 缺失导致 exit 127、SAM2 拉取外网权重致启动失败）、
实例迁移后的恢复步骤与训练时的患者级防泄漏约束。

外部标签回流到阅片器有两条路径，核心逻辑同为 `spine_reader/monailabel_import.py`：
- **图形界面（推荐给无命令行基础的医生）**：工具栏 **`导入 AI 预标注…`** → 选标签文件夹 → 看预览表 → 点导入；
- **命令行（批量/自动化）**：`python scripts/import_monailabel_labels.py --labels-dir <标签目录> --dry-run`。

回流产物只写入独立 AI 缓存库，不触碰 `data_root`，也不会覆盖医生勾画；
训练集准入仍以医生「记入结果表」定稿为唯一真相源。

---

## 6. 交付给用户的话术模板

完成第 2～5 步并通过全部自检后，向用户汇报：
1. `.venv` 环境与所有依赖已就绪；
2. 当前配置的 `data_root`（影像目录）与 `measurement_root`（测量保存目录）；
3. 双击 `启动阅片器.bat`（或桌面 `重吸收阅片器` 快捷方式）即可使用，日常可参考 `README_使用说明.md`；
4. 如已接入 MCP，告知用户可直接用自然语言让你查患者、切换切片或导出数据；
5. 若项目通过 GitHub 克隆部署，告知用户后续每当上游发布更新时，双击根目录下的 **`一键获取更新.bat`**（或由你运行 `git pull --ff-only`）即可秒级更新，本地 `config.json` 与测量结果不会受影响。
