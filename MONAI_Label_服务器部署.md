# MONAI Label 标注服务部署与运维说明

> 本文记录 MONAI Label 在 Linux 计算服务器上的部署结果、踩过的坑与运维命令。
> **本文件会进入公开仓库，严禁写入服务器地址、端口映射、用户名、Token 或任何患者信息。**
> 路径一律用 `~` 表示，连接方式各人自行配置。

---

## 0. 它在整条链路里的位置（先搞清楚再动手）

MONAI Label **不替代 Spinodyne**。Spinodyne 是已经训好、专门针对腰椎间盘突出的推理服务，输出到节段级并带 DHI 定量指标；MONAI Label 是**标注加速器**，解决「从零到几百例标注」的冷启动问题。

```
服务器                                     本机阅片器
┌──────────────────────────┐             ┌────────────────────────┐
│ Spinodyne   （已有，不动）│             │  MeasurementStore      │
│ MONAI Label （本文部署）  │── 预标注 ──▶│  ← 医生修订 + 定稿     │
└──────────────────────────┘             └───────────┬────────────┘
                                                     │
              nnU-Net 训练集 ◀── spine_reader/training_dataset.py
```

**单一真相源不变**：训练集准入门槛写死在 `training_dataset.py` 的
`resolve_active_positive_refs()` —— 只有 `kind="positive"` 且 `status="measured"`
且体积大于 0 的**医生定稿**才会被收录。MONAI Label 产出的只是预标注，没有任何旁路。

回流到阅片器的方式见 [README_使用说明.md](README_使用说明.md) 第四章第 5 节
（界面按钮「导入 AI 预标注…」）或 `scripts/import_monailabel_labels.py`（批量场景）。

---

## 1. 部署结果

| 项 | 值 |
|---|---|
| 安装位置 | `~/monailabel/`（app、脚本、日志）与 `~/miniforge3/envs/monailabel/`（约 12 GB） |
| MONAI Label | 0.8.8 |
| MONAI | 1.6.2 |
| PyTorch | **2.11.0+cu128**（务必与驱动匹配，见第 3 节坑 1） |
| 监听 | `127.0.0.1` 固定端口，**只监听本地**，与 Spinodyne 一致，需经 SSH 隧道访问 |
| 模型配置 | `deepedit_ldh`，单类标签 `{"herniation": 1, "background": 0}` |

`/info/` 返回的四个模型（标签均为单类）：

- `deepedit_ldh` —— 交互式（点前景/背景点）
- `deepedit_ldh_seg` —— 全自动分割
- `Histogram+GraphCut`、`GMM+GraphCut` —— 涂鸦分割

**关键约束：环境完全独立**。新建了名为 `monailabel` 的 conda 环境，
全程未触碰 Spinodyne 的 conda 环境、代码目录与端口。

---

## 2. 日常运维命令

与 Spinodyne 的 `service.sh` 同款用法：

```bash
bash ~/monailabel/service.sh start      # 启动
bash ~/monailabel/service.sh stop       # 停止
bash ~/monailabel/service.sh restart    # 重启
bash ~/monailabel/service.sh status     # 查看状态
```

日志在 `~/monailabel/logs/server.log`，PID 文件 `~/monailabel/logs/server.pid`。

可用环境变量覆盖：`MONAILABEL_PORT`、`MONAILABEL_APP`、`MONAILABEL_STUDIES`、
`MONAILABEL_MODELS`、`MONAILABEL_ENV`。

---

## 3. 部署时踩的三个坑（重装或迁移后大概率会再遇到）

### 坑 1：PyTorch 的 CUDA 版本必须和驱动对齐

`pip install torch` 默认装最新版，其编译的 CUDA 版本可能**高于驱动支持的上限**，
结果 `torch.cuda.is_available()` 返回 `False`，只能跑 CPU，3D 分割慢到不可用。

**排查**：
```bash
nvidia-smi --query-gpu=driver_version --format=csv,noheader
~/miniforge3/envs/monailabel/bin/python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

**修法**：别自己猜版本，直接对齐 Spinodyne 环境里**已验证可用**的组合：
```bash
~/miniforge3/envs/spinodyne/bin/python -c "import torch; print(torch.__version__)"
# 然后按该版本从官方 cu 索引安装，例如：
~/miniforge3/envs/monailabel/bin/pip install \
    --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 torchvision
```
脚本 `~/monailabel/fix_torch.sh` 已固化这一步。

### 坑 2：退出码 127 —— PATH 里必须有环境的 bin 目录

用绝对路径调用 `~/miniforge3/envs/monailabel/bin/monailabel` 启动时，
MONAI Label 内部会以**裸命令**调用 `uvicorn`，此时 PATH 中没有该环境的 bin，
进程立刻以 **exit 127（command not found）静默退出，stderr 为空**，极难排查。

**修法**（`service.sh` 已固化，与 Spinodyne 的写法一致）：
```bash
PATH="$ENV_DIR/bin:$PATH" nohup "$BIN" start_server ...
```

### 坑 3：SAM2 会在启动时拉取外网权重，直接导致启动失败

radiology app 默认 `sam2=true`，初始化时从 huggingface 下载权重；
服务器无外网时报 `URLError: [Errno 101] Network is unreachable`，
随后 `Application startup failed. Exiting.`。

SAM2 对 DeepEdit / DeepGrow / Segmentation 并非必需。

**修法**（`service.sh` 已固化）：
```bash
--conf sam2 false
```

---

## 4. 实例迁移后怎么办

安装位置与 Spinodyne 在**同一个卷**（用户家目录），所以判断标准很简单：

> **迁移后 Spinodyne 还在，MONAI Label 就还在。**

迁移后需要做的：

1. **手动启动服务**。服务器上没有 systemd 服务也没有 crontab，
   Spinodyne 与 MONAI Label 都是脚本手动拉起的后台进程（PPID=1），
   **重启或迁移后不会自动恢复**，需要各自执行一次 `service.sh start`。
2. **复核 CUDA 是否仍然可用**。换物理机后 GPU 型号或驱动版本可能变化，
   若 `torch.cuda.is_available()` 变成 `False`，按第 3 节坑 1 重装对应 cu 版本的 torch。
3. **确认端口未被占用**。`service.sh` 启动前会自检端口，被占用会直接报错退出。

---

## 5. 当前状态与待办

部署已完成并通过冒烟验证（`/info/` 正常返回、服务可干净启停），但**尚不可用于实际标注**：

- [ ] **模型是空的**。默认关闭了预训练权重下载 —— 上游权重是腹部 CT 的 25 类器官，
      跨模态跨部位迁移到腰椎 MRI 无价值。现在推理只会输出噪声。
- [ ] **需要第一批标注数据**才能训出可用模型，之后 DeepEdit 的交互式标注才开始提速。
- [ ] **主动学习策略目前只有 `random` / `first` / `last`**。
      按模型不确定性挑样本的 `epistemic` 策略需要在配置中额外开启，有数据后再说。
- [ ] **`target_spacing` / `spatial_size` 仍是上游默认值**（各向同性 1mm、128³）。
      腰椎矢状 T2 层厚通常 3–4mm、层内 0.5–0.9mm，各向异性明显，
      拿到真实数据后需按实际几何调参。

### 训练时的一个硬性注意事项

本项目的 `training_dataset.py` 实现了**患者级 K-Fold 防泄漏**
（`_build_patient_folds`：同一患者的基线与所有随访强制锁定在同一折）。
MONAI Label 自带的随机划分会直接破坏这一保证，导致验证指标虚高。

> **训练必须使用本项目导出的 `splits_final.json`，不要让 MONAI Label 自行划分数据。**

---

## 6. 安全边界

- MONAI Label 的 study 目录必须是**独立目录**，绝不可指向 `data_root`
  —— 它会在 study 目录写入 `labels/` 与 `datastore_v2.json`，
  这会破坏「原始 DICOM 源目录严格只读」的红线。
- 送入标注服务的影像必须是**匿名 NIfTI**（项目已有 `write_nii_ascii_safe` 与匿名导出流程）。
- 服务只监听 `127.0.0.1`，经 SSH 隧道访问，不对公网开放端口。
- 回流产物落在独立 AI 缓存库，与医生测量目录、Excel 总表物理隔离。
