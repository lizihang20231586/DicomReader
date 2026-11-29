# 一键部署 DicomReader 环境（Windows，需 Python 3.10+）
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.Encoding]::UTF8

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$venv = Join-Path $here ".venv"

function Find-Python310Plus {
    $candidates = @(
        @("py", "-3.12"),
        @("py", "-3.11"),
        @("py", "-3.10"),
        @("py", "-3"),
        @("python"),
        @("python3")
    )
    foreach ($cand in $candidates) {
        $exe = $cand[0]
        $prefix = if ($cand.Count -gt 1) { $cand[1..($cand.Count - 1)] } else { @() }
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) {
            continue
        }
        try {
            $ver = & $exe @prefix -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
            if ($ver -match '^(\d+)\.(\d+)$') {
                $maj = [int]$matches[1]; $min = [int]$matches[2]
                if ($maj -gt 3 -or ($maj -eq 3 -and $min -ge 10)) {
                    return @{ Exe = $exe; Args = $prefix; Version = $ver }
                }
            }
        } catch {
            continue
        }
    }
    throw "未检测到 Python 3.10+，请先安装 Python 3.11（https://www.python.org/downloads/，勾选 Add to PATH）。"
}

if (-not (Test-Path (Join-Path $venv "Scripts\python.exe"))) {
    $py = Find-Python310Plus
    Write-Host "使用 $($py.Exe) $($py.Args -join ' ') (Python $($py.Version)) 创建虚拟环境 .venv..."
    & $py.Exe @($py.Args) -m venv $venv
}

$venvPy = Join-Path $venv "Scripts\python.exe"
$req = Join-Path $here "requirements.txt"

Write-Host "正在安装依赖（优先使用清华镜像源）..."
& $venvPy -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r $req
if ($LASTEXITCODE -ne 0) {
    Write-Host "镜像源安装失败，回退到官方 PyPI 源重试..."
    & $venvPy -m pip install -r $req
    if ($LASTEXITCODE -ne 0) {
        throw "依赖安装失败，请检查网络或代理设置。"
    }
}

# 若当前为独立分发目录且尚未创建 config.json，自动初始化工作目录与 config.json
$siblingImageDir = Join-Path (Split-Path -Parent $here) "图像"
$cfgFile = Join-Path $here "config.json"
if (-not (Test-Path $siblingImageDir) -and -not (Test-Path $cfgFile)) {
    $dataBase = Join-Path $here "workspace_data"
    $dicomsDir = Join-Path $dataBase "dicoms"
    $exportsDir = Join-Path $dataBase "exports"
    $measDir = Join-Path $dataBase "measurements"
    New-Item -ItemType Directory -Force -Path $dicomsDir, $exportsDir, $measDir | Out-Null
    $cfg = [ordered]@{
        data_root = $dicomsDir
        export_root = $exportsDir
        measurement_root = $measDir
        dhv_logic = (Join-Path $here "dhv_logic")
    } | ConvertTo-Json -Depth 3
    [System.IO.File]::WriteAllText($cfgFile, $cfg + "`n", (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "已生成默认配置文件: $cfgFile"
}

Write-Host "正在校验核心组件导入..."
& $venvPy -c "import pydicom, numpy, SimpleITK, PySide6, PIL, openpyxl, mcp; print('CORE_OK')"
if ($LASTEXITCODE -ne 0) {
    throw "核心依赖校验失败。"
}

Write-Host ""
Write-Host "========================================"
Write-Host "环境部署完成！"
Write-Host "1. 双击「启动阅片器.bat」即可打开图形界面"
Write-Host "2. 或运行 make_shortcut.ps1 创建桌面快捷方式"
Write-Host "3. 若需接入 AI Agent，请按 AGENT_配置指南.md 配置 MCP"
Write-Host "========================================"
