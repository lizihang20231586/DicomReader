# 团队成员 / 师弟专用：从 GitHub 一键拉取最新代码并自动同步环境
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.Encoding]::UTF8

$here = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $here

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "未检测到 Git，请先安装 Git for Windows (https://git-scm.com/download/win)。"
}

if (-not (Test-Path (Join-Path $here ".git"))) {
    throw "当前目录不是通过 git clone 下载的仓库，请先按 README_使用说明.md 使用 git clone 获取项目。"
}

$oldReqHash = if (Test-Path "requirements.txt") { (Get-FileHash "requirements.txt" -Algorithm SHA256).Hash } else { "" }

$dirty = git status --porcelain --untracked-files=no
$stashed = $false
if ($dirty) {
    Write-Host "检测到本地有临时代码改动，正在自动暂存保护..." -ForegroundColor Yellow
    git stash push -m "auto-stash-before-pull-$(Get-Date -Format 'yyyyMMddHHmmss')" | Out-Null
    $stashed = $true
}

Write-Host "正在从 GitHub 拉取最新版本的 DicomReader..." -ForegroundColor Cyan
git pull --ff-only
if ($LASTEXITCODE -ne 0) {
    throw "拉取失败，请检查网络连接（不会影响您本地的 config.json 和任何测量记录）。"
}

if ($stashed) {
    Write-Host "说明：您之前的本地代码改动已安全保存在 git stash 中。" -ForegroundColor Gray
}

$venvPy = Join-Path $here ".venv\Scripts\python.exe"
$newReqHash = if (Test-Path "requirements.txt") { (Get-FileHash "requirements.txt" -Algorithm SHA256).Hash } else { "" }

if (-not (Test-Path $venvPy)) {
    Write-Host "首次拉取，正在自动配置 Python 运行环境..." -ForegroundColor Cyan
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $here "bootstrap.ps1")
} elseif ($oldReqHash -ne $newReqHash) {
    Write-Host "检测到依赖清单更新，正在自动升级 Python 依赖包..." -ForegroundColor Cyan
    & $venvPy -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
    if ($LASTEXITCODE -ne 0) {
        & $venvPy -m pip install -r requirements.txt
    }
}

Write-Host ""
Write-Host "======================================================" -ForegroundColor Green
Write-Host "  ✓ DicomReader 已更新至最新版本！" -ForegroundColor Green
Write-Host "  您的本地影像路径配置 (config.json) 与历史测量数据均完好保留。" -ForegroundColor Green
Write-Host "  关闭已打开的旧窗口后，双击「启动阅片器.bat」即可使用新功能！" -ForegroundColor Green
Write-Host "======================================================" -ForegroundColor Green
