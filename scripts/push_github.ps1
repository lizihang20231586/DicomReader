# 作者专用：一键提交代码更新并推送到 GitHub
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.Encoding]::UTF8

$here = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $here

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "未检测到 Git，请先安装 Git for Windows (https://git-scm.com/download/win)。"
}
git config core.quotepath false

# 若同级存在最新的 Slicer DHV dicom_catalog.py，自动同步并脱敏注释后写入 dhv_logic/
$siblingCatalog = Join-Path (Split-Path -Parent $here) "Slicer-DiscHerniationVolume_20260905\DiscHerniationVolume\Logic\dicom_catalog.py"
$bundledDir = Join-Path $here "dhv_logic"
$bundledCatalog = Join-Path $bundledDir "dicom_catalog.py"
if (Test-Path $siblingCatalog) {
    New-Item -ItemType Directory -Force -Path $bundledDir | Out-Null
    $pyExe = Join-Path $here ".venv\Scripts\python.exe"
    if (Test-Path $pyExe) {
        & $pyExe (Join-Path $here "scripts\sync_bundled_catalog.py") $siblingCatalog $bundledCatalog
    }
}

# 检查是否已绑定远程 GitHub 仓库
$remoteUrl = ""
try {
    $remoteUrl = (git remote get-url origin 2>$null).Trim()
} catch {
    $remoteUrl = ""
}

if (-not $remoteUrl) {
    Write-Host "======================================================" -ForegroundColor Cyan
    Write-Host "  首次连接 GitHub 仓库配置向导" -ForegroundColor Cyan
    Write-Host "======================================================" -ForegroundColor Cyan
    Write-Host "1. 请在浏览器登录 GitHub (lizihang20231586@gmail.com)"
    Write-Host "2. 打开 https://github.com/new 新建一个空仓库（例如命名为 DicomReader，不要勾选 Add a README）"
    Write-Host "3. 复制网页上显示的 HTTPS 地址（形如 https://github.com/你的用户名/DicomReader.git）"
    Write-Host ""
    $inputUrl = (Read-Host "请粘贴 GitHub 仓库地址后按回车").Trim()
    if (-not $inputUrl) {
        Write-Host "未输入仓库地址，已取消推送。" -ForegroundColor Yellow
        exit 0
    }
    git remote add origin $inputUrl
    $remoteUrl = $inputUrl
    Write-Host "已绑定远程仓库：$remoteUrl" -ForegroundColor Green
}

Write-Host "当前绑定 GitHub 仓库：$remoteUrl" -ForegroundColor Cyan

git add -A

# 安全红线检查：绝不允许 config.json 或任何医学数据文件进入暂存区
$staged = git diff --cached --name-only
$forbidden = $staged | Where-Object { $_ -match '(^config\.json$|\.dcm$|\.dicom$|\.nrrd$|\.nii(\.gz)?$|\.npy$|\.xlsx$|\.csv$|^outputs/|^workspace_data/|^Dataset501_)' }
if ($forbidden) {
    git reset
    throw "隐私保护拦截：检测到敏感配置文件或数据文件即将被提交 ($($forbidden -join ', '))，已自动中止！"
}

if ($staged) {
    Write-Host ""
    Write-Host "本次待上传的文件变更：" -ForegroundColor Yellow
    git status -s
    Write-Host ""
    $defaultMsg = "更新 DicomReader ($(Get-Date -Format 'yyyy-MM-dd HH:mm'))"
    $msg = (Read-Host "请输入简短更新说明（直接回车默认使用「$defaultMsg」）").Trim()
    if (-not $msg) {
        $msg = $defaultMsg
    }
    git commit -m $msg
} else {
    Write-Host "工作区没有新的代码改动，准备推送已有提交..." -ForegroundColor Gray
}

Write-Host ""
Write-Host "正在推送到 GitHub (main 分支)..." -ForegroundColor Cyan
Write-Host "提示：若是首次推送，Windows 会自动弹出 GitHub 浏览器授权窗口，点击 Authorize 即可！" -ForegroundColor Gray
git branch -M main
git push -u origin main
if ($LASTEXITCODE -ne 0) {
    throw "推送未完成，请检查网络连接或浏览器中的 GitHub 登录授权。"
}

Write-Host ""
Write-Host "======================================================" -ForegroundColor Green
Write-Host "  ✓ 已成功上传更新到 GitHub！" -ForegroundColor Green
Write-Host "  现在告诉师弟们双击他们电脑上的「一键获取更新.bat」即可同步最新版。" -ForegroundColor Green
Write-Host "======================================================" -ForegroundColor Green
