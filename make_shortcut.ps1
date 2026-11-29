# 创建桌面快捷方式：重吸收阅片器.lnk（自动识别当前安装目录）
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8

$proj = Split-Path -Parent $MyInvocation.MyCommand.Path
$desktop = [Environment]::GetFolderPath('Desktop')
$lnk = Join-Path $desktop '重吸收阅片器.lnk'

$shell = New-Object -ComObject WScript.Shell
$sc = $shell.CreateShortcut($lnk)
$sc.TargetPath = Join-Path $proj '.venv\Scripts\pythonw.exe'
$sc.Arguments = '"' + (Join-Path $proj 'app\main.py') + '"'
$sc.WorkingDirectory = $proj
$sc.IconLocation = (Join-Path $proj '阅片器.ico') + ',0'
$sc.Description = '重吸收阅片器 DicomReader'
$sc.Save()
Write-Output ('已创建桌面快捷方式: ' + $lnk)

# 回读校验
$check = $shell.CreateShortcut($lnk)
Write-Output ('目标: ' + $check.TargetPath)
Write-Output ('参数: ' + $check.Arguments)
Write-Output ('图标: ' + $check.IconLocation)
