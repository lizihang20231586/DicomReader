@echo off
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0bootstrap.ps1"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [错误] 部署未完成，请将上方报错信息发送给您的 AI 助手协助排查。
    pause
    exit /b %ERRORLEVEL%
)
echo.
pause
