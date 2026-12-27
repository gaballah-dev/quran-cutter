@echo off
title Quran Cutter
if not exist "%~dp0files\install.ps1" (
  echo Please extract the whole ZIP file first, then run Install.bat again.
  pause
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0files\install.ps1"
