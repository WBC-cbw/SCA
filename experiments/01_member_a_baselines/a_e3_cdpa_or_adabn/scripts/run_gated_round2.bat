@echo off
setlocal
set PY=D:\KimiData\kimi\tasks\2026-10-09\20-25-28-8c596874\venv_exp\Scripts\python.exe
cd /d D:\KimiData\kimi\tasks\2026-10-09\20-25-28-8c596874\sca_repo\experiments\01_member_a_baselines\a_e3_cdpa_or_adabn\scripts
rem --- 结束仍在跑的 pilot1 d100，释放 GPU（只杀训练进程）---
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like '*train_cdpa_gated*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
timeout /t 20 /nobreak >nul
rem --- 上界对照：oracle 真标签 + 平移增广（去 oracle 前的天花板）---
%PY% train_cdpa_gated.py --shift desync50 --seed 42 --epochs 75 --oracle --tag oracle > logs\gated_d50_oracle.log 2>&1
rem --- 改进门控：小平移 ±10 双视图一致（信息保持变换）---
%PY% train_cdpa_gated.py --shift desync50 --seed 42 --epochs 75 --gate-shift 10 --tau-gate 0.3 --tag gsh10t30 > logs\gated_d50_gsh10t30.log 2>&1
echo done > logs\GATED_ROUND2_DONE.txt
