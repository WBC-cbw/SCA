@echo off
cd /d "D:\KimiData\kimi\tasks\2026-10-09\20-25-28-8c596874\sca_repo\experiments\01_member_a_baselines\a_e3_cdpa_or_adabn\scripts"
set PY="D:\KimiData\kimi\tasks\2026-10-09\20-25-28-8c596874\venv_exp\Scripts\python.exe"
set MPLCONFIGDIR=D:\KimiData\kimi\tasks\2026-10-09\20-25-28-8c596874\sca_repo\experiments\01_member_a_baselines\a_e3_cdpa_or_adabn\scripts\.mplconfig
if not exist logs mkdir logs
del /q logs\GATED_PILOT_DONE.txt 2>nul
D:/KimiData/kimi/tasks/2026-10-09/20-25-28-8c596874/venv_exp/Scripts/python.exe train_cdpa_gated.py --shift desync50 --seed 42 --epochs 75 > logs\gated_d50_s42.log 2>&1
D:/KimiData/kimi/tasks/2026-10-09/20-25-28-8c596874/venv_exp/Scripts/python.exe train_cdpa_gated.py --shift desync100 --seed 42 --epochs 75 > logs\gated_d100_s42.log 2>&1
echo done > logs\GATED_PILOT_DONE.txt
