@echo off
cd /d "D:\KimiData\kimi\tasks\2026-10-09\20-25-28-8c596874\sca_repo\experiments\01_member_a_baselines\a_e3_cdpa_or_adabn"
set MPLCONFIGDIR=D:\KimiData\kimi\tasks\2026-10-09\20-25-28-8c596874\sca_repo\experiments\01_member_a_baselines\a_e3_cdpa_or_adabn\.mplconfig
set PY=D:\KimiData\kimi\tasks\2026-10-09\20-25-28-8c596874\venv_exp\Scripts\python.exe
echo [%DATE% %TIME%] start desync50 >> logs\center_queue.log
%PY% scripts\train_cdpa_center.py --shift desync50 --seed 42 --center --oracle-class-labels --out-root results_center --models-root D:\KimiData\kimi\tasks\2026-10-09\20-25-28-8c596874\sca_repo\outputs\models\a_e3_center > logs\center_desync50_s42.log 2>&1
echo [%DATE% %TIME%] done desync50 exit=%ERRORLEVEL% >> logs\center_queue.log
echo [%DATE% %TIME%] start desync100 >> logs\center_queue.log
%PY% scripts\train_cdpa_center.py --shift desync100 --seed 42 --center --oracle-class-labels --out-root results_center --models-root D:\KimiData\kimi\tasks\2026-10-09\20-25-28-8c596874\sca_repo\outputs\models\a_e3_center > logs\center_desync100_s42.log 2>&1
echo [%DATE% %TIME%] done desync100 exit=%ERRORLEVEL% >> logs\center_queue.log
echo DONE > logs\CENTER_DONE.txt
