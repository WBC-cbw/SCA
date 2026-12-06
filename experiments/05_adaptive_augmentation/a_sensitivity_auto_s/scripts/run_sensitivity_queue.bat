@echo off
setlocal
set PYTHONUNBUFFERED=1
set PY=D:\KimiData\kimi\tasks\2026-10-09\20-25-28-8c596874\venv_exp\Scripts\python.exe
set TRAIN=D:\KimiData\kimi\tasks\2026-10-09\20-25-28-8c596874\sca_repo\experiments\01_member_a_baselines\a_e3_cdpa_or_adabn\scripts\train_cdpa.py
set OUT=D:\KimiData\kimi\tasks\2026-10-09\20-25-28-8c596874\sca_repo\experiments\05_adaptive_augmentation\a_sensitivity_auto_s\results
set MODELS=D:\KimiData\kimi\tasks\2026-10-09\20-25-28-8c596874\sca_repo\outputs\models\05_adaptive
cd /d "%~dp0."

echo [queue] START cdpa_desync50_s42_augS200 %DATE% %TIME% >> ..\logs\queue.log
if exist "..\results\cdpa_desync50_s42_augS200\predictions_attack.npy" (echo [queue] SKIP cdpa_desync50_s42_augS200 already done >> ..\logs\queue.log) else (
  "%PY%" "%TRAIN%" --shift desync50 --seed 42 --epochs 75 --shift-aug-max 200 --shift-aug-warmup 15 --shift-aug-frac 1.0 --shift-aug-mode zero --tag augS200 --out-root "%OUT%" --models-root "%MODELS%" >> ..\logs\cdpa_desync50_s42_augS200.log 2>&1
  echo [queue] END cdpa_desync50_s42_augS200 exit=%ERRORLEVEL% %DATE% %TIME% >> ..\logs\queue.log
)
echo [queue] START cdpa_desync50_s43_augS200 %DATE% %TIME% >> ..\logs\queue.log
if exist "..\results\cdpa_desync50_s43_augS200\predictions_attack.npy" (echo [queue] SKIP cdpa_desync50_s43_augS200 already done >> ..\logs\queue.log) else (
  "%PY%" "%TRAIN%" --shift desync50 --seed 43 --epochs 75 --shift-aug-max 200 --shift-aug-warmup 15 --shift-aug-frac 1.0 --shift-aug-mode zero --tag augS200 --out-root "%OUT%" --models-root "%MODELS%" >> ..\logs\cdpa_desync50_s43_augS200.log 2>&1
  echo [queue] END cdpa_desync50_s43_augS200 exit=%ERRORLEVEL% %DATE% %TIME% >> ..\logs\queue.log
)
echo [queue] START cdpa_desync50_s44_augS200 %DATE% %TIME% >> ..\logs\queue.log
if exist "..\results\cdpa_desync50_s44_augS200\predictions_attack.npy" (echo [queue] SKIP cdpa_desync50_s44_augS200 already done >> ..\logs\queue.log) else (
  "%PY%" "%TRAIN%" --shift desync50 --seed 44 --epochs 75 --shift-aug-max 200 --shift-aug-warmup 15 --shift-aug-frac 1.0 --shift-aug-mode zero --tag augS200 --out-root "%OUT%" --models-root "%MODELS%" >> ..\logs\cdpa_desync50_s44_augS200.log 2>&1
  echo [queue] END cdpa_desync50_s44_augS200 exit=%ERRORLEVEL% %DATE% %TIME% >> ..\logs\queue.log
)
echo [queue] START cdpa_desync100_s42_augS200 %DATE% %TIME% >> ..\logs\queue.log
if exist "..\results\cdpa_desync100_s42_augS200\predictions_attack.npy" (echo [queue] SKIP cdpa_desync100_s42_augS200 already done >> ..\logs\queue.log) else (
  "%PY%" "%TRAIN%" --shift desync100 --seed 42 --epochs 75 --shift-aug-max 200 --shift-aug-warmup 15 --shift-aug-frac 1.0 --shift-aug-mode zero --tag augS200 --out-root "%OUT%" --models-root "%MODELS%" >> ..\logs\cdpa_desync100_s42_augS200.log 2>&1
  echo [queue] END cdpa_desync100_s42_augS200 exit=%ERRORLEVEL% %DATE% %TIME% >> ..\logs\queue.log
)
echo [queue] START cdpa_desync100_s43_augS200 %DATE% %TIME% >> ..\logs\queue.log
if exist "..\results\cdpa_desync100_s43_augS200\predictions_attack.npy" (echo [queue] SKIP cdpa_desync100_s43_augS200 already done >> ..\logs\queue.log) else (
  "%PY%" "%TRAIN%" --shift desync100 --seed 43 --epochs 75 --shift-aug-max 200 --shift-aug-warmup 15 --shift-aug-frac 1.0 --shift-aug-mode zero --tag augS200 --out-root "%OUT%" --models-root "%MODELS%" >> ..\logs\cdpa_desync100_s43_augS200.log 2>&1
  echo [queue] END cdpa_desync100_s43_augS200 exit=%ERRORLEVEL% %DATE% %TIME% >> ..\logs\queue.log
)
echo [queue] START cdpa_desync100_s44_augS200 %DATE% %TIME% >> ..\logs\queue.log
if exist "..\results\cdpa_desync100_s44_augS200\predictions_attack.npy" (echo [queue] SKIP cdpa_desync100_s44_augS200 already done >> ..\logs\queue.log) else (
  "%PY%" "%TRAIN%" --shift desync100 --seed 44 --epochs 75 --shift-aug-max 200 --shift-aug-warmup 15 --shift-aug-frac 1.0 --shift-aug-mode zero --tag augS200 --out-root "%OUT%" --models-root "%MODELS%" >> ..\logs\cdpa_desync100_s44_augS200.log 2>&1
  echo [queue] END cdpa_desync100_s44_augS200 exit=%ERRORLEVEL% %DATE% %TIME% >> ..\logs\queue.log
)
echo [queue] ALL DONE %DATE% %TIME% > ..\logs\SENS_QUEUE_DONE.txt