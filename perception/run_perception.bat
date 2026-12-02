@echo off
rem run_perception.bat -- perception degradation calibration with the tillage-robot paper weights.
rem EDIT the three paths below if the pack or the paper folder was moved (keep them ASCII-only).
rem Requirements: pip install ultralytics opencv-python pyyaml torch pillow
setlocal
cd /d %~dp0
set P2=%~dp0..\..\agricultural auxiliary farming
set DATA=%P2%\raw_cwfid
set W1=%P2%\recognition_exp\runs\segment\runs\cwfid-improved\weights\best.pt
set W2=%P2%\recognition_exp\runs\segment\runs\cwfid-baseline\weights\best.pt
if not exist "%W1%" (echo [SKIP] weights not found: %W1% & exit /b 0)
python calibrate_degradation.py --weights "%W1%" --tag improved --weights "%W2%" --tag baseline --data "%DATA%" --imgsz 416 --device cpu
