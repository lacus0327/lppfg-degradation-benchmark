@echo off
rem run_all.bat -- one-shot driver: regression test -> perception calibration -> all coordination experiments
rem Every step is resumable: running this file again only executes what is still missing.
setlocal
cd /d %~dp0
set PY=python
where %PY% >nul 2>nul || (echo [ERROR] python not found in PATH & pause & exit /b 1)

echo [1/4] regression test: specimen fidelity + inert observation layer
pushd coop
%PY% regression_test.py
if errorlevel 1 (echo [ERROR] regression test failed - do not trust the results & popd & pause & exit /b 1)
popd

echo [3/4] coordination experiments: parts A, B, B2, C
pushd coop
%PY% run_all.py --workers %NUMBER_OF_PROCESSORS%
if errorlevel 1 (echo [ERROR] run_all.py failed - see results\run_log.txt & popd & pause & exit /b 1)
popd

echo [4/4] done. Open results\SUMMARY.md
pause
