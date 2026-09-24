@echo off
REM ====================================================================
REM  PromptForge - resume training
REM
REM  Double-click this any time you turn the laptop on.
REM  It picks up from the last saved checkpoint automatically.
REM  Safe to run even if training is already finished or never started.
REM ====================================================================

cd /d "%~dp0"

echo.
echo  ===============================================
echo   PromptForge - resuming model training
echo  ===============================================
echo.

if not exist "checkpoints" (
  echo   No checkpoint found - starting from the beginning.
) else (
  echo   Checkpoint found - continuing from where it stopped.
)
echo.
echo   Leave this window OPEN while it trains.
echo   Closing this window stops training ^(progress is kept^).
echo.
echo   Progress is saved every 20 steps ^(~30 min^).
echo  -----------------------------------------------
echo.

REM save-steps is 20 rather than 50 because this script is meant for short
REM stop/start sessions - losing 50 steps would waste a large slice of a
REM two-hour sitting, while a checkpoint write only costs ~30 seconds.
python -u train.py --epochs 3 --max-target 608 --threads 4 --resume --save-steps 20

echo.
echo  -----------------------------------------------
if errorlevel 1 (
  echo   Training stopped with an error - see the messages above.
) else (
  echo   Training finished. The model is in the  model\  folder.
  echo   Restart the web app and it will use it automatically.
)
echo.
pause
