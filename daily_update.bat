@echo off
REM ====================================================================
REM  PromptForge - daily model update
REM
REM  Scores the newest training checkpoint and publishes it to the live
REM  app ONLY if it beats what is already in production.
REM
REM  Safe to run any time, including while training is still going:
REM  it only reads checkpoints, it never touches the training run.
REM
REM  Set your Hub repo first (once):
REM      setx PROMPTFORGE_REPO "your-username/promptforge-model"
REM  and log in once with:  huggingface-cli login
REM ====================================================================

cd /d "%~dp0"

echo.
echo  ===============================================
echo   PromptForge - checking for a better model
echo   %date% %time%
echo  ===============================================
echo.

if "%PROMPTFORGE_REPO%"=="" (
  echo   PROMPTFORGE_REPO is not set - promoting locally only.
  echo   The deployed app will not be updated.
  echo.
  python scripts\promote_model.py --rows 12
) else (
  echo   Publishing target: %PROMPTFORGE_REPO%
  echo.
  python scripts\promote_model.py --rows 12 --push
)

echo.
echo  -----------------------------------------------
echo   Done. Training was not interrupted.
echo.
pause
