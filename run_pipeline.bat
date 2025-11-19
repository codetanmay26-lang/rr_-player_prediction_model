@echo off
setlocal
if not exist "%~dp0data" (
  echo Create a data folder and place players.csv, performance.csv, instructions.csv inside %~dp0data
  goto :EOF
)
mkdir "%~dp0working" 2>nul
echo Running data loading...
python "%~dp0scripts\data_loading.py" --data-dir "%~dp0data" --out-dir "%~dp0working"
if errorlevel 1 echo data_loading failed & pause & exit /b 1
echo Running training...
python "%~dp0scripts\train_model.py" --data-dir "%~dp0working" --out-dir "%~dp0working"
if errorlevel 1 echo train_model failed & pause & exit /b 1
echo Running optimizer...
python "%~dp0scripts\optimize_squad.py" --data-dir "%~dp0working" --out-dir "%~dp0working" --purse 60 --max_players 9 --max_overseas 4
if errorlevel 1 echo optimize_squad failed & pause & exit /b 1
echo Creating submission...
python "%~dp0scripts\make_submission.py" --in "%~dp0working\selected_players.csv" --out "%~dp0submission" --team-name "TeamName"
if errorlevel 1 echo make_submission failed & pause & exit /b 1
echo Done. Outputs in %~dp0working and %~dp0submission
pause
