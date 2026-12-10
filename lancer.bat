@echo off
chcp 65001 >nul
setlocal
setlocal EnableDelayedExpansion

rem ------------------------------------------------------------------
rem Lanceur : Qwen-Image-2.1 (Windows)
rem - detecte un Python >= 3.12 (la wheel torch sm_120 n'existe qu'en
rem   cp312 et numpy 2.5.5 exige Python >= 3.12),
rem - cree .venv dans ce dossier s'il manque,
rem - installe torch cu128 (index officiel PyTorch) puis requirements.txt,
rem - lance app.py, console ouverte pour voir les erreurs.
rem Mode diagnostic : DIAGNOSTIC=1 lancer.bat
rem   (affiche les decisions sans telecharger, installer ni lancer l'app)
rem ------------------------------------------------------------------

set "SCRIPT_DIR=%~dp0"
set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "TORCH_WANT=2.9.1"
set "PY="

echo [1/5] Recherche d'un Python ^>= 3.12...

py -3.13 -c "import sys;sys.exit(0 if sys.version_info[:2]>=(3,12) else 1)" >nul 2>nul
if not errorlevel 1 (
  set "PY=py -3.13"
  echo       Python 3.13.x trouve via le lanceur py.
)

if not defined PY (
  py -3.12 -c "import sys;sys.exit(0 if sys.version_info[:2]>=(3,12) else 1)" >nul 2>nul
  if not errorlevel 1 (
    set "PY=py -3.12"
    echo       Python 3.12.x trouve via le lanceur py.
  )
)

if not defined PY (
  python3.12 -c "import sys;sys.exit(0 if sys.version_info[:2]>=(3,12) else 1)" >nul 2>nul
  if not errorlevel 1 (
    set "PY=python3.12"
    echo       Python 3.12.x trouve via python3.12.
  )
)

if not defined PY (
  python -c "import sys;sys.exit(0 if sys.version_info[:2]>=(3,12) else 1)" >nul 2>nul
  if not errorlevel 1 (
    set "PY=python"
    echo       Python ^>= 3.12 trouve via python.
  )
)

if not defined PY (
  echo.
  echo ERREUR : aucun Python de version 3.12 ou 3.13 n'a ete trouve sur cette machine.
  echo La wheel PyTorch 2.9.1+cu128 [sm_120] n'existe QUE pour Python 3.12.
  echo Installez Python 3.12 ou 3.13 depuis https://www.python.org/downloads/
  echo en cochant "Add python.exe to PATH", puis relancez ce script.
  pause
  exit /b 1
)

echo [2/5] Environnement virtuel .venv...
if exist "%VENV_PY%" (
  echo       .venv deja present - ok.
) else (
  if /i "%DIAGNOSTIC%"=="1" (
    echo       DIAG : .venv absent - il serait cree par : "%PY%" -m venv ".venv"
  ) else (
    echo       .venv absent - creation...
    %PY% -m venv ".venv"
    if not exist "%VENV_PY%" (
      echo.
      echo ERREUR : la creation du .venv a echoue.
      pause
      exit /b 1
    )
  )
)

rem --- Mode diagnostic : affiche la decision, sans telecharger ni lancer ---
if /i "%DIAGNOSTIC%"=="1" (
  echo.
  echo [DIAGNOSTIC] Decision pour torch :
  set "TVER="
  if exist "%VENV_PY%" (
    for /f "usebackq tokens=*" %%v in (`"%VENV_PY%" -c "import torch;print(torch.__version__)" 2^>nul`) do set "TVER=%%v"
  )
  if defined TVER (
    echo       torch installe = !TVER! [attendu !TORCH_WANT!+cu128]
  ) else (
    echo       torch non installe dans le venv - il serait installe.
  )
  echo [DIAGNOSTIC] Fin - rien n'a ete telecharge ni installe, l'app n'a pas ete lancee.
  exit /b 0
)

"%VENV_PY%" -m pip install --upgrade pip >nul
if errorlevel 1 (
  echo       Mise a jour de pip : avertissement [continuation].
)

echo [3/5] PyTorch CUDA 12.8 [sm_120]...
set "TVER="
for /f "usebackq tokens=*" %%v in (`"%VENV_PY%" -c "import torch;print(torch.__version__)" 2^>nul`) do set "TVER=%%v"
if defined TVER (
  if "!TVER:~0,5!"=="!TORCH_WANT!" (
    echo       torch !TVER! deja installe - installation sautee.
  ) else (
    echo       torch installe = !TVER!, attendu !TORCH_WANT! - reinstallation...
    "%VENV_PY%" -m pip install "torch==%TORCH_WANT%+cu128" --index-url https://download.pytorch.org/whl/cu128
    if errorlevel 1 (
      echo.
      echo ERREUR : l'installation de torch a echoue.
      echo Indice : espace disque [plusieurs Go], reseau, ou pilote GPU.
      pause
      exit /b 1
    )
  )
) else (
  echo       torch absent - installation...
  "%VENV_PY%" -m pip install "torch==%TORCH_WANT%+cu128" --index-url https://download.pytorch.org/whl/cu128
  if errorlevel 1 (
    echo.
    echo ERREUR : l'installation de torch a echoue.
    echo Indice : espace disque [plusieurs Go], reseau, ou pilote GPU.
    pause
    exit /b 1
  )
)

echo [4/5] Dependances [requirements.txt]...
"%VENV_PY%" -m pip install -r "%SCRIPT_DIR%requirements.txt"
if errorlevel 1 (
  echo.
  echo ERREUR : l'installation des dependances a echoue.
  echo Indices : espace disque, reseau instable, ou pilote GPU obsolete.
  pause
  exit /b 1
)

echo [5/5] Lancement de l'application...
"%VENV_PY%" "%SCRIPT_DIR%app.py"
set "APP_RC=%errorlevel%"
echo.
echo L'application s'est terminee [code !APP_RC!]. La console reste ouverte pour lecture.
pause
endlocal & exit /b %APP_RC%
