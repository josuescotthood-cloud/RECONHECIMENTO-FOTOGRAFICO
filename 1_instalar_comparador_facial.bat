@echo off
chcp 65001 >nul
cd /d "%~dp0"
title ESCRIBA - Instalar Dependencias e Modelos (YuNet + SFace)
echo ====================================================================
echo   INSTALACAO DO COMPARADOR FACIAL BIOMETRICO (YUNET + SFACE)
echo ====================================================================
echo.
set PY_CMD=
where python >nul 2>&1 && set PY_CMD=python
if "%PY_CMD%"=="" (
  where py >nul 2>&1 && set PY_CMD=py -3
)
if "%PY_CMD%"=="" (
  echo [ERRO] Python 3 nao encontrado neste computador.
  echo Instale o Python 3.12 (64-bit) em https://www.python.org/downloads/
  echo IMPORTANTE: marque "Add Python to PATH" durante a instalacao.
  pause
  exit /b 1
)
echo Python encontrado: %PY_CMD%
%PY_CMD% --version
echo.
echo [1/2] Instalando pacotes essenciais (numpy, opencv-python, Pillow)...
%PY_CMD% -m pip install --upgrade pip
%PY_CMD% -m pip install numpy opencv-python Pillow
if %errorlevel% neq 0 (
  echo.
  echo [ERRO] Falha ao instalar pacotes essenciais.
  pause
  exit /b 1
)
echo.
echo [2/2] Baixando modelos biometricos oficiais OpenCV (YuNet + SFace)...
set SCRIPT_COMP=comparador_facial_delegacia.py
if exist "comparador_facial_delegacia.py" set SCRIPT_COMP=comparador_facial_delegacia.py
%PY_CMD% "%SCRIPT_COMP%" --baixar-modelos
if %errorlevel% equ 0 (
  echo.
  echo [OK] Tudo instalado! Modelos YuNet + SFace prontos na pasta modelos\.
) else (
  echo.
  echo [AVISO] Nao foi possivel baixar os modelos automaticamente (proxy/firewall).
  echo Voce pode baixar pelo navegador e colocar na pasta "modelos\":
  echo   1. face_detection_yunet_2023mar.onnx
  echo   2. face_recognition_sface_2021dec.onnx
)
pause
