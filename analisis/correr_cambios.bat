@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set REGISTRO=registro_cambios.txt
echo Inicio: %date% %time% > %REGISTRO%

python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (
    echo NO SE DETECTA LA GPU. Reinicia la computadora y vuelve a correr este archivo.
    exit /b 1
)

if exist resultados\reescrituras.csv (
    echo [!time!] reescrituras ya hechas, se saltan
) else (
    echo [!time!] 1/3 reescribiendo las respuestas en otro estilo...
    python reescribir.py >> %REGISTRO% 2>&1
)

for %%m in (qwen3-8b llama3.1-8b smollm3-3b) do (
    echo [!time!] 2/3 activaciones con estilo nuevo y contexto largo: %%m
    python extraer_cambios.py --modelo %%m >> %REGISTRO% 2>&1
)

echo [!time!] 3/3 evaluando detectores en cada condicion...
python evaluar_cambios.py >> %REGISTRO% 2>&1
echo Fin: %date% %time% >> %REGISTRO%
echo.
echo LISTO. Resultados en resultados\cambios.md y figuras\cambios_modelos.png
