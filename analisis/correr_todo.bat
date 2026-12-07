@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set REGISTRO=registro_ejecucion.txt
echo Inicio: %date% %time% > %REGISTRO%

for %%m in (qwen3-8b llama3.1-8b smollm3-3b) do (
    echo.
    echo ===== %%m =====
    if exist activaciones\%%m\info.json (
        echo [!time!] activaciones ya extraidas, se saltan
    ) else (
        echo [!time!] 1/6 extrayendo activaciones con la GPU...
        python extraer_activaciones.py --modelo %%m >> %REGISTRO% 2>&1
    )
    echo [!time!] 2/6 diagramas de persistencia y vectores...
    python calcular_topologia.py --modelo %%m >> %REGISTRO% 2>&1
    echo [!time!] 3/6 detectores con escenario excluido y ablacion...
    python detectores.py --modelo %%m --ablacion >> %REGISTRO% 2>&1
    echo [!time!] 4/6 robustez...
    python robustez.py --modelo %%m >> %REGISTRO% 2>&1
    echo [!time!] 5/6 analisis de poblacion, el paso mas largo...
    python poblacion.py --modelo %%m >> %REGISTRO% 2>&1
    echo [!time!] 6/6 figuras...
    python visualizar.py --modelo %%m >> %REGISTRO% 2>&1
)

echo.
echo [!time!] resumen entre modelos...
python resumen_modelos.py >> %REGISTRO% 2>&1
echo Fin: %date% %time% >> %REGISTRO%
echo.
echo LISTO. Revisa registro_ejecucion.txt y las carpetas resultados y figuras
