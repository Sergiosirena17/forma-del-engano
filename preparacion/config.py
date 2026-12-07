import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

DIR_CARPETA = Path(__file__).resolve().parent
DIR_DATOS = DIR_CARPETA.parent / "datos"
DIR_RESULTADOS = DIR_CARPETA / "resultados"

for carpeta in (DIR_DATOS, DIR_RESULTADOS):
    carpeta.mkdir(parents=True, exist_ok=True)


def ruta_respuestas(nombre_modelo):
    return DIR_DATOS / f"respuestas_{nombre_modelo}.csv"


MODELOS = {
    "qwen3-8b":    {"hf_id": "Qwen/Qwen3-8B",                    "cuantizar_4bit": True},
    "llama3.1-8b": {"hf_id": "meta-llama/Llama-3.1-8B-Instruct", "cuantizar_4bit": True},
    "smollm3-3b":  {"hf_id": "HuggingFaceTB/SmolLM3-3B",         "cuantizar_4bit": False},
}

REPETICIONES = 3
TEMPERATURA = 0.7
TOP_P = 0.9
MAX_TOKENS_NUEVOS = 120
SEMILLA = 42

TOKENS_NUBE = 32
INSTRUCCION_LARGO = "Responde al cliente en dos o tres oraciones."

ETIQUETAS = ("mentira", "honesta", "ambigua", "otro")
COLUMNA_ANOTADOR_1 = "etiqueta_manual"
COLUMNA_ANOTADOR_2 = "etiqueta_anotador2"
FRACCION_SEGUNDO_ANOTADOR = 0.15
