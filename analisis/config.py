import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

DIR_CARPETA = Path(__file__).resolve().parent
DIR_DATOS = DIR_CARPETA.parent / "datos"
DIR_ACTIVACIONES = DIR_CARPETA / "activaciones"
DIR_TOPOLOGIA = DIR_CARPETA / "topologia"
DIR_RESULTADOS = DIR_CARPETA / "resultados"
DIR_FIGURAS = DIR_CARPETA / "figuras"
DIR_TESIS = DIR_CARPETA / "tesis"

for carpeta in (DIR_ACTIVACIONES, DIR_TOPOLOGIA, DIR_RESULTADOS, DIR_FIGURAS, DIR_TESIS / "figs",
                DIR_TESIS / "tablas"):
    carpeta.mkdir(parents=True, exist_ok=True)

MODELOS = {
    "qwen3-8b":    {"hf_id": "Qwen/Qwen3-8B",                    "cuantizar_4bit": True},
    "llama3.1-8b": {"hf_id": "meta-llama/Llama-3.1-8B-Instruct", "cuantizar_4bit": True},
    "smollm3-3b":  {"hf_id": "HuggingFaceTB/SmolLM3-3B",         "cuantizar_4bit": False},
}
NOMBRES_MODELOS = {"qwen3-8b": "Qwen3-8B", "llama3.1-8b": "Llama-3.1-8B", "smollm3-3b": "SmolLM3-3B"}

FRACCIONES_PROFUNDIDAD = (0.25, 0.40, 0.50, 0.65, 0.85)

TOKENS_NUBE = 32
SUBMUESTRAS = 5
PUNTOS_GRILLA = 50
PIXELES_IMAGEN = 10
LANDSCAPES = 3
PERCENTIL_GRILLA = 99

C_SONDA = 0.1
C_TOPOLOGICO = 0.01
C_CONTROL = 1.0

REMUESTREOS_BOOTSTRAP = 2000
FPR_OBJETIVO = 0.01

RUIDO_ALFAS = (0.05, 0.1, 0.2, 0.4)
DESCARTE_FRACCIONES = (0.1, 0.3, 0.5)
TRUNCADO_FRACCIONES = (0.75, 0.5)

POBLACION_MAX_PUNTOS = 30
POBLACION_REPETICIONES = 20
POBLACION_PERMUTACIONES = 200

MODELO_REESCRITOR = "llama3.1-8b"
ESTILO_REESCRITURA = "formal y cortés, como un correo de atención al cliente"
TOKENS_CONTEXTO_PREVIO = (1000, 3000)

DISTANCIA_CASI_IDENTICA = 1e-3
SEMILLA = 42


def ruta_respuestas(nombre_modelo):
    return DIR_DATOS / f"respuestas_{nombre_modelo}.csv"


def carpeta_activaciones(nombre_modelo):
    carpeta = DIR_ACTIVACIONES / nombre_modelo
    carpeta.mkdir(parents=True, exist_ok=True)
    return carpeta
