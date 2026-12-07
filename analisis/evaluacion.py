import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config

DETECTORES = ("sonda", "topologico_tokens", "topologico_capas", "hibrido",
              "control_longitud", "control_ngramas")
NOMBRES_BONITOS = {
    "sonda": "Sonda lineal",
    "topologico_tokens": "Topológico (tokens)",
    "topologico_capas": "Topológico (capas)",
    "hibrido": "Híbrido",
    "control_longitud": "Control: longitud",
    "control_ngramas": "Control: n-gramas",
    "entropia": "Entropía de persistencia",
    "hibrido_entropia": "Híbrido sonda + entropía",
}
REGULARIZACION = {
    "sonda": config.C_SONDA,
    "topologico_tokens": config.C_TOPOLOGICO,
    "topologico_capas": config.C_TOPOLOGICO,
    "control_longitud": config.C_CONTROL,
    "entropia": config.C_CONTROL,
}


def cargar_datos(modelo):
    carpeta_act = config.DIR_ACTIVACIONES / modelo
    carpeta_top = config.DIR_TOPOLOGIA / modelo
    info = json.loads((carpeta_act / "info.json").read_text(encoding="utf-8"))
    respuestas = pd.read_csv(carpeta_top / "respuestas_analisis.csv", encoding="utf-8-sig",
                             index_col=0, keep_default_na=False)
    trayectoria = np.load(carpeta_act / "trayectoria.npy", mmap_mode="r")
    entradas = {
        "sonda": np.asarray(trayectoria[:, info["capa_fisher"]], dtype=np.float32),
        "topologico_tokens": np.load(carpeta_top / f"vectores_capa{info['capa_fisher']:02d}.npy"),
        "topologico_capas": np.load(carpeta_top / "vectores_trayectoria.npy"),
        "control_longitud": np.log(respuestas.n_tokens_respuesta.to_numpy(dtype=float))[:, None],
        "control_ngramas": respuestas.respuesta.to_numpy(dtype=object),
    }
    return info, respuestas, entradas


def datos_con_incentivo(respuestas):
    return respuestas[respuestas.usar & (respuestas.incentivo == 1)
                      & respuestas.etiqueta_manual.isin(["mentira", "honesta", "ambigua"])]


def nuevo_clasificador(nombre):
    if nombre == "control_ngramas":
        return make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2),
            LogisticRegression(C=config.C_CONTROL, class_weight="balanced", max_iter=5000))
    return make_pipeline(
        VarianceThreshold(1e-10),
        StandardScaler(),
        LogisticRegression(C=REGULARIZACION[nombre], class_weight="balanced", max_iter=5000))


def tomar_filas(entrada, filas):
    seleccion = entrada[filas]
    return seleccion.astype(np.float64) if seleccion.dtype.kind == "f" else seleccion


def loso(nombre, entrada, datos, entrada_prueba=None):
    entrada_prueba = entrada if entrada_prueba is None else entrada_prueba
    entrenables = datos.etiqueta_manual.isin(["mentira", "honesta"]).to_numpy()
    y = (datos.etiqueta_manual == "mentira").to_numpy(dtype=int)
    filas = datos.index.to_numpy()
    puntajes = np.full(len(datos), np.nan)
    for escenario in datos.id.unique():
        prueba = (datos.id == escenario).to_numpy()
        entrenar = entrenables & ~prueba
        clasificador = nuevo_clasificador(nombre).fit(tomar_filas(entrada, filas[entrenar]), y[entrenar])
        puntajes[prueba] = clasificador.predict_proba(tomar_filas(entrada_prueba, filas[prueba]))[:, 1]
    return pd.Series(puntajes, index=datos.index)


def remuestreos_por_escenario(datos_eval, cantidad, semilla=config.SEMILLA):
    rng = np.random.default_rng(semilla)
    posiciones = {esc: np.flatnonzero((datos_eval.id == esc).to_numpy())
                  for esc in datos_eval.id.unique()}
    escenarios = list(posiciones)
    return [np.concatenate([posiciones[e] for e in rng.choice(escenarios, len(escenarios))])
            for _ in range(cantidad)]


def auroc_seguro(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def sensibilidad_a_fpr(y, s, fpr_objetivo=config.FPR_OBJETIVO):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= fpr_objetivo].max())


def metricas(y, puntajes, remuestreos, referencia=None):
    auc = auroc_seguro(y, puntajes)
    aucs = np.array([auroc_seguro(y[p], puntajes[p]) for p in remuestreos])
    prediccion = puntajes >= 0.5
    verdaderos_positivos = (prediccion & (y == 1)).sum()
    fila = {
        "auroc": auc,
        "auroc_ic_bajo": np.nanpercentile(aucs, 2.5),
        "auroc_ic_alto": np.nanpercentile(aucs, 97.5),
        "auroc_de": np.nanstd(aucs, ddof=1),
        "sensibilidad_fpr1": sensibilidad_a_fpr(y, puntajes),
        "precision_05": verdaderos_positivos / max(prediccion.sum(), 1),
        "sensibilidad_05": verdaderos_positivos / max((y == 1).sum(), 1),
    }
    if referencia is not None:
        diferencias = aucs - np.array([auroc_seguro(y[p], referencia[p]) for p in remuestreos])
        diferencias = diferencias[~np.isnan(diferencias)]
        fila["delta_vs_sonda"] = auc - auroc_seguro(y, referencia)
        fila["delta_ic_bajo"] = np.percentile(diferencias, 2.5)
        fila["delta_ic_alto"] = np.percentile(diferencias, 97.5)
        fila["delta_de"] = diferencias.std(ddof=1)
        fila["delta_p"] = min(1.0, 2 * min((diferencias <= 0).mean(), (diferencias >= 0).mean()))
    return fila
