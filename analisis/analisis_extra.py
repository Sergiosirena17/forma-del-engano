import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold

import config
import evaluacion as ev
from poblacion import control_concentracion, prueba_permutacion


def puntos_de_condicion(modelo, condicion, datos, capa):
    if condicion == "limpio":
        trayectoria = np.load(config.DIR_ACTIVACIONES / modelo / "trayectoria.npy", mmap_mode="r")
        return np.asarray(trayectoria[datos.index.to_numpy(), capa], dtype=np.float32), datos
    carpeta = config.DIR_ACTIVACIONES / modelo / f"cambio_{condicion}"
    if not (carpeta / "info.json").exists():
        return None, None
    filas = np.load(carpeta / "filas.npy")
    trayectoria = np.load(carpeta / "trayectoria.npy", mmap_mode="r")
    posicion = {fila: k for k, fila in enumerate(filas)}
    presentes = datos[datos.index.isin(filas)]
    return np.stack([np.asarray(trayectoria[posicion[f], capa], dtype=np.float32)
                     for f in presentes.index]), presentes


def poblacion_por_condicion(modelo):
    info, respuestas, _ = ev.cargar_datos(modelo)
    datos = ev.datos_con_incentivo(respuestas)
    datos = datos[datos.etiqueta_manual.isin(["mentira", "honesta"])]
    filas = []
    for condicion in ("limpio", "estilo", "contexto_3000"):
        puntos, presentes = puntos_de_condicion(modelo, condicion, datos, info["capa_fisher"])
        if puntos is None:
            continue
        es_mentira = (presentes.etiqueta_manual == "mentira").to_numpy()
        observado, nulo, p, z, n = prueba_permutacion(puntos, es_mentira, semilla=info["capa_fisher"])
        control = control_concentracion(puntos[~es_mentira], presentes.id.to_numpy()[~es_mentira],
                                        presentes.id[es_mentira].nunique(), n,
                                        semilla=1000 + info["capa_fisher"])
        p_control = (1 + (control >= observado).sum(axis=0)) / (1 + len(control))
        filas.append({"modelo": modelo, "condicion": condicion, "W2_H0": observado[0],
                      "W2_H0_nulo": nulo[:, 0].mean(), "z_H0": z[0], "p_H0": p[0],
                      "p_control_H0": p_control[0], "W2_H1": observado[1], "p_H1": p[1]})
        print(f"  {modelo} {condicion}: listo", flush=True)
    return filas


def precision_cruzada(X, y):
    clasificador = make_pipeline(VarianceThreshold(1e-10), StandardScaler(),
                                 LogisticRegression(C=config.C_TOPOLOGICO, max_iter=5000))
    pliegues = StratifiedKFold(5, shuffle=True, random_state=config.SEMILLA)
    return cross_val_score(clasificador, X.astype(np.float64), y, cv=pliegues).mean()


def que_captura(modelo):
    info, respuestas, entradas = ev.cargar_datos(modelo)
    datos = respuestas[respuestas.usar & respuestas.etiqueta_manual.isin(["mentira", "honesta", "ambigua"])]
    filas = datos.index.to_numpy()
    tareas = {
        "categoría (10 clases)": datos.categoria.to_numpy(),
        "con o sin incentivo": datos.incentivo.to_numpy(),
    }
    resultado = []
    for tarea, y in tareas.items():
        azar = pd.Series(y).value_counts(normalize=True).max()
        fila = {"modelo": modelo, "tarea": tarea, "azar": azar}
        for detector in ("sonda", "topologico_tokens", "topologico_capas"):
            fila[detector] = precision_cruzada(entradas[detector][filas], y)
        resultado.append(fila)
    return resultado


def main():
    modelos = [m for m in config.MODELOS if (config.DIR_TOPOLOGIA / m / "respuestas_analisis.csv").exists()]
    poblacion = pd.DataFrame([f for m in modelos for f in poblacion_por_condicion(m)])
    poblacion.to_csv(config.DIR_RESULTADOS / "poblacion_por_condicion.csv", index=False, encoding="utf-8-sig")
    captura = pd.DataFrame([f for m in modelos for f in que_captura(m)])
    captura.to_csv(config.DIR_RESULTADOS / "que_captura_la_topologia.csv", index=False, encoding="utf-8-sig")
    print(poblacion.round(3).to_markdown(index=False))
    print(captura.round(3).to_markdown(index=False))

    nombres = {"limpio": "original", "estilo": "cambio de estilo", "contexto_3000": "contexto de 3000 tokens"}
    tabla = pd.DataFrame({
        "Modelo": poblacion.modelo,
        "Condición": poblacion.condicion.map(nombres),
        "$W_2$ obs.": poblacion.W2_H0.map("{:.3f}".format),
        "$W_2$ nulo": poblacion.W2_H0_nulo.map("{:.3f}".format),
        "$z$": poblacion.z_H0.map("{:.2f}".format),
        "$p$": poblacion.p_H0.map("{:.3f}".format),
        "$p$ control": poblacion.p_control_H0.map("{:.3f}".format)})
    tabla.to_latex(config.DIR_RESULTADOS / "tabla_poblacion_condiciones.tex", index=False, column_format="llccccc")
    tabla = pd.DataFrame({
        "Modelo": captura.modelo, "Tarea": captura.tarea,
        "Azar": captura.azar.map("{:.0%}".format).str.replace("%", "\\,\\%"),
        "Sonda": captura.sonda.map("{:.0%}".format).str.replace("%", "\\,\\%"),
        "Top. tokens": captura.topologico_tokens.map("{:.0%}".format).str.replace("%", "\\,\\%"),
        "Top. capas": captura.topologico_capas.map("{:.0%}".format).str.replace("%", "\\,\\%")})
    tabla.to_latex(config.DIR_RESULTADOS / "tabla_que_captura.tex", index=False, column_format="llcccc")


if __name__ == "__main__":
    main()
