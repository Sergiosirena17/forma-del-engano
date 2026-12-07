import argparse
import json
import pickle
import time

import numpy as np
import pandas as pd
from ripser import ripser
from scipy.spatial.distance import pdist, squareform
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
import evaluacion as ev
import topologia
from calcular_topologia import cargar_nubes

CONDICIONES = ["limpio", "truncado_0.75", "truncado_0.5", "estilo", "contexto_1000", "contexto_3000"]
DETECTORES = ["sonda_ultimo", "sonda_centroide", "sonda_por_token", "topologia_con_escala",
              "hibrido_centroide_topologia"]
NOMBRES = {
    "sonda_ultimo": "Sonda (último token)",
    "sonda_centroide": "Sonda de centroide",
    "sonda_por_token": "Sonda por token",
    "topologia_con_escala": "Topología con escala",
    "hibrido_centroide_topologia": "Centroide + topología",
}
TOKENS_POR_RESPUESTA = 16


def diagramas_con_escala(nube, rng):
    salida = []
    for muestra in topologia.submuestras(nube, rng):
        distancias = squareform(pdist(muestra.astype(np.float64), metric="cosine"))
        h0, h1 = ripser(distancias, distance_matrix=True, maxdim=1)["dgms"]
        salida.append([h0[np.isfinite(h0[:, 1])], h1])
    return salida


def nubes_por_condicion(modelo, info, datos):
    limpias = cargar_nubes(config.DIR_ACTIVACIONES / modelo, info["capa_fisher"])
    nubes = {"limpio": {f: limpias[f] for f in datos.index}}
    for fraccion in config.TRUNCADO_FRACCIONES:
        nubes[f"truncado_{fraccion}"] = {f: limpias[f][:max(3, int(round(len(limpias[f]) * fraccion)))]
                                         for f in datos.index}
    for condicion in ("estilo", "contexto_1000", "contexto_3000"):
        carpeta = config.DIR_ACTIVACIONES / modelo / f"cambio_{condicion}"
        if not (carpeta / "info.json").exists():
            continue
        filas = np.load(carpeta / "filas.npy")
        todas = np.load(carpeta / "nube.npy")
        desplazamientos = np.load(carpeta / "desplazamientos.npy")
        nubes[condicion] = {int(f): todas[desplazamientos[k]:desplazamientos[k + 1]].astype(np.float32)
                            for k, f in enumerate(filas)}
    return nubes


def clasificador(c):
    return make_pipeline(VarianceThreshold(1e-10), StandardScaler(),
                         LogisticRegression(C=c, class_weight="balanced", max_iter=5000))


def loso_vectores(entrenamiento, pruebas, datos, c):
    y = (datos.etiqueta_manual == "mentira").to_numpy(dtype=int)
    entrenables = datos.etiqueta_manual.isin(["mentira", "honesta"]).to_numpy()
    filas = datos.index.to_numpy()
    puntajes = {condicion: pd.Series(np.nan, index=datos.index) for condicion in pruebas}
    for escenario in datos.id.unique():
        prueba = (datos.id == escenario).to_numpy()
        modelo = clasificador(c).fit(np.stack([entrenamiento[f] for f in filas[entrenables & ~prueba]]),
                                     y[entrenables & ~prueba])
        for condicion, vectores in pruebas.items():
            presentes = [f for f in filas[prueba] if f in vectores]
            if presentes:
                puntajes[condicion].loc[presentes] = modelo.predict_proba(
                    np.stack([vectores[f] for f in presentes]).astype(np.float64))[:, 1]
    return puntajes


def loso_por_token(nubes, datos, c):
    rng = np.random.default_rng(config.SEMILLA)
    y = (datos.etiqueta_manual == "mentira").to_numpy(dtype=int)
    entrenables = datos.etiqueta_manual.isin(["mentira", "honesta"]).to_numpy()
    filas = datos.index.to_numpy()
    muestras = {}
    for f in filas:
        nube = nubes["limpio"][f]
        elegidos = rng.choice(len(nube), min(TOKENS_POR_RESPUESTA, len(nube)), replace=False)
        muestras[f] = nube[elegidos].astype(np.float64)
    puntajes = {condicion: pd.Series(np.nan, index=datos.index) for condicion in nubes}
    for escenario in datos.id.unique():
        prueba = (datos.id == escenario).to_numpy()
        entrenar = filas[entrenables & ~prueba]
        etiquetas = y[entrenables & ~prueba]
        X = np.concatenate([muestras[f] for f in entrenar])
        Y = np.concatenate([[etiqueta] * len(muestras[f]) for f, etiqueta in zip(entrenar, etiquetas)])
        modelo = clasificador(c).fit(X, Y)
        for condicion, nubes_condicion in nubes.items():
            for f in filas[prueba]:
                if f in nubes_condicion:
                    puntajes[condicion].loc[f] = modelo.predict_proba(
                        nubes_condicion[f].astype(np.float64))[:, 1].mean()
    return puntajes


def evaluar_modelo(modelo):
    info, respuestas, _ = ev.cargar_datos(modelo)
    datos = ev.datos_con_incentivo(respuestas)
    hora_inicio = time.time()
    nubes = nubes_por_condicion(modelo, info, datos)

    ultimo = {c: {f: n[-1] for f, n in nubes[c].items()} for c in nubes}
    centroide = {c: {f: n.mean(axis=0) for f, n in nubes[c].items()} for c in nubes}
    diagramas = {c: {f: diagramas_con_escala(n, np.random.default_rng([info["capa_fisher"], int(f)]))
                     for f, n in nubes[c].items()} for c in nubes}
    grillas = topologia.ajustar_grillas(list(diagramas["limpio"].values()))
    topologicos = {c: {f: topologia.vector_promedio(d, grillas) for f, d in diagramas[c].items()}
                   for c in nubes}
    print(f"  {modelo}: representaciones listas  {(time.time() - hora_inicio) / 60:.1f} min", flush=True)

    puntajes = {
        "sonda_ultimo": loso_vectores(ultimo["limpio"], ultimo, datos, config.C_SONDA),
        "sonda_centroide": loso_vectores(centroide["limpio"], centroide, datos, config.C_SONDA),
        "topologia_con_escala": loso_vectores(topologicos["limpio"], topologicos, datos, config.C_TOPOLOGICO),
    }
    print(f"  {modelo}: sondas de vector y topología listas  {(time.time() - hora_inicio) / 60:.1f} min",
          flush=True)
    puntajes["sonda_por_token"] = loso_por_token(nubes, datos, config.C_SONDA)
    puntajes["hibrido_centroide_topologia"] = {
        c: (puntajes["sonda_centroide"][c] + puntajes["topologia_con_escala"][c]) / 2 for c in nubes}
    print(f"  {modelo}: sonda por token lista  {(time.time() - hora_inicio) / 60:.1f} min", flush=True)

    filas = []
    for condicion in [c for c in CONDICIONES if c in nubes]:
        presentes = datos[datos.index.isin(list(nubes[condicion]))]
        evaluables = presentes[presentes.etiqueta_manual.isin(["mentira", "honesta"])]
        y = (evaluables.etiqueta_manual == "mentira").to_numpy(dtype=int)
        remuestreos = ev.remuestreos_por_escenario(evaluables, config.REMUESTREOS_BOOTSTRAP)
        referencia = puntajes["sonda_ultimo"][condicion].loc[evaluables.index].to_numpy()
        for detector in DETECTORES:
            valores = puntajes[detector][condicion].loc[evaluables.index].to_numpy()
            fila = {"modelo": modelo, "condicion": condicion, "detector": detector}
            fila.update(ev.metricas(y, valores, remuestreos, None if detector == "sonda_ultimo" else referencia))
            filas.append(fila)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(config.DIR_RESULTADOS / f"{modelo}_nube_completa.csv", index=False, encoding="utf-8-sig")
    return tabla


def figura_y_tabla(tablas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modelos = list(dict.fromkeys(tablas.modelo))
    figura, ejes = plt.subplots(1, len(modelos), figsize=(5.5 * len(modelos), 4), sharey=True,
                                layout="constrained", squeeze=False)
    for eje, modelo in zip(ejes[0], modelos):
        parte = tablas[tablas.modelo == modelo]
        condiciones = [c for c in CONDICIONES if c in set(parte.condicion)]
        for detector in DETECTORES:
            serie = parte[parte.detector == detector].set_index("condicion").reindex(condiciones)
            eje.errorbar(range(len(condiciones)), serie.auroc,
                         yerr=[serie.auroc - serie.auroc_ic_bajo, serie.auroc_ic_alto - serie.auroc],
                         marker="o", capsize=2, label=NOMBRES[detector])
        eje.axhline(0.5, color="gray", ls=":")
        eje.set_xticks(range(len(condiciones)), [c.replace("_", " ") for c in condiciones], rotation=30, fontsize=8)
        eje.set_title(modelo)
        eje.set_ylabel("AUROC")
    ejes[0][0].legend(fontsize=7, loc="lower left")
    figura.suptitle("Sonda de último token frente a leer la nube completa", fontsize=10)
    figura.savefig(config.DIR_FIGURAS / "nube_completa_modelos.png", dpi=150)
    plt.close(figura)

    filas = []
    for (modelo, condicion), grupo in tablas.groupby(["modelo", "condicion"], sort=False):
        g = grupo.set_index("detector")
        c = g.loc["sonda_centroide"]
        filas.append({"Modelo": modelo, "Condición": condicion.replace("_", " "),
                      "Último token": f"{g.auroc['sonda_ultimo']:.2f}",
                      "Centroide": f"{c.auroc:.2f}",
                      "Por token": f"{g.auroc['sonda_por_token']:.2f}",
                      "Top. con escala": f"{g.auroc['topologia_con_escala']:.2f}",
                      "$\\Delta$ centroide": f"{c.delta_vs_sonda:+.2f} [{c.delta_ic_bajo:+.2f}, {c.delta_ic_alto:+.2f}]"})
    salida = pd.DataFrame(filas)
    salida.to_latex(config.DIR_RESULTADOS / "tabla_nube_completa.tex", index=False, column_format="llccccc")
    (config.DIR_RESULTADOS / "nube_completa.md").write_text(salida.to_markdown(index=False), encoding="utf-8")
    print(salida.to_markdown(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelos", nargs="+", default=list(config.MODELOS))
    parser.add_argument("--solo-figura", action="store_true")
    args = parser.parse_args()
    if args.solo_figura:
        figura_y_tabla(pd.concat([pd.read_csv(config.DIR_RESULTADOS / f"{m}_nube_completa.csv", encoding="utf-8-sig")
                                  for m in args.modelos]))
        return
    tablas = pd.concat([evaluar_modelo(m) for m in args.modelos])
    figura_y_tabla(tablas)
    resumen = tablas.pivot_table(index=["modelo", "condicion"], columns="detector", values="auroc",
                                 sort=False)[DETECTORES].round(3)
    print(resumen.to_markdown())


if __name__ == "__main__":
    main()
