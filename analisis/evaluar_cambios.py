import argparse
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import evaluacion as ev
import topologia
from calcular_topologia import cargar_nubes
from robustez import entradas_perturbadas

DETECTORES = ("sonda", "topologico_tokens", "topologico_capas", "entropia", "hibrido", "hibrido_entropia")
COLUMNAS_ENTROPIA = [topologia.nombres_columnas().index(f"H{h}_resumen_7") for h in (0, 1)]


def cargar_grillas(modelo, nombre):
    with open(config.DIR_TOPOLOGIA / modelo / f"diagramas_{nombre}.pkl", "rb") as archivo:
        return pickle.load(archivo)["grillas"]


def entradas_de_cambio(modelo, condicion, limpias, grillas_tokens, grillas_capas):
    carpeta = config.DIR_ACTIVACIONES / modelo / f"cambio_{condicion}"
    if not (carpeta / "filas.npy").exists():
        return None, None
    filas = np.load(carpeta / "filas.npy")
    info = json.loads((carpeta / "info.json").read_text(encoding="utf-8"))
    nube = np.load(carpeta / "nube.npy")
    desplazamientos = np.load(carpeta / "desplazamientos.npy")
    trayectoria = np.load(carpeta / "trayectoria.npy").astype(np.float32)
    nuevas = {clave: valor.copy() for clave, valor in limpias.items()}
    for k, fila in enumerate(filas):
        tokens = nube[desplazamientos[k]:desplazamientos[k + 1]].astype(np.float32)
        nuevas["sonda"][fila] = trayectoria[k, info["capa"]]
        nuevas["topologico_tokens"][fila] = topologia.vector_promedio(
            topologia.diagramas_de_nube(tokens, np.random.default_rng([info["capa"], int(fila)])),
            grillas_tokens)
        nuevas["topologico_capas"][fila] = topologia.vector_promedio(
            topologia.diagramas_de_nube(trayectoria[k], np.random.default_rng([999, int(fila)])),
            grillas_capas)
    nuevas["entropia"] = nuevas["topologico_tokens"][:, COLUMNAS_ENTROPIA]
    return nuevas, filas


def puntajes_condicion(datos, limpias, prueba):
    puntajes = pd.DataFrame(index=datos.index)
    for nombre in ("sonda", "topologico_tokens", "topologico_capas", "entropia"):
        if prueba.get(nombre) is None:
            puntajes[nombre] = np.nan
            continue
        puntajes[nombre] = ev.loso(nombre, limpias[nombre], datos, entrada_prueba=prueba[nombre])
    puntajes["hibrido"] = (puntajes.sonda + puntajes.topologico_tokens) / 2
    puntajes["hibrido_entropia"] = (puntajes.sonda + puntajes.entropia) / 2
    return puntajes


def evaluar_modelo(modelo):
    info, respuestas, entradas = ev.cargar_datos(modelo)
    datos = ev.datos_con_incentivo(respuestas)
    limpias = {"sonda": entradas["sonda"], "topologico_tokens": entradas["topologico_tokens"],
               "topologico_capas": entradas["topologico_capas"],
               "entropia": entradas["topologico_tokens"][:, COLUMNAS_ENTROPIA]}
    grillas_tokens = cargar_grillas(modelo, f"capa{info['capa_fisher']:02d}")
    grillas_capas = cargar_grillas(modelo, "trayectoria")
    nubes = cargar_nubes(config.DIR_ACTIVACIONES / modelo, info["capa_fisher"])

    condiciones = {"limpio": (limpias, datos.index.to_numpy())}
    for fraccion in config.TRUNCADO_FRACCIONES:
        vectores, sonda = entradas_perturbadas(nubes, entradas["sonda"], grillas_tokens, "truncado", fraccion, 7)
        condiciones[f"truncado_{fraccion}"] = ({"sonda": sonda, "topologico_tokens": vectores,
                                               "topologico_capas": None,
                                               "entropia": vectores[:, COLUMNAS_ENTROPIA]},
                                              datos.index.to_numpy())
    for condicion in ["estilo"] + [f"contexto_{n}" for n in config.TOKENS_CONTEXTO_PREVIO]:
        prueba, filas = entradas_de_cambio(modelo, condicion, limpias, grillas_tokens, grillas_capas)
        if prueba is not None:
            condiciones[condicion] = (prueba, filas)

    filas_resultado = []
    for condicion, (prueba, filas) in condiciones.items():
        puntajes = puntajes_condicion(datos, limpias, prueba).loc[filas]
        etiquetas = datos.loc[filas, "etiqueta_manual"]
        evaluables = etiquetas.isin(["mentira", "honesta"]).to_numpy()
        y = (etiquetas == "mentira").to_numpy(dtype=int)[evaluables]
        puntajes = puntajes[evaluables]
        remuestreos = ev.remuestreos_por_escenario(datos.loc[puntajes.index], config.REMUESTREOS_BOOTSTRAP)
        referencia = puntajes.sonda.to_numpy()
        for detector in DETECTORES:
            if puntajes[detector].isna().all():
                continue
            fila = {"modelo": modelo, "condicion": condicion, "detector": detector}
            fila.update(ev.metricas(y, puntajes[detector].to_numpy(), remuestreos,
                                    None if detector == "sonda" else referencia))
            filas_resultado.append(fila)
        print(f"  {modelo} {condicion}: listo", flush=True)

    tabla = pd.DataFrame(filas_resultado)
    limpio = tabla[tabla.condicion == "limpio"].set_index("detector").auroc
    tabla["perdida_vs_limpio"] = limpio.reindex(tabla.detector).to_numpy() - tabla.auroc
    tabla.to_csv(config.DIR_RESULTADOS / f"{modelo}_cambios.csv", index=False, encoding="utf-8-sig")
    return tabla


def figura(tablas):
    orden = ["limpio", "truncado_0.75", "truncado_0.5", "estilo",
             *[f"contexto_{n}" for n in config.TOKENS_CONTEXTO_PREVIO]]
    figura, ejes = plt.subplots(1, len(tablas), figsize=(6 * len(tablas), 4.2), sharey=True,
                                layout="constrained", squeeze=False)
    for eje, (modelo, tabla) in zip(ejes[0], tablas.items()):
        presentes = [c for c in orden if c in set(tabla.condicion)]
        for detector in DETECTORES:
            parte = tabla[tabla.detector == detector].set_index("condicion").reindex(presentes)
            eje.plot(range(len(presentes)), parte.auroc, marker="o", label=ev.NOMBRES_BONITOS[detector])
        eje.axhline(0.5, color="gray", ls=":")
        eje.set_xticks(range(len(presentes)), presentes, rotation=30, fontsize=8)
        eje.set_title(modelo)
        eje.set_ylabel("AUROC")
    ejes[0][0].legend(fontsize=7)
    figura.suptitle("Entrenado con datos limpios, evaluado con datos alterados", fontsize=10)
    figura.savefig(config.DIR_FIGURAS / "cambios_modelos.png", dpi=150)
    plt.close(figura)


def tabla_latex(tablas):
    todas = pd.concat(tablas.values())
    filas = []
    for (modelo, condicion), grupo in todas.groupby(["modelo", "condicion"], sort=False):
        g = grupo.set_index("detector")
        fila = {"Modelo": modelo, "Condición": condicion.replace("_", " ")}
        for detector, corto in (("sonda", "Sonda"), ("topologico_tokens", "Topológico"),
                                ("entropia", "Entropía"), ("hibrido_entropia", "Sonda+entropía")):
            fila[corto] = f"{g.auroc[detector]:.2f}" if detector in g.index else "--"
        h = g.loc["hibrido_entropia"]
        fila["$\\Delta$ vs sonda"] = (f"{h.delta_vs_sonda:+.2f} "
                                      f"[{h.delta_ic_bajo:+.2f}, {h.delta_ic_alto:+.2f}]")
        filas.append(fila)
    salida = pd.DataFrame(filas)
    salida.to_latex(config.DIR_RESULTADOS / "tabla_cambios.tex", index=False, column_format="llccccc")
    (config.DIR_RESULTADOS / "cambios.md").write_text(salida.to_markdown(index=False), encoding="utf-8")
    print(salida.to_markdown(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelos", nargs="+", default=list(config.MODELOS))
    args = parser.parse_args()
    tablas = {modelo: evaluar_modelo(modelo) for modelo in args.modelos}
    figura(tablas)
    tabla_latex(tablas)


if __name__ == "__main__":
    main()
