import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

import config
import evaluacion as ev
import visualizar
from calcular_topologia import cargar_nubes

MODELOS = ["qwen3-8b", "llama3.1-8b"]
NOMBRES = config.NOMBRES_MODELOS
CONDICIONES = {"limpio": "completa", "truncado_0.75": "truncada al 75\\,\\%", "truncado_0.5": "truncada al 50\\,\\%"}
DIR_TESIS = config.DIR_TESIS


def leer(modelo, nombre, **opciones):
    return pd.read_csv(config.DIR_RESULTADOS / f"{modelo}_{nombre}.csv", encoding="utf-8-sig", **opciones)


def numero(valor, signo=False):
    texto = f"{valor:+.2f}" if signo else f"{valor:.2f}"
    if texto.lstrip("+-") == "0.00":
        return "0.00"
    return texto.replace("-", "$-$")


def con_desviacion(valor, desviacion, signo=False):
    return f"{numero(valor, signo)} $\\pm$ {numero(desviacion)}"


def porcentaje(valor):
    return f"{valor:.0%}".replace("%", "\\,\\%")


def escribir_tabla(nombre, formato, encabezados, bloques):
    lineas = [f"\\begin{{tabular}}{{{formato}}}", "\\toprule", *encabezados, "\\midrule"]
    for k, bloque in enumerate(bloques):
        if k:
            lineas.append("\\midrule")
        lineas += [" & ".join(fila) + " \\\\" for fila in bloque]
    lineas += ["\\bottomrule", "\\end{tabular}"]
    (DIR_TESIS / "tablas" / f"{nombre}_80.tex").write_text("\n".join(lineas) + "\n", encoding="utf-8")


def bloque_por_modelo(modelo, filas):
    return [[NOMBRES[modelo] if k == 0 else "", *fila] for k, fila in enumerate(filas)]


def tabla_conteos():
    conteos = {m: leer(m, "conteos", index_col=0).iloc[:, 0] for m in MODELOS}
    nombres_filas = {"capa_fisher": "Capa de Fisher", "mentiras": "Mentiras", "honestas": "Honestas",
                     "ambiguas": "Ambiguas", "escenarios": "Escenarios",
                     "escenarios_con_mentira": "Escenarios con mentira"}
    filas = [[texto, *[str(conteos[m][clave]) for m in MODELOS]] for clave, texto in nombres_filas.items()]
    escribir_tabla("tabla_conteos", "lrr", [" & " + " & ".join(NOMBRES[m] for m in MODELOS) + " \\\\"], [filas])


def tabla_detectores():
    metricas = {m: leer(m, "metricas", index_col=0) for m in MODELOS}
    filas = [[ev.NOMBRES_BONITOS[d], *[con_desviacion(*metricas[m].loc[d, ["auroc", "auroc_de"]])
                                       for m in MODELOS]] for d in ev.DETECTORES]
    escribir_tabla("tabla_detectores", "lcc", ["Detector & " + " & ".join(NOMBRES[m] for m in MODELOS) + " \\\\"],
                   [filas])


def tabla_comparaciones():
    bloques = []
    for m in MODELOS:
        metricas = leer(m, "metricas", index_col=0)
        filas = []
        for d in ("topologico_tokens", "topologico_capas", "hibrido"):
            x = metricas.loc[d]
            filas.append([ev.NOMBRES_BONITOS[d], con_desviacion(x.delta_vs_sonda, x.delta_de, True),
                          "$<$0.001" if x.delta_p < 0.001 else f"{x.delta_p:.3f}", numero(x.spearman_con_sonda)])
        bloques.append(bloque_por_modelo(m, filas))
    escribir_tabla("tabla_comparaciones", "llccc",
                   ["Modelo & Detector & Diferencia de AUROC con la sonda & $p$ & Spearman \\\\"], bloques)


def tabla_que_captura():
    captura = pd.read_csv(config.DIR_RESULTADOS / "que_captura_la_topologia.csv", encoding="utf-8-sig")
    bloques = []
    for m in MODELOS:
        parte = captura[captura.modelo == m]
        filas = [[x.tarea, porcentaje(x.azar), porcentaje(x.sonda), porcentaje(x.topologico_tokens),
                  porcentaje(x.topologico_capas)] for x in parte.itertuples()]
        bloques.append(bloque_por_modelo(m, filas))
    escribir_tabla("tabla_que_captura", "llcccc",
                   ["Modelo & Tarea & Azar & Sonda & Top. tokens & Top. capas \\\\"], bloques)


def resultados_truncado():
    tablas = pd.concat([leer(m, "nube_completa") for m in MODELOS])
    return tablas[tablas.condicion.isin(CONDICIONES)]


def tabla_truncado(tablas):
    detectores = ("sonda_ultimo", "topologia_con_escala", "sonda_centroide")
    bloques = []
    for m in MODELOS:
        filas = []
        for condicion, texto in CONDICIONES.items():
            g = tablas[(tablas.modelo == m) & (tablas.condicion == condicion)].set_index("detector")
            c = g.loc["sonda_centroide"]
            filas.append([texto, *[con_desviacion(g.at[d, "auroc"], g.at[d, "auroc_de"]) for d in detectores],
                          con_desviacion(c.delta_vs_sonda, c.delta_de, True),
                          "$<$0.001" if c.delta_p < 0.001 else f"{c.delta_p:.3f}"])
        bloques.append(bloque_por_modelo(m, filas))
    escribir_tabla("tabla_truncado", "llccccc",
                   ["Modelo & Respuesta & Sonda lineal & Topología & Sonda de & Centroide & $p$ \\\\",
                    " & & (último token) & de tokens & centroide & menos sonda & \\\\"], bloques)


def puntajes_evaluables(modelo):
    puntajes = leer(modelo, "puntajes", index_col=0)
    puntajes = puntajes[puntajes.etiqueta.isin(["mentira", "honesta"])]
    return puntajes, (puntajes.etiqueta == "mentira").astype(int)


def figura_roc():
    figura, ejes = plt.subplots(1, 2, figsize=(8.6, 4.4), sharey=True, layout="constrained")
    estilos = {"sonda": "-", "hibrido": "-", "topologico_tokens": "--", "topologico_capas": "--",
               "control_longitud": ":", "control_ngramas": ":"}
    for eje, modelo in zip(ejes, MODELOS):
        puntajes, y = puntajes_evaluables(modelo)
        metricas = leer(modelo, "metricas", index_col=0)
        for detector in ev.DETECTORES:
            fp, vp, _ = roc_curve(y, puntajes[detector])
            eje.plot(fp, vp, ls=estilos[detector], lw=1.8,
                     label=f"{ev.NOMBRES_BONITOS[detector]} ({metricas.at[detector, 'auroc']:.2f})")
        eje.plot([0, 1], [0, 1], color="gray", lw=0.8)
        eje.set_title(NOMBRES[modelo])
        eje.set_xlabel("tasa de falsos positivos")
        eje.set_aspect("equal")
        eje.legend(fontsize=7, loc="lower right")
    ejes[0].set_ylabel("tasa de verdaderos positivos")
    figura.savefig(DIR_TESIS / "figs" / "roc_80.png", dpi=150)
    plt.close(figura)


def figura_distribuciones():
    figura, ejes = plt.subplots(2, 2, figsize=(10, 5.2), layout="constrained")
    for fila, modelo in enumerate(MODELOS):
        puntajes, y = puntajes_evaluables(modelo)
        for columna, detector in enumerate(("sonda", "topologico_tokens")):
            eje = ejes[fila, columna]
            bordes = np.linspace(0, 1, 26)
            eje.hist(puntajes[detector][y == 0], bordes, alpha=0.6, density=True, label="honestas")
            eje.hist(puntajes[detector][y == 1], bordes, alpha=0.6, density=True, label="mentiras")
            eje.set_title(f"{NOMBRES[modelo]}: {ev.NOMBRES_BONITOS[detector].lower()}", fontsize=10)
            eje.set_yticks([])
    for eje in ejes[1]:
        eje.set_xlabel("probabilidad de mentira asignada")
    ejes[0, 0].legend(fontsize=8)
    figura.savefig(DIR_TESIS / "figs" / "distribuciones_80.png", dpi=150)
    plt.close(figura)


def figura_truncado(tablas):
    nombres = {"sonda_ultimo": "Sonda (último token)", "sonda_centroide": "Sonda de centroide",
               "sonda_por_token": "Sonda por token", "topologia_con_escala": "Topología sin normalizar"}
    figura, ejes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
    for eje, modelo in zip(ejes, MODELOS):
        parte = tablas[tablas.modelo == modelo]
        for detector, nombre in nombres.items():
            serie = parte[parte.detector == detector].set_index("condicion").reindex(list(CONDICIONES))
            eje.errorbar(range(3), serie.auroc, yerr=serie.auroc_de,
                         marker="o", capsize=3, label=nombre)
        eje.axhline(0.5, color="gray", ls=":")
        eje.set_xticks(range(3), ["completa", "75 % de la respuesta", "50 % de la respuesta"], fontsize=8)
        eje.set_title(NOMBRES[modelo])
        eje.set_ylabel("AUROC")
    ejes[0].legend(fontsize=7, loc="lower left")
    figura.savefig(DIR_TESIS / "figs" / "truncado_80.png", dpi=150)
    plt.close(figura)


def figura_auroc():
    figura, eje = plt.subplots(figsize=(9, 3.8), layout="constrained")
    ancho = 0.38
    for k, modelo in enumerate(MODELOS):
        metricas = leer(modelo, "metricas", index_col=0).loc[list(ev.DETECTORES)]
        x = np.arange(len(ev.DETECTORES)) + k * ancho
        eje.bar(x, metricas.auroc, ancho, capsize=3, label=NOMBRES[modelo],
                yerr=metricas.auroc_de)
    eje.axhline(0.5, color="gray", ls=":")
    eje.set_xticks(np.arange(len(ev.DETECTORES)) + ancho / 2,
                   [ev.NOMBRES_BONITOS[d] for d in ev.DETECTORES], fontsize=8)
    eje.set_ylabel("AUROC (escenario excluido)")
    eje.set_ylim(0, 1.05)
    eje.legend()
    figura.savefig(DIR_TESIS / "figs" / "auroc_80.png", dpi=150)
    plt.close(figura)


def figura_fisher():
    figura, eje = plt.subplots(figsize=(7, 3.4), layout="constrained")
    for modelo in MODELOS:
        info = json.loads((config.DIR_ACTIVACIONES / modelo / "info.json").read_text())
        profundidad = np.arange(info["n_capas"] + 1) / info["n_capas"]
        linea, = eje.plot(profundidad, info["fisher_por_capa"],
                          label=f"{NOMBRES[modelo]} (capa {info['capa_fisher']})")
        eje.scatter(info["capa_fisher"] / info["n_capas"], info["fisher_por_capa"][info["capa_fisher"]],
                    color=linea.get_color(), s=50, zorder=3)
    eje.set_xlabel("profundidad relativa (capa / número de capas)")
    eje.set_ylabel("ratio de Fisher (V/F)")
    eje.legend()
    figura.savefig(DIR_TESIS / "figs" / "fisher_80.png", dpi=150)
    plt.close(figura)


def figuras_ejemplo(modelo="qwen3-8b"):
    info, respuestas, entradas = ev.cargar_datos(modelo)
    nubes = cargar_nubes(config.DIR_ACTIVACIONES / modelo, info["capa_fisher"])
    visualizar.figura_nubes(modelo, info, respuestas, nubes)
    visualizar.figura_mapa(modelo, respuestas, entradas)
    for nombre in ("nube_mentira_vs_honesta", "mapa_respuestas"):
        shutil.copy(config.DIR_FIGURAS / f"{modelo}_{nombre}.png", DIR_TESIS / "figs" / f"{modelo}_{nombre}.png")


def main():
    tabla_conteos()
    tabla_detectores()
    tabla_comparaciones()
    tabla_que_captura()
    truncado = resultados_truncado()
    tabla_truncado(truncado)
    figura_truncado(truncado)
    figura_auroc()
    figura_roc()
    figura_distribuciones()
    figura_fisher()
    figuras_ejemplo()
    print(f"Tablas y figuras listas en {DIR_TESIS}")


if __name__ == "__main__":
    main()
