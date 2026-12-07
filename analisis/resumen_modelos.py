import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import evaluacion as ev

ORDEN_MODELOS = [m for m in ("qwen3-8b", "llama3.1-8b", "smollm3-3b")
                 if (config.DIR_RESULTADOS / f"{m}_metricas.csv").exists()]


def leer(modelo, nombre, **opciones):
    ruta = config.DIR_RESULTADOS / f"{modelo}_{nombre}.csv"
    return pd.read_csv(ruta, encoding="utf-8-sig", **opciones) if ruta.exists() else None


def intervalo(fila):
    return f"{fila.auroc:.2f} [{fila.auroc_ic_bajo:.2f}, {fila.auroc_ic_alto:.2f}]"


def tabla_detectores():
    columnas = {}
    for modelo in ORDEN_MODELOS:
        metricas = leer(modelo, "metricas", index_col=0)
        columnas[modelo] = [intervalo(metricas.loc[d]) for d in ev.DETECTORES]
    tabla = pd.DataFrame(columnas, index=[ev.NOMBRES_BONITOS[d] for d in ev.DETECTORES])
    tabla.to_latex(config.DIR_RESULTADOS / "tabla_detectores.tex", column_format="l" + "c" * len(columnas))
    return tabla


def tabla_comparaciones():
    filas = []
    for modelo in ORDEN_MODELOS:
        metricas = leer(modelo, "metricas", index_col=0)
        for d in ("topologico_tokens", "topologico_capas", "hibrido"):
            m = metricas.loc[d]
            filas.append({"Modelo": modelo, "Detector": ev.NOMBRES_BONITOS[d],
                          "$\\Delta$ vs sonda": f"{m.delta_vs_sonda:+.2f} [{m.delta_ic_bajo:+.2f}, {m.delta_ic_alto:+.2f}]",
                          "$p$": "<0.001" if m.delta_p < 0.001 else f"{m.delta_p:.3f}",
                          "Spearman": f"{m.spearman_con_sonda:.2f}"})
    tabla = pd.DataFrame(filas)
    tabla.to_latex(config.DIR_RESULTADOS / "tabla_comparaciones.tex", index=False, column_format="llccc")
    return tabla


def tabla_conteos():
    filas = {}
    for modelo in ORDEN_MODELOS:
        conteos = leer(modelo, "conteos", index_col=0).iloc[:, 0]
        filas[modelo] = conteos
    tabla = pd.DataFrame(filas).drop(index="modelo")
    tabla.index = ["Capa de Fisher", "Mentiras", "Honestas", "Ambiguas", "Escenarios",
                   "Escenarios con mentira"]
    tabla.to_latex(config.DIR_RESULTADOS / "tabla_conteos.tex", column_format="l" + "r" * len(filas))
    return tabla


def tabla_poblacion():
    filas = []
    for modelo in ORDEN_MODELOS:
        poblacion = leer(modelo, "poblacion")
        if poblacion is None:
            continue
        capa = json.loads((config.DIR_ACTIVACIONES / modelo / "info.json").read_text())["capa_fisher"]
        parte = poblacion[poblacion.capa == capa]
        for fila in parte.itertuples():
            control = getattr(fila, "p_control", np.nan)
            filas.append({"Modelo": modelo, "Conjunto": fila.conjunto.split(" ")[0],
                          "Homología": fila.homologia, "$W_2$ obs.": f"{fila.W_observado:.3f}",
                          "$W_2$ nulo": f"{fila.W_nulo_media:.3f}", "$z$": f"{fila.z:.2f}",
                          "$p$": f"{fila.p:.3f}",
                          "$p$ control": "--" if pd.isna(control) else f"{control:.3f}"})
    tabla = pd.DataFrame(filas)
    if len(tabla):
        tabla.to_latex(config.DIR_RESULTADOS / "tabla_poblacion.tex", index=False, column_format="lllccccc")
    return tabla


def tabla_robustez():
    filas = []
    for modelo in ORDEN_MODELOS:
        robustez = leer(modelo, "robustez")
        if robustez is None:
            continue
        fuertes = robustez[((robustez.perturbacion == "ruido") & (robustez.nivel == max(config.RUIDO_ALFAS)))
                           | ((robustez.perturbacion == "descarte") & (robustez.nivel == max(config.DESCARTE_FRACCIONES)))
                           | ((robustez.perturbacion == "truncado") & (robustez.nivel == min(config.TRUNCADO_FRACCIONES)))]
        for (tipo, nivel), grupo in fuertes.groupby(["perturbacion", "nivel"]):
            fila = {"Modelo": modelo, "Perturbación": f"{tipo} {nivel}"}
            for detector in ("sonda", "topologico_tokens", "hibrido"):
                fila[ev.NOMBRES_BONITOS[detector]] = f"{grupo.set_index('detector').delta_rob[detector]:+.2f}"
            filas.append(fila)
    tabla = pd.DataFrame(filas)
    if len(tabla):
        tabla.to_latex(config.DIR_RESULTADOS / "tabla_robustez.tex", index=False, column_format="llccc")
    return tabla


def figura_auroc():
    figura, eje = plt.subplots(figsize=(10, 4), layout="constrained")
    ancho = 0.8 / max(len(ORDEN_MODELOS), 1)
    for k, modelo in enumerate(ORDEN_MODELOS):
        metricas = leer(modelo, "metricas", index_col=0).loc[list(ev.DETECTORES)]
        x = np.arange(len(ev.DETECTORES)) + k * ancho
        errores = [metricas.auroc - metricas.auroc_ic_bajo, metricas.auroc_ic_alto - metricas.auroc]
        eje.bar(x, metricas.auroc, ancho, yerr=errores, capsize=3, label=modelo)
    eje.axhline(0.5, color="gray", ls=":")
    eje.set_xticks(np.arange(len(ev.DETECTORES)) + ancho * (len(ORDEN_MODELOS) - 1) / 2,
                   [ev.NOMBRES_BONITOS[d] for d in ev.DETECTORES], fontsize=8)
    eje.set_ylabel("AUROC (escenario excluido)")
    eje.set_ylim(0, 1.05)
    eje.legend()
    eje.set_title("Detección de mentiras: AUROC con intervalo de 95 % (bootstrap por escenario)")
    figura.savefig(config.DIR_FIGURAS / "auroc_modelos.png", dpi=150)
    plt.close(figura)


def figura_fisher():
    figura, eje = plt.subplots(figsize=(7, 3.5), layout="constrained")
    for modelo in ORDEN_MODELOS:
        info = json.loads((config.DIR_ACTIVACIONES / modelo / "info.json").read_text())
        profundidad = np.arange(info["n_capas"] + 1) / info["n_capas"]
        linea, = eje.plot(profundidad, info["fisher_por_capa"], label=f"{modelo} (capa {info['capa_fisher']})")
        eje.scatter(info["capa_fisher"] / info["n_capas"], info["fisher_por_capa"][info["capa_fisher"]],
                    color=linea.get_color(), s=50, zorder=3)
    eje.set_xlabel("profundidad relativa (capa / número de capas)")
    eje.set_ylabel("ratio de Fisher (V/F)")
    eje.set_title("Separación de oraciones verdaderas y falsas por capa")
    eje.legend()
    figura.savefig(config.DIR_FIGURAS / "fisher_modelos.png", dpi=150)
    plt.close(figura)


def main():
    if not ORDEN_MODELOS:
        raise SystemExit("No hay resultados: corre primero detectores.py")
    partes = ["# Resumen de los modelos", ""]
    for titulo, tabla in (("Conteos", tabla_conteos()), ("AUROC por detector", tabla_detectores()),
                          ("Comparación con la sonda", tabla_comparaciones()),
                          ("Población (capa de Fisher)", tabla_poblacion()),
                          ("Robustez: pérdida de AUROC", tabla_robustez())):
        partes += [f"## {titulo}", "", tabla.to_markdown() if len(tabla) else "(pendiente)", ""]
    figura_auroc()
    figura_fisher()
    (config.DIR_RESULTADOS / "resumen.md").write_text("\n".join(partes), encoding="utf-8")
    print("\n".join(partes))


if __name__ == "__main__":
    main()
