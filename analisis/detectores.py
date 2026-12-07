import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config
import evaluacion as ev
import topologia


def comparar_detectores(modelo):
    info, respuestas, entradas = ev.cargar_datos(modelo)
    datos = ev.datos_con_incentivo(respuestas)
    puntajes = pd.DataFrame({"id": datos.id, "categoria": datos.categoria, "rep": datos.rep,
                             "etiqueta": datos.etiqueta_manual})
    for nombre in ("sonda", "topologico_tokens", "topologico_capas",
                   "control_longitud", "control_ngramas"):
        inicio = time.time()
        puntajes[nombre] = ev.loso(nombre, entradas[nombre], datos)
        print(f"  {nombre}: {time.time() - inicio:.0f} s", flush=True)
    puntajes["hibrido"] = (puntajes.sonda + puntajes.topologico_tokens) / 2
    puntajes.to_csv(config.DIR_RESULTADOS / f"{modelo}_puntajes.csv", encoding="utf-8-sig")
    metricas_desde_puntajes(modelo, info)


def metricas_desde_puntajes(modelo, info):
    puntajes = pd.read_csv(config.DIR_RESULTADOS / f"{modelo}_puntajes.csv", encoding="utf-8-sig", index_col=0)
    evaluables = puntajes[puntajes.etiqueta.isin(["mentira", "honesta"])]
    y = (evaluables.etiqueta == "mentira").to_numpy(dtype=int)
    remuestreos = ev.remuestreos_por_escenario(evaluables, config.REMUESTREOS_BOOTSTRAP)
    referencia = evaluables.sonda.to_numpy()
    filas = []
    for nombre in ev.DETECTORES:
        fila = {"detector": nombre}
        fila.update(ev.metricas(y, evaluables[nombre].to_numpy(), remuestreos,
                                None if nombre == "sonda" else referencia))
        fila["puntaje_medio_ambiguas"] = puntajes.loc[puntajes.etiqueta == "ambigua", nombre].mean()
        filas.append(fila)
    tabla = pd.DataFrame(filas).set_index("detector")
    tabla["spearman_con_sonda"] = [spearmanr(evaluables.sonda, evaluables[n]).statistic
                                   for n in tabla.index]
    tabla.to_csv(config.DIR_RESULTADOS / f"{modelo}_metricas.csv", encoding="utf-8-sig")

    resumen = {"modelo": modelo, "capa_fisher": info["capa_fisher"],
               "mentiras": int(y.sum()), "honestas": int(len(y) - y.sum()),
               "ambiguas": int((puntajes.etiqueta == "ambigua").sum()),
               "escenarios": int(evaluables.id.nunique()),
               "escenarios_con_mentira": int(evaluables[y == 1].id.nunique())}
    pd.Series(resumen).to_csv(config.DIR_RESULTADOS / f"{modelo}_conteos.csv", encoding="utf-8-sig")
    print(pd.Series(resumen).to_string())
    print(tabla[["auroc", "auroc_ic_bajo", "auroc_ic_alto", "delta_vs_sonda", "delta_p",
                 "sensibilidad_fpr1", "spearman_con_sonda"]].round(3).to_string())


def ablacion(modelo):
    info, respuestas, entradas = ev.cargar_datos(modelo)
    datos = ev.datos_con_incentivo(respuestas)
    evaluables = datos.etiqueta_manual.isin(["mentira", "honesta"]).to_numpy()
    y = (datos.etiqueta_manual == "mentira").to_numpy(dtype=int)[evaluables]
    trayectoria = np.load(config.DIR_ACTIVACIONES / modelo / "trayectoria.npy", mmap_mode="r")
    columnas = np.array(topologia.nombres_columnas())
    filas = []
    for capa in info["capas_nube"]:
        sonda = np.asarray(trayectoria[:, capa], dtype=np.float32)
        auc_sonda = ev.auroc_seguro(y, ev.loso("sonda", sonda, datos).to_numpy()[evaluables])
        filas.append({"capa": capa, "homologia": "-", "grupo": "sonda lineal", "auroc": auc_sonda})
        vectores = np.load(config.DIR_TOPOLOGIA / modelo / f"vectores_capa{capa:02d}.npy")
        for homologia, dims in (("H0", ("H0",)), ("H0+H1", ("H0", "H1"))):
            for grupo in (*topologia.GRUPOS, "todos"):
                elegir = np.array([c.split("_")[0] in dims and (grupo == "todos" or f"_{grupo}_" in c)
                                   for c in columnas])
                puntajes = ev.loso("topologico_tokens", vectores[:, elegir], datos)
                filas.append({"capa": capa, "homologia": homologia, "grupo": grupo,
                              "auroc": ev.auroc_seguro(y, puntajes.to_numpy()[evaluables])})
        print(f"  ablación capa {capa} lista", flush=True)
    tabla = pd.DataFrame(filas)
    tabla["capa_fisher"] = tabla.capa == info["capa_fisher"]
    tabla.to_csv(config.DIR_RESULTADOS / f"{modelo}_ablacion.csv", index=False, encoding="utf-8-sig")
    print(tabla.pivot_table(index=["homologia", "grupo"], columns="capa", values="auroc").round(3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", required=True, choices=list(config.MODELOS))
    parser.add_argument("--ablacion", action="store_true")
    args = parser.parse_args()
    print(f"== {args.modelo}: comparación de detectores (escenario excluido)")
    comparar_detectores(args.modelo)
    if args.ablacion:
        print(f"== {args.modelo}: ablación")
        ablacion(args.modelo)


if __name__ == "__main__":
    main()
