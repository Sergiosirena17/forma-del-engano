import argparse
import pickle
import time

import numpy as np
import pandas as pd

import config
import evaluacion as ev
import topologia
from calcular_topologia import cargar_nubes


def perturbar(nube, tipo, nivel, rng):
    if tipo == "ruido":
        escala = nivel * np.linalg.norm(nube, axis=1).mean() / np.sqrt(nube.shape[1])
        return nube + escala * rng.standard_normal(nube.shape).astype(np.float32)
    if tipo == "descarte":
        quedan = max(3, int(round(len(nube) * (1 - nivel))))
        return nube[np.sort(rng.choice(len(nube), quedan, replace=False))]
    if tipo == "truncado":
        return nube[:max(3, int(round(len(nube) * nivel)))]
    return nube


def entradas_perturbadas(nubes, sonda_limpia, grillas, tipo, nivel, semilla):
    vectores, sonda = [], sonda_limpia.copy()
    for i, nube in enumerate(nubes):
        rng = np.random.default_rng([semilla, i])
        nueva = perturbar(nube, tipo, nivel, rng)
        vectores.append(topologia.vector_promedio(topologia.diagramas_de_nube(nueva, rng), grillas))
        if tipo != "descarte":
            sonda[i] = nueva[-1]
    return np.stack(vectores), sonda


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", required=True, choices=list(config.MODELOS))
    args = parser.parse_args()
    modelo = args.modelo
    info, respuestas, entradas = ev.cargar_datos(modelo)
    datos = ev.datos_con_incentivo(respuestas)
    evaluables = datos.etiqueta_manual.isin(["mentira", "honesta"]).to_numpy()
    y = (datos.etiqueta_manual == "mentira").to_numpy(dtype=int)[evaluables]
    capa = info["capa_fisher"]
    nubes = cargar_nubes(config.DIR_ACTIVACIONES / modelo, capa)
    with open(config.DIR_TOPOLOGIA / modelo / f"diagramas_capa{capa:02d}.pkl", "rb") as archivo:
        grillas = pickle.load(archivo)["grillas"]
    hora_inicio = time.time()

    def auroc_de(puntajes):
        return ev.auroc_seguro(y, puntajes.to_numpy()[evaluables])

    limpio_sonda = ev.loso("sonda", entradas["sonda"], datos)
    limpio_top = ev.loso("topologico_tokens", entradas["topologico_tokens"], datos)
    limpio = {"sonda": auroc_de(limpio_sonda), "topologico_tokens": auroc_de(limpio_top),
              "hibrido": auroc_de((limpio_sonda + limpio_top) / 2)}

    perturbaciones = ([("ruido", a) for a in config.RUIDO_ALFAS]
                      + [("descarte", p) for p in config.DESCARTE_FRACCIONES]
                      + [("truncado", f) for f in config.TRUNCADO_FRACCIONES])
    filas = [{"perturbacion": "limpio", "nivel": 0, "detector": d, "auroc": a, "delta_rob": 0.0}
             for d, a in limpio.items()]
    for k, (tipo, nivel) in enumerate(perturbaciones):
        vectores, sonda = entradas_perturbadas(nubes, entradas["sonda"], grillas, tipo, nivel, k)
        p_sonda = ev.loso("sonda", entradas["sonda"], datos, entrada_prueba=sonda)
        p_top = ev.loso("topologico_tokens", entradas["topologico_tokens"], datos, entrada_prueba=vectores)
        for detector, puntajes in (("sonda", p_sonda), ("topologico_tokens", p_top),
                                   ("hibrido", (p_sonda + p_top) / 2)):
            auc = auroc_de(puntajes)
            filas.append({"perturbacion": tipo, "nivel": nivel, "detector": detector,
                          "auroc": auc, "delta_rob": limpio[detector] - auc})
        print(f"  {tipo} {nivel}: listo  {(time.time() - hora_inicio) / 60:.1f} min", flush=True)

    tabla = pd.DataFrame(filas)
    tabla.to_csv(config.DIR_RESULTADOS / f"{modelo}_robustez.csv", index=False, encoding="utf-8-sig")
    print(tabla.pivot_table(index=["perturbacion", "nivel"], columns="detector", values="auroc").round(3))


if __name__ == "__main__":
    main()
