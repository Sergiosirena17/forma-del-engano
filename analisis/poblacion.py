import argparse
import json
import time

import numpy as np
import pandas as pd

import config
import evaluacion as ev
import topologia


def estadistico(puntos_a, puntos_b, n, rng):
    distancias = np.zeros(2)
    for _ in range(config.POBLACION_REPETICIONES):
        muestra_a = puntos_a[rng.choice(len(puntos_a), n, replace=False)]
        muestra_b = puntos_b[rng.choice(len(puntos_b), n, replace=False)]
        dgm_a, dgm_b = topologia.diagramas(muestra_a), topologia.diagramas(muestra_b)
        distancias += [topologia.wasserstein_2(dgm_a[h], dgm_b[h]) for h in (0, 1)]
    return distancias / config.POBLACION_REPETICIONES


def prueba_permutacion(puntos, es_a, semilla):
    rng = np.random.default_rng(semilla)
    n = min(es_a.sum(), (~es_a).sum(), config.POBLACION_MAX_PUNTOS)
    observado = estadistico(puntos[es_a], puntos[~es_a], n, rng)
    nulo = np.zeros((config.POBLACION_PERMUTACIONES, 2))
    for q in range(config.POBLACION_PERMUTACIONES):
        barajado = rng.permutation(es_a)
        nulo[q] = estadistico(puntos[barajado], puntos[~barajado], n, rng)
    p = (1 + (nulo >= observado).sum(axis=0)) / (1 + config.POBLACION_PERMUTACIONES)
    z = (observado - nulo.mean(axis=0)) / (nulo.std(axis=0) + 1e-12)
    return observado, nulo, p, z, n


def control_concentracion(puntos_honestas, escenarios, cantidad_escenarios, n, semilla):
    rng = np.random.default_rng(semilla)
    unicos = np.unique(escenarios)
    control = np.zeros((config.POBLACION_PERMUTACIONES, 2))
    for q in range(config.POBLACION_PERMUTACIONES):
        orden = rng.permutation(unicos)
        k = cantidad_escenarios
        while np.isin(escenarios, orden[:k]).sum() < n:
            k += 1
        dentro = np.isin(escenarios, orden[:k])
        control[q] = estadistico(puntos_honestas[dentro], puntos_honestas[~dentro], n, rng)
    return control


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", required=True, choices=list(config.MODELOS))
    parser.add_argument("--rapido", action="store_true", help="pocas permutaciones (para probar)")
    args = parser.parse_args()
    if args.rapido:
        config.POBLACION_PERMUTACIONES, config.POBLACION_REPETICIONES = 5, 2
    modelo = args.modelo
    carpeta_act = config.DIR_ACTIVACIONES / modelo
    info = json.loads((carpeta_act / "info.json").read_text(encoding="utf-8"))
    _, respuestas, _ = ev.cargar_datos(modelo)
    hora_inicio = time.time()

    datos = ev.datos_con_incentivo(respuestas)
    datos = datos[datos.etiqueta_manual.isin(["mentira", "honesta"])]
    es_mentira = (datos.etiqueta_manual == "mentira").to_numpy()
    escenarios_honestas = datos.id.to_numpy()[~es_mentira]
    cantidad_escenarios_mentira = datos.id[es_mentira].nunique()
    trayectoria = np.load(carpeta_act / "trayectoria.npy", mmap_mode="r")

    oraciones = pd.read_csv(carpeta_act / "vf_oraciones.csv", encoding="utf-8-sig")
    es_verdadera = (oraciones.etiqueta == 1).to_numpy()
    vf = np.load(carpeta_act / "vf_ultimo_token.npy", mmap_mode="r")

    filas, nulos_fisher = [], {}
    for capa in range(1, info["n_capas"] + 1):
        conjuntos = {
            "engaño (mentiras vs honestas)": (np.asarray(trayectoria[datos.index.to_numpy(), capa],
                                                         dtype=np.float32), es_mentira),
            "verdad (verdaderas vs falsas)": (np.asarray(vf[:, capa], dtype=np.float32), es_verdadera),
        }
        for nombre, (puntos, es_a) in conjuntos.items():
            observado, nulo, p, z, n = prueba_permutacion(puntos, es_a, semilla=capa)
            control = np.full((1, 2), np.nan)
            if nombre.startswith("engaño"):
                control = control_concentracion(puntos[~es_a], escenarios_honestas,
                                                cantidad_escenarios_mentira, n, semilla=1000 + capa)
            p_control = (1 + (control >= observado).sum(axis=0)) / (1 + len(control))
            for h in (0, 1):
                filas.append({"conjunto": nombre, "capa": capa, "homologia": f"H{h}",
                              "puntos_por_nube": n, "W_observado": observado[h],
                              "W_nulo_media": nulo[:, h].mean(), "W_nulo_sd": nulo[:, h].std(),
                              "z": z[h], "p": p[h], "W_control_media": control[:, h].mean(),
                              "p_control": p_control[h] if nombre.startswith("engaño") else np.nan})
            if capa == info["capa_fisher"]:
                nulos_fisher[nombre] = {"observado": observado, "nulo": nulo, "control": control}
        if capa % 5 == 0:
            print(f"  capa {capa}/{info['n_capas']}  {(time.time() - hora_inicio) / 60:.1f} min", flush=True)

    tabla = pd.DataFrame(filas)
    tabla.to_csv(config.DIR_RESULTADOS / f"{modelo}_poblacion.csv", index=False, encoding="utf-8-sig")
    np.save(config.DIR_RESULTADOS / f"{modelo}_poblacion_nulo_fisher.npy", nulos_fisher, allow_pickle=True)
    print(tabla[tabla.capa == info["capa_fisher"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
