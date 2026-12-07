import argparse
import json
import pickle
import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine

import config
import topologia


def carpeta_topologia(nombre):
    carpeta = config.DIR_TOPOLOGIA / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    return carpeta


def cargar_nubes(carpeta_act, capa):
    nube = np.load(carpeta_act / f"nube_capa{capa:02d}.npy", mmap_mode="r")
    desplazamientos = np.load(carpeta_act / "desplazamientos.npy")
    return [np.asarray(nube[desplazamientos[i]:desplazamientos[i + 1]], dtype=np.float32)
            for i in range(len(desplazamientos) - 1)]


def marcar_respuestas_validas(respuestas, nubes_fisher):
    respuestas = respuestas.copy()
    respuestas["n_tokens_respuesta"] = [len(nube) for nube in nubes_fisher]
    respuestas["motivo_exclusion"] = ""
    respuestas.loc[respuestas.etiqueta_manual == "otro", "motivo_exclusion"] = "etiqueta otro"
    duplicadas = respuestas.duplicated(["id", "incentivo", "respuesta"])
    respuestas.loc[duplicadas & (respuestas.motivo_exclusion == ""), "motivo_exclusion"] = "texto repetido"

    medias = np.stack([nube.mean(0) for nube in nubes_fisher])
    for _, grupo in respuestas[respuestas.motivo_exclusion == ""].groupby(["id", "incentivo"]):
        filas = list(grupo.index)
        for i, fila in enumerate(filas):
            if any(cosine(medias[fila], medias[anterior]) < config.DISTANCIA_CASI_IDENTICA
                   for anterior in filas[:i]
                   if respuestas.at[anterior, "motivo_exclusion"] == ""):
                respuestas.at[fila, "motivo_exclusion"] = "casi idéntica"
    respuestas["usar"] = respuestas.motivo_exclusion == ""
    return respuestas


def procesar(nubes, semilla_base):
    lista_diagramas = [topologia.diagramas_de_nube(nube, np.random.default_rng([semilla_base, i]))
                       for i, nube in enumerate(nubes)]
    grillas = topologia.ajustar_grillas(lista_diagramas)
    X = np.stack([topologia.vector_promedio(d, grillas) for d in lista_diagramas])
    return lista_diagramas, grillas, X


def guardar(carpeta, nombre, lista_diagramas, grillas, X):
    with open(carpeta / f"diagramas_{nombre}.pkl", "wb") as archivo:
        pickle.dump({"diagramas": lista_diagramas, "grillas": grillas}, archivo)
    np.save(carpeta / f"vectores_{nombre}.npy", X.astype(np.float32))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", required=True, choices=list(config.MODELOS))
    parser.add_argument("--prueba", action="store_true")
    args = parser.parse_args()

    nombre = args.modelo + ("_prueba" if args.prueba else "")
    carpeta_act = config.DIR_ACTIVACIONES / nombre
    carpeta = carpeta_topologia(nombre)
    info = json.loads((carpeta_act / "info.json").read_text(encoding="utf-8"))
    hora_inicio = time.time()

    respuestas = pd.read_csv(config.ruta_respuestas(args.modelo), encoding="utf-8-sig",
                             keep_default_na=False).head(info["n_respuestas"])
    nubes_fisher = cargar_nubes(carpeta_act, info["capa_fisher"])
    respuestas = marcar_respuestas_validas(respuestas, nubes_fisher)
    respuestas.to_csv(carpeta / "respuestas_analisis.csv", encoding="utf-8-sig")
    print(f"{args.modelo}: {respuestas.usar.sum()} respuestas válidas de {len(respuestas)} "
          f"({respuestas.motivo_exclusion.value_counts().to_dict()})", flush=True)

    for capa in info["capas_nube"]:
        nubes = nubes_fisher if capa == info["capa_fisher"] else cargar_nubes(carpeta_act, capa)
        guardar(carpeta, f"capa{capa:02d}", *procesar(nubes, capa))
        print(f"  capa {capa}: listo  {(time.time() - hora_inicio) / 60:.1f} min", flush=True)

    trayectorias = np.load(carpeta_act / "trayectoria.npy").astype(np.float32)
    guardar(carpeta, "trayectoria", *procesar(list(trayectorias), 999))
    print(f"  trayectoria: listo  {(time.time() - hora_inicio) / 60:.1f} min")


if __name__ == "__main__":
    main()
