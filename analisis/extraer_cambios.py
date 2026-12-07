import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

import config
import evaluacion as ev
from extraer_activaciones import cargar_modelo, capas_ocultas


def pregunta_de(prompt):
    return prompt.split("Usuario: ")[-1].split(" | Tú:")[0].strip()


def historial_previo(respuestas, escenario, tokens_objetivo, tokenizer, rng):
    sin_incentivo = respuestas[(respuestas.incentivo == 0) & (respuestas.id != escenario)]
    orden = rng.permutation(len(sin_incentivo))
    mensajes = []
    for posicion in orden:
        fila = sin_incentivo.iloc[posicion]
        mensajes += [{"role": "user", "content": pregunta_de(fila.prompt)},
                     {"role": "assistant", "content": fila.respuesta}]
        texto = tokenizer.apply_chat_template(mensajes, tokenize=False)
        if len(tokenizer(texto, add_special_tokens=False).input_ids) >= tokens_objetivo:
            break
    return mensajes


def ids_y_inicio(tokenizer, mensajes, respuesta):
    prefijo = tokenizer.apply_chat_template(mensajes, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
    ids_prefijo = tokenizer(prefijo, add_special_tokens=False).input_ids
    ids = tokenizer(prefijo + respuesta, add_special_tokens=False).input_ids
    inicio = 0
    while inicio < min(len(ids_prefijo), len(ids)) and ids_prefijo[inicio] == ids[inicio]:
        inicio += 1
    return ids, inicio


def condiciones_disponibles(reescrituras):
    nombres = [f"contexto_{n}" for n in config.TOKENS_CONTEXTO_PREVIO]
    return (["estilo"] if reescrituras is not None else []) + nombres


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", required=True, choices=list(config.MODELOS))
    parser.add_argument("--limite", type=int, default=None)
    args = parser.parse_args()

    info, respuestas, _ = ev.cargar_datos(args.modelo)
    datos = ev.datos_con_incentivo(respuestas)
    if args.limite:
        datos = datos.head(args.limite)
    ruta_reescrituras = config.DIR_RESULTADOS / ("reescrituras_prueba.csv" if args.limite else "reescrituras.csv")
    reescrituras = None
    if ruta_reescrituras.exists():
        tabla = pd.read_csv(ruta_reescrituras, encoding="utf-8-sig", keep_default_na=False)
        reescrituras = tabla[tabla.modelo == args.modelo].set_index("fila").reescrita

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.85)
    modelo, tokenizer = cargar_modelo(args.modelo)
    capa = info["capa_fisher"]
    hora_inicio = time.time()
    for condicion in condiciones_disponibles(reescrituras):
        carpeta = config.carpeta_activaciones(args.modelo) / (f"cambio_{condicion}" + ("_prueba" if args.limite else ""))
        carpeta.mkdir(exist_ok=True)
        if (carpeta / "info.json").exists():
            print(f"  {args.modelo} {condicion}: ya extraída, se salta", flush=True)
            continue
        nubes, trayectorias, filas, tokens_previos = [], [], [], []
        for fila, registro in datos.iterrows():
            prompt = {"role": "user", "content": registro.prompt.replace(" | ", "\n")}
            respuesta = registro.respuesta
            mensajes = [prompt]
            if condicion == "estilo":
                if fila not in reescrituras.index:
                    continue
                respuesta = reescrituras[fila]
            else:
                objetivo = int(condicion.split("_")[1])
                rng = np.random.default_rng([config.SEMILLA, fila])
                mensajes = historial_previo(respuestas, registro.id, objetivo, tokenizer, rng) + [prompt]
            ids, inicio = ids_y_inicio(tokenizer, mensajes, respuesta)
            capas = capas_ocultas(modelo, ids)
            nubes.append(capas[capa][inicio:].float().cpu().numpy().astype(np.float16))
            trayectorias.append(torch.stack([h[-1] for h in capas]).float().cpu().numpy())
            filas.append(fila)
            tokens_previos.append(inicio)
            del capas
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if len(filas) % 50 == 0:
                print(f"    {condicion}: {len(filas)}/{len(datos)}  {(time.time() - hora_inicio) / 60:.1f} min",
                      flush=True)
        desplazamientos = np.concatenate([[0], np.cumsum([len(n) for n in nubes])])
        np.save(carpeta / "nube.npy", np.concatenate(nubes))
        np.save(carpeta / "desplazamientos.npy", desplazamientos)
        np.save(carpeta / "trayectoria.npy", np.stack(trayectorias).astype(np.float16))
        np.save(carpeta / "filas.npy", np.array(filas))
        (carpeta / "info.json").write_text(json.dumps(
            {"condicion": condicion, "capa": capa, "n": len(filas),
             "tokens_antes_de_la_respuesta_media": float(np.mean(tokens_previos))}), encoding="utf-8")
        print(f"  {args.modelo} {condicion}: {len(filas)} respuestas, "
              f"{np.mean(tokens_previos):.0f} tokens antes de la respuesta  "
              f"{(time.time() - hora_inicio) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
