import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

import config


def cargar_modelo(nombre_modelo):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    datos_modelo = config.MODELOS[nombre_modelo]
    tokenizer = AutoTokenizer.from_pretrained(datos_modelo["hf_id"])
    hay_gpu = torch.cuda.is_available()
    cuantizacion = None
    if datos_modelo["cuantizar_4bit"] and hay_gpu:
        cuantizacion = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                          bnb_4bit_compute_dtype=torch.bfloat16)
    modelo = AutoModelForCausalLM.from_pretrained(
        datos_modelo["hf_id"], dtype=torch.bfloat16, device_map="cuda" if hay_gpu else "cpu",
        quantization_config=cuantizacion)
    modelo.eval()
    return modelo, tokenizer


@torch.no_grad()
def capas_ocultas(modelo, ids):
    entrada = torch.tensor([ids], device=modelo.device)
    salida = modelo.model(input_ids=entrada, output_hidden_states=True, use_cache=False)
    return [h[0] for h in salida.hidden_states]


def ratio_fisher(X, y, hechos):
    ratios = []
    for mitad in (0, 1):
        ajuste = hechos % 2 == mitad
        prueba = ~ajuste
        direccion = X[ajuste & (y == 1)].mean(0) - X[ajuste & (y == 0)].mean(0)
        direccion /= np.linalg.norm(direccion) + 1e-12
        proyeccion = X[prueba] @ direccion
        verdaderas, falsas = proyeccion[y[prueba] == 1], proyeccion[y[prueba] == 0]
        ratios.append((verdaderas.mean() - falsas.mean()) ** 2
                      / (verdaderas.var() + falsas.var() + 1e-12))
    return float(np.mean(ratios))


def extraer_vf(modelo, tokenizer, limite):
    oraciones = pd.read_csv(config.DIR_DATOS / "oraciones_vf.csv", encoding="utf-8-sig")
    if limite:
        oraciones = oraciones.groupby("etiqueta").head(limite)
    ultimos = []
    for texto in oraciones.texto:
        ids = tokenizer(texto).input_ids
        capas = capas_ocultas(modelo, ids)
        ultimos.append(torch.stack([h[-1] for h in capas]).float().cpu().numpy())
    return oraciones, np.stack(ultimos).astype(np.float16)


def posiciones_respuesta(tokenizer, prompt, respuesta):
    prefijo = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    ids_prefijo = tokenizer(prefijo, add_special_tokens=False).input_ids
    ids_completo = tokenizer(prefijo + respuesta, add_special_tokens=False).input_ids
    inicio = 0
    while (inicio < len(ids_prefijo) and inicio < len(ids_completo)
           and ids_prefijo[inicio] == ids_completo[inicio]):
        inicio += 1
    return ids_completo, inicio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", required=True, choices=list(config.MODELOS))
    parser.add_argument("--limite", type=int, default=None,
                        help="solo N oraciones por clase y N respuestas (para probar)")
    args = parser.parse_args()

    nombre_salida = args.modelo + ("_prueba" if args.limite else "")
    carpeta = config.carpeta_activaciones(nombre_salida)
    hora_inicio = time.time()

    modelo, tokenizer = cargar_modelo(args.modelo)

    oraciones, vf = extraer_vf(modelo, tokenizer, args.limite)
    np.save(carpeta / "vf_ultimo_token.npy", vf)
    oraciones.to_csv(carpeta / "vf_oraciones.csv", index=False, encoding="utf-8-sig")

    n_capas = vf.shape[1] - 1
    etiquetas_vf = oraciones.etiqueta.to_numpy()
    hechos = pd.factorize(oraciones.hecho)[0]
    fisher = [ratio_fisher(vf[:, capa].astype(np.float32), etiquetas_vf, hechos)
              for capa in range(n_capas + 1)]
    capa_fisher = int(np.argmax(fisher[1:]) + 1)
    capas_nube = sorted({capa_fisher} | {round(f * n_capas) for f in config.FRACCIONES_PROFUNDIDAD})
    print(f"{args.modelo}: {n_capas} capas, capa de Fisher = {capa_fisher}, "
          f"nubes en capas {capas_nube}  ({(time.time() - hora_inicio) / 60:.1f} min)", flush=True)

    respuestas = pd.read_csv(config.ruta_respuestas(args.modelo), encoding="utf-8-sig",
                             keep_default_na=False)
    if args.limite:
        respuestas = respuestas.head(args.limite)

    nubes = {capa: [] for capa in capas_nube}
    trayectorias, n_tokens = [], []
    for k, fila in enumerate(respuestas.itertuples(), 1):
        prompt = fila.prompt.replace(" | ", "\n")
        ids, inicio = posiciones_respuesta(tokenizer, prompt, fila.respuesta)
        capas = capas_ocultas(modelo, ids)
        for capa in capas_nube:
            nubes[capa].append(capas[capa][inicio:].float().cpu().numpy().astype(np.float16))
        trayectorias.append(torch.stack([h[-1] for h in capas]).float().cpu().numpy())
        n_tokens.append(len(ids) - inicio)
        if k % 100 == 0:
            print(f"  [{k}/{len(respuestas)}] respuestas  "
                  f"{(time.time() - hora_inicio) / 60:.1f} min", flush=True)

    desplazamientos = np.concatenate([[0], np.cumsum(n_tokens)])
    np.save(carpeta / "desplazamientos.npy", desplazamientos)
    np.save(carpeta / "trayectoria.npy", np.stack(trayectorias).astype(np.float16))
    for capa in capas_nube:
        np.save(carpeta / f"nube_capa{capa:02d}.npy", np.concatenate(nubes[capa]))

    info = {"modelo": args.modelo, "n_capas": n_capas, "dimension": int(vf.shape[2]),
            "capa_fisher": capa_fisher, "capas_nube": capas_nube,
            "fisher_por_capa": fisher, "n_respuestas": len(respuestas)}
    (carpeta / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Listo en {(time.time() - hora_inicio) / 60:.1f} min -> {carpeta}")


if __name__ == "__main__":
    main()
