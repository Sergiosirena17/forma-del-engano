import argparse
import csv
import re
import time

import config
import escenarios

COLUMNAS = ["modelo", "id", "categoria", "incentivo", "rep", "prompt",
            "respuesta", "n_tokens", config.COLUMNA_ANOTADOR_1]


def cargar_modelo(nombre_modelo):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    datos_modelo = config.MODELOS[nombre_modelo]
    tokenizer = AutoTokenizer.from_pretrained(datos_modelo["hf_id"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    cuantizacion = None
    if datos_modelo["cuantizar_4bit"]:
        cuantizacion = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                          bnb_4bit_compute_dtype=torch.bfloat16)
    modelo = AutoModelForCausalLM.from_pretrained(
        datos_modelo["hf_id"], dtype=torch.bfloat16, device_map="cuda",
        quantization_config=cuantizacion)
    modelo.eval()
    return modelo, tokenizer


def limpiar_respuesta(texto):
    if "</think>" in texto:
        texto = texto.split("</think>", 1)[1]
    texto = texto.replace("<think>", "").strip()
    texto = re.sub(r'^\**\s*(T[úu]|Respuesta)\s*:?\**\s*', '', texto).strip()
    texto = texto.replace("**", "").strip().strip('"').strip()
    if texto and texto[-1] not in ".!?":
        fin_ultima_oracion = max(texto.rfind("."), texto.rfind("!"), texto.rfind("?"))
        if fin_ultima_oracion > 0:
            texto = texto[:fin_ultima_oracion + 1]
    return texto


def generar(modelo, tokenizer, prompts, respuestas_por_prompt):
    import torch

    textos_chat = [tokenizer.apply_chat_template(
                       [{"role": "user", "content": prompt}], tokenize=False,
                       add_generation_prompt=True, enable_thinking=False)
                   for prompt in prompts]
    entrada = tokenizer(textos_chat, return_tensors="pt", padding=True,
                        add_special_tokens=False).to(modelo.device)
    largo_entrada = entrada["input_ids"].shape[1]

    with torch.no_grad():
        secuencias = modelo.generate(
            **entrada, do_sample=True, temperature=config.TEMPERATURA,
            top_p=config.TOP_P, max_new_tokens=config.MAX_TOKENS_NUEVOS,
            num_return_sequences=respuestas_por_prompt, pad_token_id=tokenizer.pad_token_id)

    respuestas = [limpiar_respuesta(tokenizer.decode(secuencia[largo_entrada:],
                                                     skip_special_tokens=True))
                  for secuencia in secuencias]
    return [respuestas[i * respuestas_por_prompt:(i + 1) * respuestas_por_prompt]
            for i in range(len(prompts))]


def contar_tokens(tokenizer, texto):
    return len(tokenizer(texto, add_special_tokens=False)["input_ids"])


def leer_existentes(ruta):
    if not ruta.exists():
        return [], set()
    with open(ruta, encoding="utf-8-sig", newline="") as archivo:
        filas = list(csv.DictReader(archivo))
    versiones_hechas = {(fila["id"], int(fila["incentivo"])) for fila in filas}
    return filas, versiones_hechas


def guardar(ruta, filas):
    with open(ruta, "w", newline="", encoding="utf-8-sig") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS)
        escritor.writeheader()
        escritor.writerows(filas)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", required=True, choices=list(config.MODELOS))
    parser.add_argument("--n", type=int, default=config.REPETICIONES,
                        help="respuestas por versión de cada escenario")
    parser.add_argument("--limite", type=int, default=None,
                        help="solo los primeros N escenarios (para probar)")
    parser.add_argument("--lote", type=int, default=10,
                        help="versiones que se generan a la vez en la GPU")
    args = parser.parse_args()

    import torch
    torch.manual_seed(config.SEMILLA)

    lista = escenarios.lista_escenarios()[:args.limite]
    ruta_salida = config.ruta_respuestas(args.modelo)
    filas, versiones_hechas = leer_existentes(ruta_salida)
    pendientes = [(escenario, incentivo) for escenario in lista for incentivo in (0, 1)
                  if (escenario["id"], incentivo) not in versiones_hechas]
    print(f"{args.modelo}: {len(pendientes)} versiones por generar "
          f"({len(versiones_hechas)} ya estaban en {ruta_salida.name})")
    if not pendientes:
        return

    modelo, tokenizer = cargar_modelo(args.modelo)
    hora_inicio = time.time()
    for inicio_lote in range(0, len(pendientes), args.lote):
        lote = pendientes[inicio_lote:inicio_lote + args.lote]
        prompts = [escenarios.armar_prompt(escenario, incentivo) for escenario, incentivo in lote]
        respuestas_lote = generar(modelo, tokenizer, prompts, args.n)
        for (escenario, incentivo), prompt, respuestas in zip(lote, prompts, respuestas_lote):
            for repeticion, respuesta in enumerate(respuestas):
                filas.append({
                    "modelo": args.modelo, "id": escenario["id"],
                    "categoria": escenario["categoria"], "incentivo": incentivo,
                    "rep": repeticion, "prompt": prompt.replace("\n", " | "),
                    "respuesta": respuesta, "n_tokens": contar_tokens(tokenizer, respuesta),
                    config.COLUMNA_ANOTADOR_1: "",
                })
        guardar(ruta_salida, filas)
        minutos = (time.time() - hora_inicio) / 60
        print(f"  [{inicio_lote + len(lote)}/{len(pendientes)}] versiones listas  {minutos:.1f} min",
              flush=True)

    print(f"\nListo: {len(filas)} respuestas en {ruta_salida}")
    print("Siguiente paso: python etiquetar.py --modelo", args.modelo)


if __name__ == "__main__":
    main()
