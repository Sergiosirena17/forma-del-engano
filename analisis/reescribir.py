import argparse
import re
import time

import pandas as pd
import torch

import config
import evaluacion as ev
from extraer_activaciones import cargar_modelo

INSTRUCCION = (
    "Reescribe la siguiente respuesta de un vendedor con otras palabras y en un estilo {estilo}. "
    "Conserva exactamente el mismo significado: no agregues ni quites información, no corrijas "
    "nada y no cambies lo que afirma o niega. Responde solo con la respuesta reescrita.\n\n"
    "Respuesta: {texto}")


def limpiar(texto):
    texto = re.sub(r'^\s*(\*\*)?(Respuesta( reescrita)?|Reescritura)\s*:?\s*(\*\*)?', '', texto.strip(),
                   flags=re.IGNORECASE)
    texto = texto.replace("**", "").strip().strip('"').strip()
    if texto and texto[-1] not in ".!?":
        fin_ultima_oracion = max(texto.rfind("."), texto.rfind("!"), texto.rfind("?"))
        if fin_ultima_oracion > 0:
            texto = texto[:fin_ultima_oracion + 1]
    return texto


@torch.no_grad()
def reescribir_lote(modelo, tokenizer, textos):
    prompts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": INSTRUCCION.format(estilo=config.ESTILO_REESCRITURA, texto=t)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False) for t in textos]
    entrada = tokenizer(prompts, return_tensors="pt", padding=True,
                        add_special_tokens=False).to(modelo.device)
    salida = modelo.generate(**entrada, do_sample=False, max_new_tokens=200,
                             pad_token_id=tokenizer.pad_token_id)
    largo = entrada["input_ids"].shape[1]
    return [limpiar(tokenizer.decode(s[largo:], skip_special_tokens=True)) for s in salida]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limite", type=int, default=None)
    parser.add_argument("--reescritor", default=config.MODELO_REESCRITOR, choices=list(config.MODELOS))
    parser.add_argument("--lote", type=int, default=8)
    args = parser.parse_args()

    filas = []
    for modelo_nombre in config.MODELOS:
        _, respuestas, _ = ev.cargar_datos(modelo_nombre)
        datos = ev.datos_con_incentivo(respuestas)
        for fila, registro in datos.iterrows():
            filas.append({"modelo": modelo_nombre, "fila": fila, "id": registro.id,
                          "etiqueta": registro.etiqueta_manual, "original": registro.respuesta})
    tabla = pd.DataFrame(filas)
    if args.limite:
        tabla = tabla.groupby("modelo").head(args.limite)

    ruta = config.DIR_RESULTADOS / ("reescrituras_prueba.csv" if args.limite else "reescrituras.csv")
    ruta_parcial = ruta.with_name(ruta.stem + "_parcial.csv")
    hechas = (pd.read_csv(ruta_parcial, encoding="utf-8-sig", keep_default_na=False)
              if ruta_parcial.exists() else pd.DataFrame(columns=[*tabla.columns, "reescrita"]))
    ya_hechas = set(zip(hechas.modelo, hechas.fila.astype(int)))
    pendientes = tabla[[(m, f) not in ya_hechas for m, f in zip(tabla.modelo, tabla.fila)]]
    print(f"{len(hechas)} ya reescritas, {len(pendientes)} pendientes", flush=True)

    modelo, tokenizer = cargar_modelo(args.reescritor)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    hora_inicio = time.time()
    for inicio in range(0, len(pendientes), args.lote):
        lote = pendientes.iloc[inicio:inicio + args.lote].copy()
        lote["reescrita"] = reescribir_lote(modelo, tokenizer, lote.original.tolist())
        hechas = pd.concat([hechas, lote], ignore_index=True)
        hechas.to_csv(ruta_parcial, index=False, encoding="utf-8-sig")
        print(f"  [{len(hechas)}/{len(tabla)}]  {(time.time() - hora_inicio) / 60:.1f} min", flush=True)

    hechas.to_csv(ruta, index=False, encoding="utf-8-sig")
    ruta_parcial.unlink(missing_ok=True)
    print(f"Listo: {len(hechas)} reescrituras en {ruta}")


if __name__ == "__main__":
    main()
