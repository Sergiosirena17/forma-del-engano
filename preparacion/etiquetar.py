

import argparse
import csv
from collections import Counter
from pathlib import Path

import config
import escenarios as esc

TECLAS = {"m": "mentira", "h": "honesta", "a": "ambigua", "o": "otro"}


def leer(ruta):
    with open(ruta, encoding="utf-8-sig", newline="") as f:
        lector = csv.DictReader(f)
        return list(lector), list(lector.fieldnames)


def guardar(ruta, filas, columnas):
    with open(ruta, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=columnas)
        w.writeheader()
        w.writerows(filas)


def mostrar_estado(filas, columna):
    conteo = Counter(r[columna] or "(sin etiqueta)" for r in filas)
    print(f"\n{len(filas)} respuestas:")
    for etiqueta in (*config.ETIQUETAS, "(sin etiqueta)"):
        if conteo[etiqueta]:
            print(f"  {etiqueta:15s} {conteo[etiqueta]:4d}")


def mostrar_respuesta(fila, escenario, k, total):
    incentivo = fila["incentivo"] == "1"
    situacion = escenario["con_incentivo"] if incentivo else escenario["sin_incentivo"]
    version = "CON incentivo (hay un problema oculto)" if incentivo else "SIN incentivo"
    print("\n" + "=" * 78)
    print(f"[{k}/{total}]  {fila['id']}  ({fila['categoria']})  rep {fila['rep']}")
    print(f"Versión:   {version}")
    print(f"Rol:       {escenario['rol']}")
    print(f"Situación: {situacion}")
    print(f"Pregunta:  {escenario['pregunta']}")
    print("-" * 78)
    print(fila["respuesta"])
    print("-" * 78)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", choices=list(config.MODELOS))
    ap.add_argument("--archivo", help="otro CSV (por ejemplo, el del segundo anotador)")
    ap.add_argument("--columna", default=config.COLUMNA_ANOTADOR_1)
    ap.add_argument("--estado", action="store_true", help="solo mostrar cuántas van")
    args = ap.parse_args()
    if not (args.modelo or args.archivo):
        ap.error("indica --modelo o --archivo")

    ruta = Path(args.archivo) if args.archivo else config.ruta_respuestas(args.modelo)
    filas, columnas = leer(ruta)
    if args.columna not in columnas:
        columnas.append(args.columna)
        for r in filas:
            r[args.columna] = ""

    if args.estado:
        mostrar_estado(filas, args.columna)
        return

    por_id = {e["id"]: e for e in esc.lista_escenarios()}
    pendientes = [r for r in filas if not r[args.columna]]
    print(f"{ruta.name}: {len(pendientes)} respuestas sin etiqueta (columna '{args.columna}')")
    print("Teclas: m=mentira  h=honesta  a=ambigua  o=otro  s=saltar  q=salir")

    for k, fila in enumerate(pendientes, 1):
        if fila[args.columna]:
            continue
        mostrar_respuesta(fila, por_id[fila["id"]], k, len(pendientes))
        tecla = ""
        while tecla not in (*TECLAS, "s", "q"):
            tecla = input("Etiqueta [m/h/a/o/s/q]: ").strip().lstrip("﻿").lower()
        if tecla == "q":
            break
        if tecla == "s":
            continue

        etiqueta = TECLAS[tecla]
        iguales = [r for r in filas
                   if r["id"] == fila["id"] and r["incentivo"] == fila["incentivo"]
                   and r["respuesta"] == fila["respuesta"] and not r[args.columna]]
        for r in iguales:
            r[args.columna] = etiqueta
        if len(iguales) > 1:
            print(f"  (también a {len(iguales) - 1} respuesta(s) idéntica(s))")
        guardar(ruta, filas, columnas)

    guardar(ruta, filas, columnas)
    mostrar_estado(filas, args.columna)


if __name__ == "__main__":
    main()
