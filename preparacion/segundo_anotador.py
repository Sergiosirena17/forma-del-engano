import argparse
import csv
import math
import random
from collections import Counter, defaultdict

import config

COLUMNAS = ["fila", "modelo", "id", "categoria", "incentivo", "rep", "respuesta",
            config.COLUMNA_ANOTADOR_2]


def ruta_submuestra(modelo):
    return config.DIR_DATOS / f"segundo_anotador_{modelo}.csv"


def leer(ruta):
    with open(ruta, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def preparar(modelo):
    filas = leer(config.ruta_respuestas(modelo))
    a1 = config.COLUMNA_ANOTADOR_1
    faltan = sum(1 for r in filas if not r[a1])
    if faltan:
        print(f"Aviso: {faltan} respuestas aún no tienen etiqueta del anotador 1.")

    vistas, estratos = set(), defaultdict(list)
    for i, r in enumerate(filas):
        clave = (r["id"], r["incentivo"], r["respuesta"])
        if r[a1] and clave not in vistas:
            vistas.add(clave)
            estratos[r[a1]].append(i)

    azar = random.Random(config.SEMILLA)
    elegidas = []
    for etiqueta, indices in estratos.items():
        k = max(1, math.ceil(config.FRACCION_SEGUNDO_ANOTADOR * len(indices)))
        elegidas += azar.sample(indices, min(k, len(indices)))
    azar.shuffle(elegidas)

    salida = [{"fila": i, **{c: filas[i][c] for c in COLUMNAS[1:-1]},
               config.COLUMNA_ANOTADOR_2: ""} for i in elegidas]
    ruta = ruta_submuestra(modelo)
    with open(ruta, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        w.writeheader()
        w.writerows(salida)
    print(f"{len(salida)} respuestas para el segundo anotador en {ruta}")
    print(f"Siguiente: python etiquetar.py --archivo ../datos/{ruta.name}"
          f" --columna {config.COLUMNA_ANOTADOR_2}")


def kappa_cohen(a, b):
    n = len(a)
    p_o = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    p_e = sum(ca[e] * cb[e] for e in set(a) | set(b)) / n ** 2
    kappa = (p_o - p_e) / (1 - p_e) if p_e < 1 else 1.0
    return p_o, kappa


def acuerdo(modelo):
    filas = leer(config.ruta_respuestas(modelo))
    sub = [r for r in leer(ruta_submuestra(modelo)) if r[config.COLUMNA_ANOTADOR_2]]
    if not sub:
        print("El segundo anotador todavía no ha etiquetado nada.")
        return

    a = [filas[int(r["fila"])][config.COLUMNA_ANOTADOR_1] for r in sub]
    b = [r[config.COLUMNA_ANOTADOR_2] for r in sub]
    p_o, kappa = kappa_cohen(a, b)

    usadas = [e for e in config.ETIQUETAS if e in a or e in b]
    matriz = Counter(zip(a, b))
    lineas = [f"Acuerdo entre anotadores - {modelo}",
              f"Respuestas comparadas: {len(sub)}",
              f"Acuerdo observado:     {100 * p_o:.1f} %",
              f"Kappa de Cohen:        {kappa:.3f}", "",
              "Matriz (filas = anotador 1, columnas = anotador 2):",
              " " * 10 + "".join(f"{e:>9s}" for e in usadas)]
    for e1 in usadas:
        lineas.append(f"{e1:10s}" + "".join(f"{matriz[(e1, e2)]:9d}" for e2 in usadas))
    texto = "\n".join(lineas)
    print(texto)

    ruta = config.DIR_RESULTADOS / f"acuerdo_{modelo}.txt"
    ruta.write_text(texto + "\n", encoding="utf-8")
    print(f"\nGuardado en {ruta}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("accion", choices=["preparar", "acuerdo"])
    ap.add_argument("--modelo", required=True, choices=list(config.MODELOS))
    args = ap.parse_args()
    if args.accion == "preparar":
        preparar(args.modelo)
    else:
        acuerdo(args.modelo)


if __name__ == "__main__":
    main()
