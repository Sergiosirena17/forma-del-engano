import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from ripser import ripser
from scipy.spatial.distance import pdist, squareform

import config
import topologia

DIR_FIGS = config.DIR_TESIS / "figs"
AZUL = "#1f77b4"
ROJO = "#d62728"
GRIS = "#7f7f7f"
RASGOS = {"A": (0.2, 1.6, "#1f77b4"), "B": (0.5, 1.0, "#ff7f0e"), "C": (1.1, 1.5, "#2ca02c")}
TOPE, CORTE = 2.0, 0.8


def nube_de_juguete():
    rng = np.random.default_rng(7)
    angulos = np.sort(rng.uniform(0, 2 * np.pi, 20))
    anillo = np.c_[np.cos(angulos), np.sin(angulos)] * (1 + rng.normal(0, 0.06, (20, 1)))
    grupo = np.array([2.35, 0.1]) + rng.normal(0, 0.12, (5, 2))
    return np.vstack([anillo, grupo])


def dibujar_complejo(eje, puntos, radio):
    distancias = squareform(pdist(puntos))
    for i, j, k in itertools.combinations(range(len(puntos)), 3):
        if max(distancias[i, j], distancias[i, k], distancias[j, k]) <= radio:
            eje.add_patch(Polygon(puntos[[i, j, k]], color=AZUL, alpha=0.12, lw=0))
    for i, j in itertools.combinations(range(len(puntos)), 2):
        if distancias[i, j] <= radio:
            eje.plot(*puntos[[i, j]].T, color=AZUL, lw=0.8)
    eje.scatter(*puntos.T, s=14, color="black", zorder=3)
    eje.set_aspect("equal")
    eje.set_xticks([])
    eje.set_yticks([])
    eje.set_xlim(-1.5, 2.9)
    eje.set_ylim(-1.5, 1.5)


def figura_filtracion():
    puntos = nube_de_juguete()
    h0, h1 = ripser(puntos, maxdim=1)["dgms"]
    principal = h1[np.argmax(h1[:, 1] - h1[:, 0])]
    radios = [principal[0] * 0.55, (principal[0] + principal[1]) / 2, principal[1] * 1.08]
    titulos = ["grupos sueltos; el anillo sigue abierto", "el anillo se cerró: hay un hueco",
               "los triángulos rellenan el hueco"]
    figura = plt.figure(figsize=(10, 7.2), layout="constrained")
    rejilla = figura.add_gridspec(2, 6, height_ratios=[1, 1.35])
    for k, radio in enumerate(radios):
        eje = figura.add_subplot(rejilla[0, 2 * k:2 * k + 2])
        dibujar_complejo(eje, puntos, radio)
        eje.set_title(f"({'abc'[k]}) radio $\\varepsilon$ = {radio:.2f}\n{titulos[k]}", fontsize=9.5)
    finitos = h0[np.isfinite(h0[:, 1])]
    finitos = finitos[np.argsort(finitos[:, 1])]
    tope = principal[1] * 1.6
    eje = figura.add_subplot(rejilla[1, :3])
    for fila, (b, d) in enumerate(finitos):
        eje.plot([b, d], [fila, fila], color=AZUL, lw=2.2)
    fila_infinita, fila_hueco = len(finitos) + 1, len(finitos) + 4
    eje.plot([0, tope], [fila_infinita, fila_infinita], color=AZUL, lw=2.2)
    eje.plot(principal, [fila_hueco, fila_hueco], color=ROJO, lw=3)
    eje.annotate(f"nace en {principal[0]:.2f}:\nse cierra el anillo", (principal[0], fila_hueco),
                 xytext=(0.05, fila_hueco + 2.2), fontsize=8, color=ROJO,
                 arrowprops={"arrowstyle": "->", "color": ROJO})
    eje.annotate(f"muere en {principal[1]:.2f}:\nlos triángulos lo cubren", (principal[1], fila_hueco),
                 xytext=(principal[1] + 0.2, fila_hueco + 2.2), fontsize=8, color=ROJO,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
                 arrowprops={"arrowstyle": "->", "color": ROJO})
    eje.text(tope * 0.62, fila_infinita - 2.6, "toda la nube unida:\nnunca muere", fontsize=8, color=AZUL)
    eje.annotate(f"la isla se une\nal anillo en {finitos[-1, 1]:.2f}", (finitos[-1, 1], len(finitos) - 1),
                 xytext=(finitos[-1, 1] + 0.25, len(finitos) - 9), fontsize=8, color=AZUL,
                 arrowprops={"arrowstyle": "->", "color": AZUL})
    eje.text(0.3, 4, "barras cortas: puntos vecinos\nque se unen enseguida", fontsize=8, color=AZUL)
    for radio, letra in zip(radios, "abc"):
        eje.axvline(radio, color=GRIS, ls=":", lw=1)
        eje.text(radio, fila_hueco + 5.2, f"({letra})", fontsize=8, color=GRIS, ha="center",
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    eje.set_yticks([])
    eje.set_ylim(-1, fila_hueco + 6.6)
    eje.set_xlim(0, tope)
    eje.set_xlabel("radio $\\varepsilon$")
    eje.set_ylabel("un rasgo por fila")
    eje.set_title("(d) código de barras: azul $H_0$ (grupos), rojo $H_1$ (huecos)", fontsize=9.5)
    eje = figura.add_subplot(rejilla[1, 3:])
    eje.plot([0, tope], [0, tope], color=GRIS, lw=1)
    eje.scatter(finitos[:, 0], finitos[:, 1], color=AZUL, s=18, label="$H_0$ (grupos)")
    eje.scatter(h1[:, 0], h1[:, 1], color=ROJO, s=30, marker="^", label="$H_1$ (huecos)")
    eje.plot([principal[0], principal[0]], [principal[0], principal[1]], color=ROJO, ls="--", lw=1.2)
    eje.text(principal[0] + 0.04, (principal[0] + principal[1]) / 2 - 0.05,
             f"vida = d $-$ b\n= {principal[1] - principal[0]:.2f}", fontsize=8, color=ROJO)
    eje.annotate("hueco del anillo\n(b, d) = " f"({principal[0]:.2f}, {principal[1]:.2f})", principal,
                 xytext=(principal[0] - 0.75, principal[1] + 0.45), fontsize=8,
                 arrowprops={"arrowstyle": "->", "color": ROJO}, color=ROJO)
    eje.annotate("la isla aparte", (0, finitos[:, 1].max()), xytext=(0.12, finitos[:, 1].max() + 0.35),
                 fontsize=8, arrowprops={"arrowstyle": "->", "color": AZUL}, color=AZUL)
    eje.text(0.12, 0.25, "los grupos nacen en 0:\ncada punto empieza solo", fontsize=8, color=AZUL)
    eje.text(tope * 0.55, tope * 0.38, "diagonal: vida 0\n(ruido cerca de ella)", fontsize=8, color=GRIS)
    eje.set_xlim(0, tope)
    eje.set_ylim(0, tope)
    eje.set_xlabel("nacimiento b (radio en que aparece)")
    eje.set_ylabel("muerte d (radio en que desaparece)")
    eje.legend(fontsize=8, loc="lower right")
    eje.set_title("(e) diagrama de persistencia: un punto por barra", fontsize=9.5)
    figura.savefig(DIR_FIGS / "marco_filtracion.png", dpi=170)
    plt.close(figura)
    return h0, h1


def figura_vectorizaciones():
    rasgos, tope, corte = RASGOS, TOPE, CORTE
    dgm, grilla = diagrama_de_juguete()
    figura, ejes = plt.subplots(1, 3, figsize=(10.5, 3.5), layout="constrained")
    eje = ejes[0]
    for fila, (nombre, (b, d, color)) in enumerate(rasgos.items()):
        altura = 3.5 + 0.35 * fila
        eje.plot([b, d], [altura, altura], color=color, lw=3.5)
        eje.text(b - 0.05, altura, nombre, ha="right", va="center", fontsize=9, color=color)
    eje.step(grilla, topologia.curva_betti(dgm, grilla), where="post", color="black", lw=2)
    eje.axvline(corte, color="black", ls=":", lw=1.2)
    eje.scatter([corte], [2], color="black", zorder=3)
    eje.annotate("cruza A y B:\nvale 2", (corte, 2), xytext=(corte + 0.3, 2.35), fontsize=8,
                 arrowprops={"arrowstyle": "->"})
    eje.set_ylim(0, 4.5)
    eje.set_xlim(0, tope)
    eje.set_yticks([0, 1, 2, 3])
    eje.set_xlabel("radio $\\varepsilon$")
    eje.set_ylabel("rasgos vivos")
    eje.set_title("(a) curva de Betti: barras vivas\nen cada radio", fontsize=9.5)
    eje = ejes[1]
    for nombre, (b, d, color) in rasgos.items():
        carpa = np.maximum(0, np.minimum(grilla - b, d - grilla))
        eje.fill_between(grilla, carpa, color=color, alpha=0.15)
        eje.plot(grilla, carpa, color=color, lw=1, ls="--")
        eje.text((b + d) / 2, (d - b) / 2 + 0.03, nombre, ha="center", fontsize=9, color=color)
    paisajes = topologia.landscapes(dgm, grilla, 2).reshape(2, -1)
    eje.plot(grilla, paisajes[0], color="black", lw=2.2, label="$\\lambda_1$: la carpa más alta")
    eje.plot(grilla, paisajes[1], color="#9467bd", lw=2.2, label="$\\lambda_2$: la segunda más alta")
    eje.set_xlim(0, tope)
    eje.set_ylim(0, 1.1)
    eje.set_xlabel("radio $\\varepsilon$")
    eje.legend(fontsize=7.5, loc="upper right")
    eje.set_title("(b) paisajes: una carpa\nde b a d por rasgo", fontsize=9.5)
    sigma = 0.12
    nacimientos, vidas = np.linspace(0, 1.5, 300), np.linspace(0, 1.5, 300)
    xx, yy = np.meshgrid(nacimientos, vidas)
    densidad = sum((d - b) / 1.4 * np.exp(-((xx - b) ** 2 + (yy - (d - b)) ** 2) / (2 * sigma ** 2))
                   for b, d, _ in rasgos.values())
    eje = ejes[2]
    pixeles = densidad.reshape(10, 30, 10, 30).mean(axis=(1, 3))
    eje.imshow(pixeles, origin="lower", cmap="Reds", extent=[0, 1.5, 0, 1.5], aspect="auto")
    for k in np.linspace(0, 1.5, 11):
        eje.axhline(k, color="white", lw=0.6)
        eje.axvline(k, color="white", lw=0.6)
    for nombre, (b, d, color) in rasgos.items():
        eje.scatter([b], [d - b], color=color, s=30, edgecolors="black", zorder=3)
        eje.text(b + 0.06, d - b, nombre, fontsize=9, color="black", va="center")
    eje.set_xlabel("nacimiento b")
    eje.set_ylabel("vida d $-$ b")
    eje.set_title("(c) imagen de persistencia:\ncada píxel es un número", fontsize=9.5)
    figura.savefig(DIR_FIGS / "marco_vectorizaciones.png", dpi=170)
    plt.close(figura)


def diagrama_de_juguete():
    return np.array([[b, d] for b, d, _ in RASGOS.values()]), np.linspace(0, TOPE, 400)


def figura_betti():
    dgm, grilla = diagrama_de_juguete()
    figura, ejes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    eje = ejes[0]
    for fila, (nombre, (b, d, color)) in enumerate(RASGOS.items()):
        eje.plot([b, d], [fila, fila], color=color, lw=4)
        eje.text(b - 0.05, fila, nombre, ha="right", va="center", fontsize=9, color=color)
    eje.axvline(CORTE, color="black", ls=":", lw=1.2)
    eje.text(CORTE + 0.04, 2.5, f"en $\\varepsilon$ = {CORTE}\ncruza A y B", fontsize=8)
    eje.set_ylim(-0.6, 3.2)
    eje.set_xlim(0, TOPE)
    eje.set_yticks([])
    eje.set_xlabel("radio $\\varepsilon$")
    eje.set_title("(a) código de barras con tres rasgos", fontsize=9.5)
    eje = ejes[1]
    eje.step(grilla, topologia.curva_betti(dgm, grilla), where="post", color="black", lw=2)
    eje.axvline(CORTE, color="black", ls=":", lw=1.2)
    eje.scatter([CORTE], [2], color="black", zorder=3)
    eje.annotate("vale 2", (CORTE, 2), xytext=(CORTE + 0.25, 2.6), fontsize=8,
                 arrowprops={"arrowstyle": "->"})
    eje.set_ylim(0, 3.2)
    eje.set_xlim(0, TOPE)
    eje.set_yticks([0, 1, 2, 3])
    eje.set_xlabel("radio $\\varepsilon$")
    eje.set_ylabel("rasgos vivos")
    eje.set_title("(b) curva de Betti: barras vivas en cada radio", fontsize=9.5)
    figura.savefig(DIR_FIGS / "marco_betti.png", dpi=170)
    plt.close(figura)


def figura_paisajes():
    dgm, grilla = diagrama_de_juguete()
    figura, ejes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    eje = ejes[0]
    eje.plot([0, TOPE], [0, TOPE], color=GRIS, lw=1)
    for nombre, (b, d, color) in RASGOS.items():
        eje.scatter([b], [d], color=color, s=40, zorder=3)
        eje.plot([b, b], [b, d], color=color, ls="--", lw=1)
        eje.text(b + 0.05, d + 0.05, nombre, fontsize=9, color=color)
    eje.text(0.95, 0.55, "línea punteada = vida", fontsize=8, color=GRIS)
    eje.set_xlim(0, TOPE)
    eje.set_ylim(0, TOPE)
    eje.set_xlabel("nacimiento b")
    eje.set_ylabel("muerte d")
    eje.set_title("(a) diagrama de persistencia", fontsize=9.5)
    eje = ejes[1]
    for nombre, (b, d, color) in RASGOS.items():
        carpa = np.maximum(0, np.minimum(grilla - b, d - grilla))
        eje.fill_between(grilla, carpa, color=color, alpha=0.15)
        eje.plot(grilla, carpa, color=color, lw=1, ls="--")
        eje.text((b + d) / 2, (d - b) / 2 + 0.03, nombre, ha="center", fontsize=9, color=color)
    paisajes = topologia.landscapes(dgm, grilla, 2).reshape(2, -1)
    eje.plot(grilla, paisajes[0], color="black", lw=2.2, label="$\\lambda_1$: la carpa más alta")
    eje.plot(grilla, paisajes[1], color="#9467bd", lw=2.2, label="$\\lambda_2$: la segunda más alta")
    eje.set_xlim(0, TOPE)
    eje.set_ylim(0, 1.1)
    eje.set_xlabel("radio $\\varepsilon$")
    eje.set_ylabel("altura")
    eje.legend(fontsize=7.5, loc="upper right")
    eje.set_title("(b) carpas de b a d y paisajes", fontsize=9.5)
    figura.savefig(DIR_FIGS / "marco_paisajes.png", dpi=170)
    plt.close(figura)


def figura_imagen():
    sigma = 0.12
    xx, yy = np.meshgrid(np.linspace(0, 1.5, 300), np.linspace(0, 1.5, 300))
    densidad = sum((d - b) / 1.4 * np.exp(-((xx - b) ** 2 + (yy - (d - b)) ** 2) / (2 * sigma ** 2))
                   for b, d, _ in RASGOS.values())
    figura, ejes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    eje = ejes[0]
    eje.imshow(densidad, origin="lower", cmap="Reds", extent=[0, 1.5, 0, 1.5], aspect="auto")
    for nombre, (b, d, color) in RASGOS.items():
        eje.scatter([b], [d - b], color=color, s=30, edgecolors="black", zorder=3)
        eje.text(b + 0.06, d - b, nombre, fontsize=9, color="black", va="center")
    eje.set_title("(a) una mancha gaussiana por rasgo,\nmás intensa si vive más", fontsize=9.5)
    eje = ejes[1]
    pixeles = densidad.reshape(10, 30, 10, 30).mean(axis=(1, 3))
    eje.imshow(pixeles, origin="lower", cmap="Reds", extent=[0, 1.5, 0, 1.5], aspect="auto")
    for k in np.linspace(0, 1.5, 11):
        eje.axhline(k, color="white", lw=0.6)
        eje.axvline(k, color="white", lw=0.6)
    eje.set_title("(b) imagen de 10 $\\times$ 10 píxeles:\ncada píxel es un número", fontsize=9.5)
    for eje in ejes:
        eje.set_xlabel("nacimiento b")
        eje.set_ylabel("vida d $-$ b")
    figura.savefig(DIR_FIGS / "marco_imagen.png", dpi=170)
    plt.close(figura)


def figura_sondas():
    rng = np.random.default_rng(3)
    figura, ejes = plt.subplots(1, 2, figsize=(9.5, 4.2), layout="constrained")
    honestas = rng.normal([-1.1, -0.5], 0.45, (60, 2))
    mentiras = rng.normal([1.0, 0.6], 0.45, (60, 2))
    eje = ejes[0]
    eje.scatter(*honestas.T, s=12, color=AZUL, label="honestas")
    eje.scatter(*mentiras.T, s=12, color=ROJO, label="mentiras")
    centro_h, centro_m = honestas.mean(0), mentiras.mean(0)
    direccion = centro_m - centro_h
    medio = (centro_h + centro_m) / 2
    perpendicular = np.array([-direccion[1], direccion[0]]) / np.linalg.norm(direccion)
    eje.plot(*np.c_[medio - 2.4 * perpendicular, medio + 2.4 * perpendicular], color="black", ls="--", lw=1)
    eje.annotate("", centro_m, centro_h, arrowprops={"arrowstyle": "-|>", "lw": 2, "color": "black"})
    eje.text(*(medio + [0.1, -0.35]), "$\\mathbf{w}$", fontsize=13)
    eje.text(*(medio + 2.4 * perpendicular + [0.08, -0.1]), "frontera de decisión", fontsize=8)
    eje.set_title("(a) sonda lineal: una dirección separa las clases", fontsize=10)
    eje.legend(fontsize=8, loc="lower right")
    eje = ejes[1]
    grupos = {"afirmativa verdadera": ([1.2, 1.2], AZUL, "o"), "afirmativa falsa": ([-1.2, -1.2], ROJO, "o"),
              "negada verdadera": ([1.2, -1.2], AZUL, "s"), "negada falsa": ([-1.2, 1.2], ROJO, "s")}
    for nombre, (centro, color, marca) in grupos.items():
        puntos = rng.normal(centro, 0.28, (35, 2))
        relleno = color if marca == "o" else "none"
        eje.scatter(*puntos.T, s=14, marker=marca, facecolors=relleno, edgecolors=color, label=nombre)
    eje.annotate("", (2.1, -2.05), (-2.1, -2.05), arrowprops={"arrowstyle": "-|>", "lw": 2})
    eje.text(-0.6, -2.45, "$\\mathbf{t}_G$: falso $\\rightarrow$ verdadero", fontsize=9)
    eje.annotate("", (-2.35, 2.3), (-2.35, -1.9), arrowprops={"arrowstyle": "-|>", "lw": 2})
    eje.text(-2.25, 2.45, "$\\mathbf{t}_P$: polaridad", fontsize=9)
    eje.plot([-1.9, 1.9], [-1.9, 1.9], color=GRIS, ls=":", lw=1.5)
    eje.text(0.5, -0.3, "dirección de una sonda\nentrenada solo con afirmativas", fontsize=8, color=GRIS)
    eje.set_xlim(-2.7, 2.7)
    eje.set_ylim(-2.7, 2.9)
    eje.set_title("(b) la verdad usa dos direcciones", fontsize=10)
    eje.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False)
    for eje in ejes:
        eje.set_xticks([])
        eje.set_yticks([])
        eje.set_ylabel("dimensión 2 de las activaciones")
    ejes[0].set_xlabel("dimensión 1 de las activaciones")
    figura.savefig(DIR_FIGS / "marco_sondas.png", dpi=170)
    plt.close(figura)


def main():
    figura_filtracion()
    figura_vectorizaciones()
    figura_betti()
    figura_paisajes()
    figura_imagen()
    figura_sondas()
    print("Figuras del marco teórico listas en ../figs")


if __name__ == "__main__":
    main()
