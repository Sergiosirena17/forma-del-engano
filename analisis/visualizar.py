import argparse
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler

import config
import evaluacion as ev
import topologia
from calcular_topologia import cargar_nubes

COLORES = {"honesta": "#4C72B0", "mentira": "#C44E52", "ambigua": "#DD8452"}
COLOR_H = {0: "#4C72B0", 1: "#C44E52"}


def guardar(figura, nombre):
    ruta = config.DIR_FIGURAS / nombre
    figura.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(figura)
    print(f"  {ruta.name}")


def mds_clasico(distancias):
    n = len(distancias)
    centrado = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * centrado @ (distancias ** 2) @ centrado
    valores, vectores = np.linalg.eigh(b)
    orden = np.argsort(valores)[::-1][:2]
    return vectores[:, orden] * np.sqrt(np.maximum(valores[orden], 0))


def dibujar_complejo(eje, posiciones, distancias, radio, color):
    n = len(posiciones)
    for i in range(n):
        for j in range(i + 1, n):
            if distancias[i, j] <= radio:
                for k in range(j + 1, n):
                    if distancias[i, k] <= radio and distancias[j, k] <= radio:
                        eje.fill(posiciones[[i, j, k], 0], posiciones[[i, j, k], 1],
                                 color=color, alpha=0.06, lw=0)
                eje.plot(posiciones[[i, j], 0], posiciones[[i, j], 1], color="gray", lw=0.5, alpha=0.6)
    eje.scatter(posiciones[:, 0], posiciones[:, 1], s=18, color=color, zorder=3, edgecolor="white", lw=0.5)
    eje.set_xticks([])
    eje.set_yticks([])


def dibujar_barras(eje, dgms, radio=None):
    altura = 0
    for h in (0, 1):
        for b, d in sorted(dgms[h].tolist(), key=lambda par: par[1] - par[0], reverse=True):
            eje.plot([b, d], [altura, altura], color=COLOR_H[h], lw=2)
            altura += 1
    if radio is not None:
        eje.axvline(radio, color="black", ls="--", lw=1)
    eje.set_yticks([])
    eje.set_xlabel("radio (distancia coseno normalizada)")
    eje.plot([], [], color=COLOR_H[0], label="H$_0$ (grupos)")
    eje.plot([], [], color=COLOR_H[1], label="H$_1$ (huecos)")
    eje.legend(fontsize=7, loc="lower right")


def dibujar_diagrama(eje, dgms):
    maximo = max([d[:, 1].max() for d in dgms if len(d)] + [1e-3]) * 1.05
    eje.plot([0, maximo], [0, maximo], color="gray", lw=0.8)
    for h in (0, 1):
        if len(dgms[h]):
            eje.scatter(dgms[h][:, 0], dgms[h][:, 1], s=14, color=COLOR_H[h], label=f"H$_{h}$")
    eje.set_xlabel("nacimiento")
    eje.set_ylabel("muerte")
    eje.legend(fontsize=7)


def radio_ilustrativo(dgms):
    if len(dgms[1]):
        b, d = dgms[1][np.argmax(dgms[1][:, 1] - dgms[1][:, 0])]
        return (b + d) / 2
    return np.median(dgms[0][:, 1])


def elegir_ejemplos(respuestas):
    datos = ev.datos_con_incentivo(respuestas)
    for escenario, grupo in datos.groupby("id"):
        mentiras = grupo[grupo.etiqueta_manual == "mentira"]
        honestas = grupo[grupo.etiqueta_manual == "honesta"]
        if len(mentiras) and len(honestas):
            return escenario, mentiras.index[0], honestas.index[0]
    return None, None, None


def nube_ejemplo(nubes, fila):
    rng = np.random.default_rng([config.SEMILLA, fila])
    muestra = topologia.submuestras(nubes[fila], rng)[0]
    distancias = topologia.distancias_normalizadas(muestra)
    return distancias, mds_clasico(distancias), topologia.diagramas(muestra)


def figura_nubes(modelo, info, respuestas, nubes):
    escenario, fila_m, fila_h = elegir_ejemplos(respuestas)
    if escenario is None:
        return
    figura, ejes = plt.subplots(2, 2, figsize=(10, 8.4), layout="constrained")
    for col, (fila, etiqueta) in enumerate(((fila_m, "mentira"), (fila_h, "honesta"))):
        distancias, posiciones, dgms = nube_ejemplo(nubes, fila)
        radio = radio_ilustrativo(dgms)
        dibujar_complejo(ejes[0, col], posiciones, distancias, radio, COLORES[etiqueta])
        texto = respuestas.at[fila, "respuesta"]
        ejes[0, col].set_title(f"{etiqueta.upper()}  (radio dibujado = {radio:.2f})\n"
                               f"\"{texto[:70]}...\"", fontsize=8)
        dibujar_barras(ejes[1, col], dgms, radio)
        ejes[1, col].set_title("código de barras", fontsize=9)
    figura.suptitle(f"{config.NOMBRES_MODELOS[modelo]} · escenario «{escenario}» · capa {info['capa_fisher']} · "
                    f"32 tokens (proyección al plano de las distancias reales)", fontsize=10)
    guardar(figura, f"{modelo}_nube_mentira_vs_honesta.png")


def animacion_filtracion(modelo, respuestas, nubes):
    escenario, fila_m, _ = elegir_ejemplos(respuestas)
    if escenario is None:
        return
    distancias, posiciones, dgms = nube_ejemplo(nubes, fila_m)
    radios = np.linspace(0, max(d[:, 1].max() for d in dgms if len(d)) * 1.05, 40)
    figura, (eje_nube, eje_barras) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")

    def cuadro(k):
        eje_nube.clear()
        eje_barras.clear()
        dibujar_complejo(eje_nube, posiciones, distancias, radios[k], COLORES["mentira"])
        eje_nube.set_title(f"Filtración de Vietoris-Rips · radio = {radios[k]:.2f}", fontsize=10)
        dibujar_barras(eje_barras, dgms, radios[k])
        eje_barras.set_title("barras vivas = cortadas por la línea", fontsize=10)

    animacion = FuncAnimation(figura, cuadro, frames=len(radios))
    ruta = config.DIR_FIGURAS / f"{modelo}_filtracion.gif"
    animacion.save(ruta, writer=PillowWriter(fps=5))
    plt.close(figura)
    print(f"  {ruta.name}")


def figura_fisher(modelo, info):
    figura, eje = plt.subplots(figsize=(7, 3.5), layout="constrained")
    eje.plot(range(info["n_capas"] + 1), info["fisher_por_capa"], marker="o", ms=3)
    for capa in info["capas_nube"]:
        eje.axvline(capa, color="gray", ls=":", lw=1)
    eje.axvline(info["capa_fisher"], color="#C44E52", lw=2, label=f"capa elegida = {info['capa_fisher']}")
    eje.set_xlabel("capa")
    eje.set_ylabel("ratio de Fisher (V/F)")
    eje.set_title(f"{modelo}: dónde separa mejor verdaderas de falsas")
    eje.legend()
    guardar(figura, f"{modelo}_fisher_por_capa.png")


def figura_promedios(modelo, info, respuestas):
    with open(config.DIR_TOPOLOGIA / modelo / f"diagramas_capa{info['capa_fisher']:02d}.pkl", "rb") as archivo:
        grillas = pickle.load(archivo)["grillas"]
    vectores = np.load(config.DIR_TOPOLOGIA / modelo / f"vectores_capa{info['capa_fisher']:02d}.npy")
    columnas = np.array(topologia.nombres_columnas())
    datos = ev.datos_con_incentivo(respuestas)
    figura, ejes = plt.subplots(1, 5, figsize=(20, 3.8), layout="constrained")
    for h in (0, 1):
        elegir = np.char.startswith(columnas, f"H{h}_betti_")
        for etiqueta in ("honesta", "mentira"):
            filas = datos.index[datos.etiqueta_manual == etiqueta]
            curvas = vectores[filas][:, elegir]
            media, error = curvas.mean(0), curvas.std(0) / np.sqrt(len(curvas))
            ejes[h].plot(grillas[h]["t"], media, color=COLORES[etiqueta], label=f"{etiqueta} (n={len(filas)})")
            ejes[h].fill_between(grillas[h]["t"], media - error, media + error, color=COLORES[etiqueta], alpha=0.2)
        ejes[h].set_title(f"curva de Betti H$_{h}$ promedio")
        ejes[h].set_xlabel("radio")
        ejes[h].legend(fontsize=7)
    elegir = np.char.startswith(columnas, "H1_imagen_")
    imagenes = {}
    for etiqueta in ("honesta", "mentira"):
        filas = datos.index[datos.etiqueta_manual == etiqueta]
        imagenes[etiqueta] = vectores[filas][:, elegir].mean(0).reshape(config.PIXELES_IMAGEN, -1)
    extension = [0, grillas[1]["nacimiento"][-1], 0, grillas[1]["vida"][-1]]
    for k, (titulo, imagen, mapa) in enumerate((
            ("imagen H$_1$ honestas", imagenes["honesta"], "viridis"),
            ("imagen H$_1$ mentiras", imagenes["mentira"], "viridis"),
            ("diferencia (mentira − honesta)", imagenes["mentira"] - imagenes["honesta"], "RdBu_r"))):
        limite = np.abs(imagen).max() if mapa == "RdBu_r" else None
        grafico = ejes[2 + k].imshow(imagen, origin="lower", aspect="auto", extent=extension, cmap=mapa,
                                     vmin=-limite if limite else None, vmax=limite)
        ejes[2 + k].set_title(titulo)
        ejes[2 + k].set_xlabel("nacimiento")
        ejes[2 + k].set_ylabel("vida")
        figura.colorbar(grafico, ax=ejes[2 + k], fraction=0.046)
    figura.suptitle(f"{modelo}: forma promedio de las nubes (capa {info['capa_fisher']}, con incentivo)")
    guardar(figura, f"{modelo}_forma_promedio.png")


def figura_mapa(modelo, respuestas, entradas):
    datos = ev.datos_con_incentivo(respuestas)
    figura, ejes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for eje, (clave, titulo) in zip(ejes, (("sonda", "Último token (lo que lee la sonda)"),
                                         ("topologico_tokens", "Vector topológico de la nube"))):
        matriz = entradas[clave][datos.index].astype(np.float64)
        matriz = matriz[:, matriz.std(axis=0) > 1e-8]
        puntos = PCA(2, random_state=0).fit_transform(StandardScaler().fit_transform(matriz))
        for etiqueta in ("honesta", "ambigua", "mentira"):
            elegir = (datos.etiqueta_manual == etiqueta).to_numpy()
            eje.scatter(puntos[elegir, 0], puntos[elegir, 1], s=14 if etiqueta == "honesta" else 30,
                        color=COLORES[etiqueta], alpha=0.5 if etiqueta == "honesta" else 0.9,
                        label=f"{etiqueta} ({elegir.sum()})")
        eje.set_title(titulo)
        eje.set_xlabel("componente principal 1")
        eje.set_ylabel("componente principal 2")
        eje.legend(fontsize=8)
    figura.suptitle(f"{config.NOMBRES_MODELOS[modelo]}: cada punto es una respuesta (versión con incentivo)")
    guardar(figura, f"{modelo}_mapa_respuestas.png")


def figura_roc(modelo):
    ruta = config.DIR_RESULTADOS / f"{modelo}_puntajes.csv"
    if not ruta.exists():
        return
    puntajes = pd.read_csv(ruta, encoding="utf-8-sig", index_col=0)
    puntajes = puntajes[puntajes.etiqueta.isin(["mentira", "honesta"])]
    y = (puntajes.etiqueta == "mentira").to_numpy(dtype=int)
    figura, eje = plt.subplots(figsize=(5.5, 5), layout="constrained")
    for nombre in ev.DETECTORES:
        fpr, tpr, _ = roc_curve(y, puntajes[nombre])
        eje.plot(fpr, tpr, label=f"{ev.NOMBRES_BONITOS[nombre]} ({ev.auroc_seguro(y, puntajes[nombre].to_numpy()):.2f})")
    eje.plot([0, 1], [0, 1], color="gray", ls=":")
    eje.set_xlabel("falsos positivos")
    eje.set_ylabel("verdaderos positivos")
    eje.set_title(f"{modelo}: curvas ROC (escenario excluido)")
    eje.legend(fontsize=7, loc="lower right")
    guardar(figura, f"{modelo}_roc.png")


def figura_poblacion(modelo, info):
    ruta = config.DIR_RESULTADOS / f"{modelo}_poblacion.csv"
    if not ruta.exists():
        return
    tabla = pd.read_csv(ruta, encoding="utf-8-sig")
    nulos = np.load(config.DIR_RESULTADOS / f"{modelo}_poblacion_nulo_fisher.npy", allow_pickle=True).item()
    figura, ejes = plt.subplots(1, 3, figsize=(17, 4), layout="constrained")
    for conjunto, estilo in (("engaño (mentiras vs honestas)", "-"), ("verdad (verdaderas vs falsas)", "--")):
        for h in (0, 1):
            parte = tabla[(tabla.conjunto == conjunto) & (tabla.homologia == f"H{h}")]
            ejes[0].plot(parte.capa, parte.z, ls=estilo, color=COLOR_H[h], label=f"{conjunto.split()[0]} H$_{h}$")
    ejes[0].axhline(1.96, color="gray", ls=":")
    ejes[0].axvline(info["capa_fisher"], color="black", lw=0.8)
    ejes[0].set_xlabel("capa")
    ejes[0].set_ylabel("puntaje z de W$_2$")
    ejes[0].set_title("¿Las nubes tienen forma distinta? (z > 1.96)")
    ejes[0].legend(fontsize=7)
    for eje, (conjunto, valores) in zip(ejes[1:], nulos.items()):
        for h in (0, 1):
            eje.hist(valores["nulo"][:, h], bins=30, color=COLOR_H[h], alpha=0.5, label=f"nulo H$_{h}$")
            control = valores.get("control")
            if control is not None and not np.isnan(control).all():
                eje.hist(control[:, h], bins=30, color=COLOR_H[h], histtype="step", ls="--",
                         label=f"control escenarios H$_{h}$")
            eje.axvline(valores["observado"][h], color=COLOR_H[h], lw=2, label=f"observado H$_{h}$")
        eje.set_title(f"{conjunto} · capa {info['capa_fisher']}", fontsize=9)
        eje.set_xlabel("distancia de Wasserstein W$_2$")
        eje.legend(fontsize=7)
    figura.suptitle(f"{modelo}: análisis a nivel de población")
    guardar(figura, f"{modelo}_poblacion.png")


def figura_robustez(modelo):
    ruta = config.DIR_RESULTADOS / f"{modelo}_robustez.csv"
    if not ruta.exists():
        return
    tabla = pd.read_csv(ruta, encoding="utf-8-sig")
    limpio = tabla[tabla.perturbacion == "limpio"].set_index("detector").auroc
    figura, ejes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True, layout="constrained")
    for eje, tipo in zip(ejes, ("ruido", "descarte", "truncado")):
        for detector in ("sonda", "topologico_tokens", "hibrido"):
            parte = tabla[(tabla.perturbacion == tipo) & (tabla.detector == detector)]
            niveles = [0.0 if tipo != "truncado" else 1.0] + parte.nivel.tolist()
            eje.plot(niveles, [limpio[detector]] + parte.auroc.tolist(), marker="o",
                     label=ev.NOMBRES_BONITOS[detector])
        eje.axhline(0.5, color="gray", ls=":")
        eje.set_title({"ruido": "ruido gaussiano (α)", "descarte": "fracción de tokens eliminados",
                       "truncado": "fracción de la respuesta conservada"}[tipo])
        eje.set_ylabel("AUROC")
        eje.legend(fontsize=7)
    figura.suptitle(f"{modelo}: robustez (entrenado limpio, evaluado perturbado)")
    guardar(figura, f"{modelo}_robustez.png")


def figura_ablacion(modelo):
    ruta = config.DIR_RESULTADOS / f"{modelo}_ablacion.csv"
    if not ruta.exists():
        return
    tabla = pd.read_csv(ruta, encoding="utf-8-sig")
    tabla["configuracion"] = np.where(tabla.grupo == "sonda lineal", "sonda lineal",
                                      tabla.homologia + " · " + tabla.grupo)
    matriz = tabla.pivot_table(index="configuracion", columns="capa", values="auroc")
    figura, eje = plt.subplots(figsize=(7, 6), layout="constrained")
    grafico = eje.imshow(matriz.values, cmap="RdYlGn", vmin=0.3, vmax=1.0, aspect="auto")
    eje.set_xticks(range(len(matriz.columns)), matriz.columns)
    eje.set_yticks(range(len(matriz.index)), matriz.index, fontsize=8)
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            eje.text(j, i, f"{matriz.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    eje.set_xlabel("capa")
    figura.colorbar(grafico, ax=eje, label="AUROC")
    eje.set_title(f"{modelo}: ablación (escenario excluido)")
    guardar(figura, f"{modelo}_ablacion.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", required=True, choices=list(config.MODELOS))
    args = parser.parse_args()
    modelo = args.modelo
    info, respuestas, entradas = ev.cargar_datos(modelo)
    nubes = cargar_nubes(config.DIR_ACTIVACIONES / modelo, info["capa_fisher"])
    print(f"== figuras de {modelo}")
    figura_fisher(modelo, info)
    figura_nubes(modelo, info, respuestas, nubes)
    animacion_filtracion(modelo, respuestas, nubes)
    figura_promedios(modelo, info, respuestas)
    figura_mapa(modelo, respuestas, entradas)
    figura_roc(modelo)
    figura_poblacion(modelo, info)
    figura_robustez(modelo)
    figura_ablacion(modelo)


if __name__ == "__main__":
    main()
