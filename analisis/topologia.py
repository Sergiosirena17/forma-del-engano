import numpy as np
from ripser import ripser
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist, squareform

import config

GRUPOS = ("resumen", "betti", "landscape", "imagen")


def distancias_normalizadas(nube):
    distancias = pdist(nube.astype(np.float64), metric="cosine")
    mediana = np.median(distancias)
    if mediana > 0:
        distancias = distancias / mediana
    return squareform(distancias)


def diagramas(nube):
    resultado = ripser(distancias_normalizadas(nube), distance_matrix=True, maxdim=1)
    h0, h1 = resultado["dgms"]
    return [h0[np.isfinite(h0[:, 1])], h1]


def submuestras(nube, rng, tamano=config.TOKENS_NUBE, cantidad=config.SUBMUESTRAS):
    if len(nube) <= tamano:
        return [nube]
    return [nube[np.sort(rng.choice(len(nube), tamano, replace=False))] for _ in range(cantidad)]


def diagramas_de_nube(nube, rng):
    return [diagramas(muestra) for muestra in submuestras(nube, rng)]


def resumen(dgm):
    if len(dgm) == 0:
        return np.zeros(8)
    nacimientos, vidas = dgm[:, 0], dgm[:, 1] - dgm[:, 0]
    total = vidas.sum()
    if total > 0 and len(vidas) > 1:
        proporciones = vidas[vidas > 0] / total
        entropia = -(proporciones * np.log(proporciones)).sum() / np.log(len(vidas))
    else:
        entropia = 0.0
    return np.array([len(dgm), total, vidas.max(), vidas.mean(), vidas.std(),
                     np.sqrt((vidas ** 2).sum()), nacimientos.mean(), entropia])


def curva_betti(dgm, grilla):
    if len(dgm) == 0:
        return np.zeros(len(grilla))
    return ((dgm[:, :1] <= grilla) & (grilla < dgm[:, 1:])).sum(axis=0).astype(float)


def landscapes(dgm, grilla, cantidad=config.LANDSCAPES):
    salida = np.zeros((cantidad, len(grilla)))
    if len(dgm):
        tiendas = np.maximum(0, np.minimum(grilla - dgm[:, :1], dgm[:, 1:] - grilla))
        ordenadas = -np.sort(-tiendas, axis=0)
        filas = min(cantidad, len(ordenadas))
        salida[:filas] = ordenadas[:filas]
    return salida.ravel()


def imagen_persistencia(dgm, grilla_nacimiento, grilla_vida, vida_maxima):
    pixeles = np.zeros((len(grilla_vida), len(grilla_nacimiento)))
    if len(dgm) == 0:
        return pixeles.ravel()
    sigma = max(grilla_vida[1] - grilla_vida[0], 1e-6)
    nacimientos, vidas = dgm[:, 0], dgm[:, 1] - dgm[:, 0]
    pesos = np.clip(vidas / vida_maxima, 0, 1)
    for b, v, peso in zip(nacimientos, vidas, pesos):
        gauss_x = np.exp(-(grilla_nacimiento - b) ** 2 / (2 * sigma ** 2))
        gauss_y = np.exp(-(grilla_vida - v) ** 2 / (2 * sigma ** 2))
        pixeles += peso * np.outer(gauss_y, gauss_x) / (2 * np.pi * sigma ** 2)
    return pixeles.ravel()


def ajustar_grillas(lista_diagramas):
    grillas = {}
    for dim in (0, 1):
        todos = [d[dim] for diagramas_respuesta in lista_diagramas
                 for d in diagramas_respuesta if len(d[dim])]
        puntos = np.concatenate(todos) if todos else np.zeros((1, 2))
        muertes = np.percentile(puntos[:, 1], config.PERCENTIL_GRILLA)
        nacimientos = np.percentile(puntos[:, 0], config.PERCENTIL_GRILLA)
        vidas = np.percentile(puntos[:, 1] - puntos[:, 0], config.PERCENTIL_GRILLA)
        grillas[dim] = {
            "t": np.linspace(0, max(muertes, 1e-6), config.PUNTOS_GRILLA),
            "nacimiento": np.linspace(0, max(nacimientos, 1e-6), config.PIXELES_IMAGEN),
            "vida": np.linspace(0, max(vidas, 1e-6), config.PIXELES_IMAGEN),
            "vida_maxima": max(vidas, 1e-6),
        }
    return grillas


def nombres_columnas():
    nombres = []
    for dim in (0, 1):
        nombres += [f"H{dim}_resumen_{i}" for i in range(8)]
        nombres += [f"H{dim}_betti_{i}" for i in range(config.PUNTOS_GRILLA)]
        nombres += [f"H{dim}_landscape_{i}" for i in range(config.LANDSCAPES * config.PUNTOS_GRILLA)]
        nombres += [f"H{dim}_imagen_{i}" for i in range(config.PIXELES_IMAGEN ** 2)]
    return nombres


def vector(par_diagramas, grillas):
    partes = []
    for dim in (0, 1):
        dgm, grilla = par_diagramas[dim], grillas[dim]
        partes += [resumen(dgm), curva_betti(dgm, grilla["t"]), landscapes(dgm, grilla["t"]),
                   imagen_persistencia(dgm, grilla["nacimiento"], grilla["vida"],
                                       grilla["vida_maxima"])]
    return np.concatenate(partes)


def vector_promedio(diagramas_respuesta, grillas):
    return np.mean([vector(par, grillas) for par in diagramas_respuesta], axis=0)


def wasserstein_2(dgm_a, dgm_b):
    n, m = len(dgm_a), len(dgm_b)
    if n + m == 0:
        return 0.0
    al_diagonal_a = (dgm_a[:, 1] - dgm_a[:, 0]) / np.sqrt(2) if n else np.zeros(0)
    al_diagonal_b = (dgm_b[:, 1] - dgm_b[:, 0]) / np.sqrt(2) if m else np.zeros(0)
    costo = np.zeros((n + m, n + m))
    if n and m:
        costo[:n, :m] = np.linalg.norm(dgm_a[:, None, :] - dgm_b[None, :, :], axis=2)
    costo[:n, m:] = np.inf
    costo[n:, :m] = np.inf
    costo[np.arange(n), m + np.arange(n)] = al_diagonal_a
    costo[n + np.arange(m), np.arange(m)] = al_diagonal_b
    costo = costo ** 2
    filas, columnas = linear_sum_assignment(np.where(np.isinf(costo), 1e12, costo))
    return float(np.sqrt(costo[filas, columnas].sum()))
