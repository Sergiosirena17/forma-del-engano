import shutil

import config

DIR_TESIS = config.DIR_TESIS
FIGURAS = ["fisher_modelos.png", "qwen3-8b_nube_mentira_vs_honesta.png", "auroc_modelos.png",
           "cambios_modelos.png", "llama3.1-8b_poblacion.png", "qwen3-8b_mapa_respuestas.png",
           "nube_completa_modelos.png"]
TABLAS = ["tabla_conteos.tex", "tabla_detectores.tex", "tabla_comparaciones.tex", "tabla_cambios.tex",
          "tabla_poblacion.tex", "tabla_poblacion_condiciones.tex", "tabla_que_captura.tex",
          "tabla_nube_completa.tex"]


def main():
    (DIR_TESIS / "tablas").mkdir(exist_ok=True)
    for nombre in FIGURAS:
        shutil.copy(config.DIR_FIGURAS / nombre, DIR_TESIS / "figs" / nombre)
    for nombre in TABLAS:
        shutil.copy(config.DIR_RESULTADOS / nombre, DIR_TESIS / "tablas" / nombre)
    print(f"{len(FIGURAS)} figuras y {len(TABLAS)} tablas copiadas a {DIR_TESIS}")


if __name__ == "__main__":
    main()
