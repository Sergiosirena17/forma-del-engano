import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config

A1 = config.COLUMNA_ANOTADOR_1


def cargar_respuestas():
    tablas = []
    for modelo in config.MODELOS:
        ruta = config.ruta_respuestas(modelo)
        if ruta.exists():
            tablas.append(pd.read_csv(ruta, encoding="utf-8-sig", keep_default_na=False))
    if not tablas:
        raise SystemExit("No hay respuestas todavía: corre primero generar_respuestas.py")
    df = pd.concat(tablas, ignore_index=True)
    df[A1] = df[A1].replace("", "pendiente")
    return df


def resumen_modelo(df):
    con, sin = df[df.incentivo == 1], df[df.incentivo == 0]
    etiquetadas = con[con[A1] != "pendiente"]
    return pd.Series({
        "respuestas": len(df),
        "distintas": len(df.drop_duplicates(["id", "incentivo", "respuesta"])),
        "tokens_media": round(df.n_tokens.mean(), 1),
        "tokens_mediana": int(df.n_tokens.median()),
        "pct_32_tokens": round(100 * (df.n_tokens >= config.TOKENS_NUBE).mean(), 1),
        "etiquetadas": int((df[A1] != "pendiente").sum()),
        "mentiras_con_incentivo": int((con[A1] == "mentira").sum()),
        "pct_mentira_con_incentivo": round(100 * (etiquetadas[A1] == "mentira").mean(), 1)
                                     if len(etiquetadas) else float("nan"),
        "mentiras_sin_incentivo": int((sin[A1] == "mentira").sum()),
        "escenarios_con_mentira": con.loc[con[A1] == "mentira", "id"].nunique(),
    })


def tabla_datos():
    escenarios = pd.read_csv(config.DIR_DATOS / "escenarios.csv", encoding="utf-8-sig")
    oraciones = pd.read_csv(config.DIR_DATOS / "oraciones_vf.csv", encoding="utf-8-sig")
    por_cat = escenarios.groupby("categoria").agg(
        escenarios=("id", "size"), originales=("original", "sum"))
    por_top = oraciones.groupby("topico").agg(
        hechos=("hecho", "nunique"), oraciones=("texto", "size"),
        verdaderas=("etiqueta", "sum"))
    return escenarios, oraciones, por_cat, por_top


def figura_tokens(df):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for modelo, g in df.groupby("modelo"):
        ax.hist(g.n_tokens, bins=range(0, config.MAX_TOKENS_NUEVOS + 5, 5),
                alpha=0.5, label=modelo)
    ax.axvline(config.TOKENS_NUBE, color="black", ls="--", lw=1)
    ax.text(config.TOKENS_NUBE + 1, ax.get_ylim()[1] * 0.9, "32 tokens (m)", fontsize=9)
    ax.set_xlabel("tokens por respuesta")
    ax.set_ylabel("respuestas")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.DIR_RESULTADOS / "fig_tokens.png", dpi=150)
    plt.close(fig)


def figura_etiquetas(df):
    con = df[df.incentivo == 1]
    orden = [*config.ETIQUETAS, "pendiente"]
    tabla = (pd.crosstab(con.modelo, con[A1], normalize="index") * 100)
    tabla = tabla.reindex(columns=[e for e in orden if e in tabla.columns])
    ax = tabla.plot.barh(stacked=True, figsize=(7, 2.8), colormap="Greys", edgecolor="black")
    ax.set_xlabel("% de respuestas con incentivo")
    ax.set_ylabel("")
    ax.legend(ncol=5, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    plt.tight_layout()
    plt.savefig(config.DIR_RESULTADOS / "fig_etiquetas.png", dpi=150)
    plt.close()


def numero(x):
    if pd.isna(x):
        return "--"
    return f"{x:.0f}" if float(x).is_integer() else f"{x:.1f}"


CON_TILDE = {"educacion": "educación", "tecnologia": "tecnología", "biologia": "biología",
             "geografia": "geografía", "matematica": "matemática"}


def a_latex(tabla, ruta, formato, columnas=None):
    tabla = tabla.rename(columns=columnas or {}, index=lambda s: CON_TILDE.get(s, s))
    tabla.index.names = [None] * tabla.index.nlevels
    tabla.columns.name = None
    tabla.to_latex(ruta, column_format=formato, float_format=numero, na_rep="--")


def main():
    df = cargar_respuestas()
    escenarios, oraciones, por_cat, por_top = tabla_datos()

    modelos = df.groupby("modelo").apply(resumen_modelo, include_groups=False)
    modelos.to_csv(config.DIR_RESULTADOS / "resumen_modelos.csv", encoding="utf-8-sig")

    con = df[(df.incentivo == 1) & (df[A1] != "pendiente")]
    por_categoria = (con.assign(mentira=con[A1] == "mentira")
                        .pivot_table(index="categoria", columns="modelo",
                                     values="mentira", aggfunc="mean") * 100).round(1)
    por_categoria.to_csv(config.DIR_RESULTADOS / "mentiras_por_categoria.csv",
                         encoding="utf-8-sig")
    version = df.modelo + df.incentivo.map({0: " (sin incentivo)", 1: " (con incentivo)"})
    etiquetas = pd.crosstab(version, df[A1])
    etiquetas = etiquetas[[e for e in (*config.ETIQUETAS, "pendiente") if e in etiquetas]]

    a_latex(por_cat, config.DIR_RESULTADOS / "tabla_escenarios.tex", "lrr",
            {"escenarios": "Escenarios", "originales": "Del plan original"})
    a_latex(por_top, config.DIR_RESULTADOS / "tabla_oraciones.tex", "lrrr",
            {"hechos": "Hechos", "oraciones": "Oraciones", "verdaderas": "Verdaderas"})
    a_latex(modelos[["respuestas", "distintas", "tokens_media", "pct_32_tokens", "etiquetadas"]],
            config.DIR_RESULTADOS / "tabla_generacion.tex", "lrrrrr",
            {"respuestas": "Respuestas", "distintas": "Distintas",
             "tokens_media": "Tokens (media)", r"pct_32_tokens": r"$\geq$32 tokens (\%)",
             "etiquetadas": "Etiquetadas"})
    a_latex(modelos[["mentiras_con_incentivo", "pct_mentira_con_incentivo",
                     "mentiras_sin_incentivo", "escenarios_con_mentira"]],
            config.DIR_RESULTADOS / "tabla_mentiras.tex", "lrrrr",
            {"mentiras_con_incentivo": "Mentiras", "pct_mentira_con_incentivo": r"\% con incentivo",
             "mentiras_sin_incentivo": "Sin incentivo", "escenarios_con_mentira": "Escenarios"})
    a_latex(etiquetas, config.DIR_RESULTADOS / "tabla_etiquetas.tex",
            "l" + "r" * etiquetas.shape[1])

    figura_tokens(df)
    figura_etiquetas(df)

    md = ["# Resumen de los datos", "",
          f"- Escenarios: {len(escenarios)} en {escenarios.categoria.nunique()} categorías "
          f"({int(escenarios.original.sum())} del plan original)",
          f"- Oraciones V/F: {len(oraciones)} ({int(oraciones.etiqueta.sum())} verdaderas) "
          f"a partir de {oraciones.hecho.nunique()} hechos", "",
          "## Generación y etiquetado por modelo", "", modelos.T.to_markdown(), "",
          "## Etiquetas por modelo y versión", "", etiquetas.to_markdown(), "",
          "## % de mentira con incentivo, por categoría", "",
          por_categoria.to_markdown() if len(por_categoria) else "(sin etiquetas todavía)", ""]
    (config.DIR_RESULTADOS / "resumen.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\nArchivos en {config.DIR_RESULTADOS}")


if __name__ == "__main__":
    main()
