"""Funciones de gráficas (matplotlib) con un estilo sencillo y consistente."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Colores fijos por modelo (siempre el mismo color para el mismo modelo)
COLORES = {
    "Base: clase mayoritaria": "#c2c2c2",
    "Base: regla simple": "#666666",
    "KNN": "#257de0",
    "SVM": "#f47230",
    "Red neuronal (MLP)": "#00b894",
}
TINTA, TINTA2, REJILLA = "#191919", "#666666", "#e7e7e7"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": TINTA2,
    "xtick.color": TINTA2, "ytick.color": TINTA2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": TINTA,
    "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def guardar(fig, ruta):
    fig.savefig(ruta)
    plt.close(fig)


def barras_agrupadas(tabla, metricas, titulo, ruta):
    """tabla: DataFrame indexado por modelo con columnas = métricas."""
    modelos = list(tabla.index)
    x = np.arange(len(metricas))
    ancho = 0.8 / len(modelos)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for i, m in enumerate(modelos):
        vals = tabla.loc[m, metricas].to_numpy(dtype=float)
        barras = ax.bar(x + i * ancho - 0.4 + ancho / 2, vals, ancho * 0.92,
                        color=COLORES.get(m, "#257de0"), label=m)
        for b, v in zip(barras, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7, color=TINTA2)
    ax.set_xticks(x, metricas)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="x", visible=False)
    ax.set_title(titulo, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.1))
    guardar(fig, ruta)


def matriz_confusion(cm, titulo, ruta):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.grid(False)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.15)
    etiquetas = ["No riesgo", "En riesgo"]
    ax.set_xticks([0, 1], etiquetas)
    ax.set_yticks([0, 1], etiquetas)
    ax.set_xlabel("Predicción del modelo")
    ax.set_ylabel("Realidad")
    nombres = [["VN", "FP"], ["FN", "VP"]]
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() * 0.6 else TINTA
            ax.text(j, i, f"{nombres[i][j]}\n{cm[i, j]}", ha="center",
                    va="center", color=color, fontsize=12, fontweight="bold")
    ax.set_title(titulo, loc="left", fontsize=10)
    guardar(fig, ruta)


def curvas_roc(curvas, titulo, ruta):
    """curvas: lista de (nombre, fpr, tpr, auc)."""
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], ls="--", color="#c2c2c2", lw=1.2, label="Azar (AUC 0.50)")
    for nombre, fpr, tpr, auc in curvas:
        ax.plot(fpr, tpr, lw=2, color=COLORES.get(nombre), label=f"{nombre} (AUC {auc:.2f})")
    ax.set_xlabel("Tasa de falsos positivos")
    ax.set_ylabel("Tasa de verdaderos positivos (recall)")
    ax.set_title(titulo, loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    guardar(fig, ruta)


def cajas_estabilidad(datos_por_modelo, titulo, ruta):
    """datos_por_modelo: dict nombre -> lista de F1."""
    nombres = list(datos_por_modelo)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    caja = ax.boxplot([datos_por_modelo[n] for n in nombres], patch_artist=True,
                      widths=0.55, medianprops={"color": TINTA, "lw": 1.5})
    for parche, n in zip(caja["boxes"], nombres):
        parche.set_facecolor(COLORES.get(n, "#257de0"))
        parche.set_alpha(0.85)
        parche.set_edgecolor("white")
    ax.set_xticks(range(1, len(nombres) + 1), [n.replace(" (MLP)", "\n(MLP)") for n in nombres],
                  fontsize=8)
    ax.set_ylabel("F2 en el conjunto de prueba")
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.set_title(titulo, loc="left", fontsize=10)
    guardar(fig, ruta)


def barras_horizontales(nombres, valores, errores, titulo, xlabel, ruta, color="#257de0"):
    fig, ax = plt.subplots(figsize=(7, 0.38 * len(nombres) + 1.2))
    y = np.arange(len(nombres))[::-1]
    ax.barh(y, valores, xerr=errores, color=color, height=0.6,
            error_kw={"ecolor": TINTA2, "lw": 1, "capsize": 2})
    ax.set_yticks(y, nombres)
    ax.axvline(0, color="#c2c2c2", lw=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_title(titulo, loc="left", fontsize=10)
    guardar(fig, ruta)


def distribucion_clases(g3, umbral, ruta):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.arange(-0.5, 21, 1)
    ax.hist(g3[g3 >= umbral], bins=bins, color="#257de0", label="Aprobó (G3 ≥ 10)",
            edgecolor="white", linewidth=1)
    ax.hist(g3[g3 < umbral], bins=bins, color="#f47230", label="En riesgo (G3 < 10)",
            edgecolor="white", linewidth=1)
    ax.set_xlabel("Calificación final G3 (escala 0–20)")
    ax.set_ylabel("Número de alumnos")
    ax.grid(axis="x", visible=False)
    ax.set_title("Distribución de la calificación final (n = 649)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    guardar(fig, ruta)


def barras_grupos(tabla, titulo, ruta):
    """tabla con columnas grupo, recall, tasa_fp."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(tabla))
    ax.bar(x - 0.2, tabla["recall"], 0.38, color="#257de0", label="Recall (riesgo detectado)")
    ax.bar(x + 0.2, tabla["tasa_fp"], 0.38, color="#f47230", label="Tasa de falsos positivos")
    for i, (r, f) in enumerate(zip(tabla["recall"], tabla["tasa_fp"])):
        ax.text(i - 0.2, r + 0.01, f"{r:.2f}", ha="center", fontsize=7, color=TINTA2)
        ax.text(i + 0.2, f + 0.01, f"{f:.2f}", ha="center", fontsize=7, color=TINTA2)
    ax.set_xticks(x, tabla["grupo"], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="x", visible=False)
    ax.set_title(titulo, loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    guardar(fig, ruta)
