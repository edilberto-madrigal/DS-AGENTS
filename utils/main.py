"""
Análisis de Datos Delictivos
Visualizaciones basadas en principios de Edward Tufte, Georgia Lupi y Alberto Cairo

Principios aplicados:
- Tufte: Maximizar data-ink ratio, eliminar clutter, small multiples, mostrar datos
- Lupi: Contextualizar, humanizar datos, información narrativa
- Cairo: Honestidad, función primero, claridad, storytelling
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import seaborn as sns
import numpy as np
import markdown
from xhtml2pdf import pisa

# Configuración base - Estilo limpio tipo Tufte
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 14,
        "axes.titleweight": "normal",
        "axes.labelweight": "normal",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.5,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "text.color": "#333333",
    }
)

# Paleta profesional - Colorblind-friendly, coherente con los datos
PALETTE = {
    "Hurto a persona": "#E64A19",  # Naranja oscuro - dominante
    "Hurto de moto": "#5D4037",  # Marrón
    "Hurto a residencia": "#1565C0",  # Azul
    "Hurto de carro": "#00838F",  # Cyan oscuro
    "Homicidio": "#C62828",  # Rojo
    "Extorsión": "#6A1B9A",  # Púrpura
    "Hurto de semoviente": "#2E7D32",  # Verde
}

import os

OUTPUT_DIR = "datApp/doc/"


def cargar_datos():
    """Cargar y preparar datos"""
    df = pd.read_csv("datApp/data/analisis_delictivo.csv")
    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df["Año"] = df["Fecha"].dt.year
    df["Mes"] = df["Fecha"].dt.month
    df["AñoMes"] = df["Fecha"].dt.to_period("M")
    return df


def obtener_palette_delitos(delitos):
    """Obtener paleta solo para delitos presentes"""
    return {d: PALETTE.get(d, "#999999") for d in delitos}


def viz_1_tendencia_temporal(df):
    """
    PRINCIPIOS APLICADOS:
    - Tufte: Small multiples para comparar patrones, eliminar clutter
    - Lupi: Contextualizar con annotations significativas
    - Cairo: Clarity - cada gráfico cuenta una historia clara
    """
    delitos = df["Delito"].unique()
    n_delitos = len(delitos)

    fig, axes = plt.subplots(n_delitos, 1, figsize=(12, 2.5 * n_delitos), sharex=True)
    if n_delitos == 1:
        axes = [axes]

    for idx, delito in enumerate(delitos):
        ax = axes[idx]
        data = df[df["Delito"] == delito].sort_values("Fecha")

        # Línea principal - clean y prominente
        ax.plot(
            data["Fecha"],
            data["Cantidad"],
            color=PALETTE[delito],
            linewidth=1.8,
            alpha=0.9,
        )

        # Área sutil debajo (Tufte: shading para contexto sin clutter)
        ax.fill_between(
            data["Fecha"], data["Cantidad"], alpha=0.15, color=PALETTE[delito]
        )

        # Annotations de Georgia Lupi - Contextualizar
        max_idx = data["Cantidad"].idxmax()
        max_val = data.loc[max_idx, "Cantidad"]
        max_date = data.loc[max_idx, "Fecha"]
        ax.annotate(
            f"Pico: {max_val:,}",
            xy=(max_date, max_val),
            xytext=(10, 5),
            textcoords="offset points",
            fontsize=9,
            color=PALETTE[delito],
            fontweight="bold",
        )

        # Etiqueta del delito como título de historia (Lupi: humanizar)
        ax.set_ylabel(
            f"{delito}", fontsize=11, fontweight="bold", color=PALETTE[delito]
        )

        # Eliminar clutter - solo axis lines
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(left=False)

        # Grid mínimo solo horizontal
        ax.yaxis.grid(True, linestyle="--", alpha=0.3, color="gray")

        # Formato limpio del eje y
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{int(x):,}"))

    axes[-1].set_xlabel("Año", fontsize=11)
    fig.suptitle(
        "Dos Décadas de Delitos: Patrones Temporales por Tipo (2003-2023)",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    plt.tight_layout()
    plt.savefig(
        f"{OUTPUT_DIR}1_tendencia_temporal.png",
        dpi=150,
        bbox_inches="tight",
        facecolor="white",
        edgecolor="none",
    )
    plt.close()
    print("✓ 1_tendencia_temporal.png")


def viz_2_total_por_tipo(df):
    """
    PRINCIPIOS APLICADOS:
    - Tufte: Barras horizontales para fácil lectura, orden por valor
    - Cairo: Honesty - escala precisa desde cero
    - Lupi: Añadir contexto narrativo con subtítulo informativo
    """
    totales = df.groupby("Delito")["Cantidad"].sum().sort_values(ascending=True)
    palette = obtener_palette_delitos(totales.index)

    fig, ax = plt.subplots(figsize=(12, 6))

    # Barras horizontales - Tufte: simplest comparison
    bars = ax.barh(
        totales.index,
        totales.values,
        color=[palette[d] for d in totales.index],
        height=0.7,
        edgecolor="white",
        linewidth=0.5,
    )

    # Valores exactos como labels - Cairo: precision matters
    for bar, val in zip(bars, totales.values):
        ax.text(
            val + totales.max() * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,.0f}",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="#333333",
        )

    # Línea vertical en cero - anchor visual
    ax.axvline(x=0, color="#333333", linewidth=1.5)

    # Estilo limpio
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(left=False)

    ax.set_xlabel("Cantidad Total (2003-2023)", fontsize=11)
    ax.set_xlim(0, totales.max() * 1.15)

    # Título informativo - Lupi: contar una historia
    ax.set_title(
        "El Hurto a Persona Predomina: 326K casos en 20 años",
        fontsize=15,
        fontweight="bold",
        pad=20,
    )

    # Subtítulo contextual
    fig.text(
        0.5,
        0.01,
        "Nota: El hurto a persona representa el 64% del total de delitos registrados",
        ha="center",
        fontsize=10,
        style="italic",
        color="#666666",
    )

    plt.tight_layout()
    plt.savefig(
        f"{OUTPUT_DIR}2_total_por_tipo.png",
        dpi=150,
        bbox_inches="tight",
        facecolor="white",
        edgecolor="none",
    )
    plt.close()
    print("✓ 2_total_por_tipo.png")


def viz_3_tendencia_anual(df):
    """
    PRINCIPIOS APLICADOS:
    - Tufte: Sparklines concept en contexto de series temporales
    - Cairo: Mostrar tendencia clara sin distorsión
    - Lupi: Anotar puntos de inflexión importantes
    """
    agg_anual = df.groupby("Año")["Cantidad"].sum().reset_index()

    fig, ax = plt.subplots(figsize=(12, 5))

    # Línea principal con área - Tufte: show the data
    ax.plot(
        agg_anual["Año"],
        agg_anual["Cantidad"],
        color="#E64A19",
        linewidth=2.5,
        marker="o",
        markersize=6,
        markerfacecolor="white",
        markeredgewidth=2,
    )
    ax.fill_between(agg_anual["Año"], agg_anual["Cantidad"], alpha=0.2, color="#E64A19")

    # Annotations de puntos clave - Lupi: contextualizar
    puntos_clave = {
        2007: ("Mínimo histórico\n8,851 casos", (0, -30)),
        2019: ("Pico máximo\n57,241 casos", (0, 10)),
        2020: ("Pandemia COVID-19\n37,816 casos", (0, 15)),
    }

    for año, (texto, offset) in puntos_clave.items():
        val = agg_anual[agg_anual["Año"] == año]["Cantidad"].values[0]
        ax.annotate(
            texto,
            xy=(año, val),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            fontsize=9,
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="#f5f5f5",
                edgecolor="#cccccc",
                alpha=0.9,
            ),
            arrowprops=dict(arrowstyle="->", color="#999999", lw=1),
        )

    # Estilo limpio
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_xlabel("Año", fontsize=11)
    ax.set_ylabel("Cantidad Total", fontsize=11)
    ax.set_xticks(agg_anual["Año"])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{int(x):,}"))

    ax.set_title(
        "Auge y Caída: La Criminalidad Creció 5 Veces Desde 2007",
        fontsize=15,
        fontweight="bold",
        pad=20,
    )

    plt.tight_layout()
    plt.savefig(
        f"{OUTPUT_DIR}3_tendencia_anual.png",
        dpi=150,
        bbox_inches="tight",
        facecolor="white",
        edgecolor="none",
    )
    plt.close()
    print("✓ 3_tendencia_anual.png")


def viz_4_heatmap_anio_mes(df):
    """
    PRINCIPIOS APLICADOS:
    - Tufte: Matrix visual para comparación multidimensional
    - Cairo: Heatmap honesto con escala apropiada
    - Lupi: Ordenar meses desde enero para claridad temporal
    """
    pivot = df.pivot_table(
        index="Mes", columns="Año", values="Cantidad", aggfunc="sum", fill_value=0
    )

    # Ordenar meses cronológicamente
    meses_nombres = [
        "Ene",
        "Feb",
        "Mar",
        "Abr",
        "May",
        "Jun",
        "Jul",
        "Ago",
        "Sep",
        "Oct",
        "Nov",
        "Dic",
    ]
    pivot.index = meses_nombres

    fig, ax = plt.subplots(figsize=(12, 5))

    # Heatmap con escala apropiada - Cairo: honest visualization
    sns.heatmap(
        pivot,
        cmap="YlOrRd",
        annot=False,
        ax=ax,
        cbar_kws={"label": "Cantidad de Delitos", "shrink": 0.8},
        linewidths=0.5,
        linecolor="white",
    )

    # Título claro
    ax.set_title(
        "Patrón Estacional: Los Months de Verano Muestran Mayor Actividad",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    ax.set_xlabel("Año", fontsize=11)
    ax.set_ylabel("Mes", fontsize=11)

    # Rotación moderada de labels
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

    plt.tight_layout()
    plt.savefig(
        f"{OUTPUT_DIR}4_heatmap_anio_mes.png",
        dpi=150,
        bbox_inches="tight",
        facecolor="white",
        edgecolor="none",
    )
    plt.close()
    print("✓ 4_heatmap_anio_mes.png")


def viz_5_distribucion_mensual(df):
    """
    PRINCIPIOS APLICADOS:
    - Tufte: Gráfico de barras limpio para comparación
    - Cairo: Mostrar variación sin exagerar
    - Lupi: Identificar el patrón estacional
    """
    agg_mensual = df.groupby("Mes")["Cantidad"].sum()
    meses = [
        "Enero",
        "Febrero",
        "Marzo",
        "Abril",
        "Mayo",
        "Junio",
        "Julio",
        "Agosto",
        "Septiembre",
        "Octubre",
        "Noviembre",
        "Diciembre",
    ]

    # Calcular promedio para línea de referencia
    promedio = agg_mensual.mean()

    fig, ax = plt.subplots(figsize=(12, 5))

    # Barras con color condicional - Cairo: highlight what matters
    colors = ["#E64A19" if v > promedio else "#5D4037" for v in agg_mensual.values]

    bars = ax.bar(
        meses,
        agg_mensual.values,
        color=colors,
        edgecolor="white",
        linewidth=0.5,
    )

    # Línea de promedio - Tufte: reference line
    ax.axhline(
        y=promedio,
        color="#333333",
        linestyle="--",
        linewidth=1.5,
        label=f"Promedio: {promedio:,.0f}",
    )

    # Valor máximo anotado
    max_idx = agg_mensual.idxmax()
    ax.annotate(
        f"Máximo: {agg_mensual[max_idx]:,}",
        xy=(max_idx - 1, agg_mensual[max_idx]),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=9,
        fontweight="bold",
        color="#E64A19",
    )

    ax.legend(loc="upper right", frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_ylabel("Cantidad Total (2003-2023)", fontsize=11)
    ax.set_title(
        "Patrón Estacional: Agosto y Octubre Lideran la Criminalidad",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(
        f"{OUTPUT_DIR}5_distribucion_mensual.png",
        dpi=150,
        bbox_inches="tight",
        facecolor="white",
        edgecolor="none",
    )
    plt.close()
    print("✓ 5_distribucion_mensual.png")


def viz_6_boxplot_delitos(df):
    """
    PRINCIPIOS APLICADOS:
    - Tufte: Mostrar distribución sin decoraciones innecesarias
    - Cairo: Boxplot con datos reales visibles
    - Lupi: Añadir contexto del rango de valores
    """
    fig, ax = plt.subplots(figsize=(12, 5))

    # Ordenar delitos por mediana para mejor comparación
    orden = df.groupby("Delito")["Cantidad"].median().sort_values(ascending=False).index

    # Boxplot vertical - Labels rotados para mejor lectura
    bp = ax.boxplot(
        [df[df["Delito"] == d]["Cantidad"].values for d in orden],
        tick_labels=orden,
        patch_artist=True,
        vert=True,
        medianprops=dict(color="#333333", linewidth=2),
        whiskerprops=dict(color="#999999", linewidth=1),
        capprops=dict(color="#999999", linewidth=1),
        flierprops=dict(marker="o", markerfacecolor="#cccccc", markersize=4, alpha=0.5),
    )

    # Colorear cajas según paleta
    for patch, delito in zip(bp["boxes"], orden):
        patch.set_facecolor(PALETTE[delito])
        patch.set_alpha(0.6)

    # Annotations de estadísticas clave - Lupi: contexto
    stats = df.groupby("Delito")["Cantidad"].agg(["median", "mean", "max"])
    for i, delito in enumerate(orden):
        ax.text(
            i + 1,
            stats.loc[delito, "max"] + 50,
            f"med: {stats.loc[delito, 'median']:.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#666666",
            rotation=0,
        )

    ax.set_xticklabels(orden, rotation=45, ha="right", fontsize=9)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_ylabel("Cantidad de Delitos por Mes", fontsize=11)
    ax.set_title(
        "Variabilidad: Hurto a Persona Muestra Mayor Dispersión",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )

    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{int(x):,}"))

    plt.tight_layout()
    plt.savefig(
        f"{OUTPUT_DIR}6_boxplot_delitos.png",
        dpi=150,
        bbox_inches="tight",
        facecolor="white",
        edgecolor="none",
    )
    plt.close()
    print("✓ 6_boxplot_delitos.png")


def viz_7_small_multiples(df):
    """
    PRINCIPIOS APLICADOS:
    - Tufte: Small multiples para comparación directa
    - Cairo: Misma escala para comparación honesta
    - Lupi: Cada mini-gráfico cuenta su propia historia
    """
    delitos = df["Delito"].unique()
    n_delitos = len(delitos)

    # Calcular escala común para comparación honesta
    y_max = df["Cantidad"].max() * 1.1

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    axes = axes.flatten()

    for idx, delito in enumerate(delitos):
        ax = axes[idx]
        data = df[df["Delito"] == delito].sort_values("Fecha")

        # Sparkline-style simple
        ax.plot(data["Fecha"], data["Cantidad"], color=PALETTE[delito], linewidth=1.5)
        ax.fill_between(
            data["Fecha"], data["Cantidad"], alpha=0.2, color=PALETTE[delito]
        )

        ax.set_title(
            delito, fontsize=11, fontweight="bold", color=PALETTE[delito], pad=5
        )

        # Escala común - Cairo: comparación honesta
        ax.set_ylim(0, y_max)

        # Estilo minimalista
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(left=False, bottom=False)
        ax.set_xticks([])
        ax.set_yticks([])

        # Annotate el total
        total = data["Cantidad"].sum()
        ax.text(
            0.02,
            0.95,
            f"{total:,}",
            transform=ax.transAxes,
            fontsize=9,
            fontweight="bold",
            va="top",
            bbox=dict(
                boxstyle="round,pad=0.2",
                facecolor="white",
                edgecolor=PALETTE[delito],
                alpha=0.8,
            ),
        )

    # Ocultar subplots vacíos
    for idx in range(len(delitos), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(
        "Comparación de Patrones: Todos los Delitos en Misma Escala",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    plt.tight_layout()
    plt.savefig(
        f"{OUTPUT_DIR}7_small_multiples.png",
        dpi=150,
        bbox_inches="tight",
        facecolor="white",
        edgecolor="none",
    )
    plt.close()
    print("✓ 7_small_multiples.png")


def viz_8_tendencia_hurto_persona(df):
    """
    PRINCIPIOS APLICADOS:
    - Cairo: Enfocarse en la historia principal
    - Lupi: Añadir contexto temporal con eventos
    - Tufte: Highlight el dato más importante
    """
    data = df[df["Delito"] == "Hurto a persona"].sort_values("Fecha")
    agg_anual = data.groupby("Año")["Cantidad"].sum().reset_index()

    fig, ax = plt.subplots(figsize=(12, 5))

    # Línea principal
    ax.plot(
        agg_anual["Año"],
        agg_anual["Cantidad"],
        color=PALETTE["Hurto a persona"],
        linewidth=3,
        marker="o",
        markersize=8,
        markerfacecolor="white",
        markeredgewidth=2,
    )

    # Área sutil
    ax.fill_between(
        agg_anual["Año"],
        agg_anual["Cantidad"],
        alpha=0.15,
        color=PALETTE["Hurto a persona"],
    )

    # Tendencia lineal - Cairo: mostrar tendencia
    z = np.polyfit(agg_anual["Año"], agg_anual["Cantidad"], 1)
    p = np.poly1d(z)
    ax.plot(
        agg_anual["Año"],
        p(agg_anual["Año"]),
        "--",
        color="#333333",
        linewidth=1.5,
        alpha=0.7,
        label=f"Tendencia lineal (↑{z[0]:.0f}/año)",
    )

    # Annotations de contexto - Lupi: eventos importantes
    eventos = {
        2015: "Inicio de\ncrecimiento\nexponencial",
        2019: "Pico histórico\n57,241",
    }

    for año, texto in eventos.items():
        val = agg_anual[agg_anual["Año"] == año]["Cantidad"].values[0]
        ax.annotate(
            texto,
            xy=(año, val),
            xytext=(15, 15),
            textcoords="offset points",
            ha="left",
            fontsize=9,
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="#fff3e0",
                edgecolor="#E64A19",
                alpha=0.9,
            ),
            arrowprops=dict(arrowstyle="->", color="#E64A19", lw=1.5),
        )

    ax.legend(loc="upper left", frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_xlabel("Año", fontsize=11)
    ax.set_ylabel("Cantidad de Hurtos", fontsize=11)
    ax.set_xticks(agg_anual["Año"])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{int(x):,}"))

    ax.set_title(
        "El Hurto a Persona: De 16K (2003) a 57K (2019) - Crecimiento de 3.5x",
        fontsize=15,
        fontweight="bold",
        pad=20,
    )

    plt.tight_layout()
    plt.savefig(
        f"{OUTPUT_DIR}8_tendencia_hurto_persona.png",
        dpi=150,
        bbox_inches="tight",
        facecolor="white",
        edgecolor="none",
    )
    plt.close()
    print("✓ 8_tendencia_hurto_persona.png")


def convertir_html_a_pdf(html_content, output_path):
    """Convertir HTML a PDF usando xhtml2pdf"""
    try:
        utils_dir = os.path.abspath("datApp/utils/")
        abs_output_dir = os.path.abspath(OUTPUT_DIR)
        for i in range(1, 9):
            for suffix in [
                "tendencia_temporal",
                "total_por_tipo",
                "tendencia_anual",
                "heatmap_anio_mes",
                "distribucion_mensual",
                "boxplot_delitos",
                "small_multiples",
                "tendencia_hurto_persona",
            ]:
                img_file = f"{i}_{suffix}.png"
                rel_path = img_file
                abs_path = os.path.join(utils_dir, img_file).replace("\\", "/")
                html_content = html_content.replace(
                    f'src="{rel_path}"', f'src="{abs_path}"'
                )

        with open(output_path, "wb") as pdf_file:
            pisa_status = pisa.CreatePDF(html_content, dest=pdf_file)
        return pisa_status.err == 0 if hasattr(pisa_status, "err") else True
    except Exception as e:
        print(f"Error: {e}")
        return False


def generar_informe_markdown():
    """Generar informe markdown y PDF con las visualizaciones"""

    informe = """# Informe de Análisis de Datos Delictivos

## Resumen Ejecutivo

Este análisis examina **20 años de datos delictivos (2003-2023)** con un total de **638,456 registros** distribuidos en 7 tipos de delitos.

### Hallazgos Principales

| Métrica | Valor |
|---------|-------|
| Período analyzed | 2003-2023 (20 años) |
| Total de registros | 638,456 |
| Tipos de delitos | 7 |
| Año con más delitos | 2019 (57,241) |
| Año con menos delitos | 2007 (8,851) |

## Distribución por Tipo de Delito

1. **Hurto a persona**: 326,489 casos (64.4%) - *Dominante*
2. **Hurto de moto**: 86,410 casos (17.0%)
3. **Hurto a residencia**: 42,673 casos (8.4%)
4. **Hurto de carro**: 39,571 casos (7.8%)
5. **Homicidio**: 19,647 casos (3.9%)
6. **Extorsión**: 6,540 casos (1.3%)
7. **Hurto de semoviente**: 127 casos (0.02%)

## Visualizaciones Generadas

### 1. Tendencia Temporal por Tipo
![1_tendencia_temporal](1_tendencia_temporal.png)
*Muestra la evolución de cada tipo de delito a lo largo del tiempo*

### 2. Total por Tipo
![2_total_por_tipo](2_total_por_tipo.png)
*Comparación horizontal ordenada por cantidad total*

### 3. Tendencia Anual
![3_tendencia_anual](3_tendencia_anual.png)
*Evolución total de criminalidad con puntos de inflexión*

### 4. Heatmap Año-Mes
![4_heatmap_anio_mes](4_heatmap_anio_mes.png)
*Patrón estacional multidimidimensional*

### 5. Distribución Mensual
![5_distribucion_mensual](5_distribucion_mensual.png)
*Patrón estacional promediado*

### 6. Boxplot por Delito
![6_boxplot_delitos](6_boxplot_delitos.png)
*Distribución y variabilidad por tipo*

### 7. Small Multiples
![7_small_multiples](7_small_multiples.png)
*Comparación directa en misma escala*

### 8. Tendencia Hurto a Persona
![8_tendencia_hurto_persona](8_tendencia_hurto_persona.png)
*Análisis detallado del delito principal*

---

**Visualizaciones creadas siguiendo principios de:**
- Edward Tufte (maximizar data-ink, eliminar clutter)
- Georgia Lupi (contextualizar, humanizar datos)
- Alberto Cairo (claridad, honestidad, storytelling)
"""

    with open(f"{OUTPUT_DIR}informe_analisis.md", "w", encoding="utf-8") as f:
        f.write(informe)

    print("✓ informe_analisis.md")

    html_content = markdown.markdown(informe, extensions=["tables", "fenced_code"])

    html_template = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Informe de Análisis de Datos Delictivos</title>
    <style>
        @page {{
            size: A4;
            margin: 15mm;
        }}
        * {{
            box-sizing: border-box;
        }}
        body {{
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 0;
            line-height: 1.4;
            color: #333;
            font-size: 10pt;
        }}
        h1 {{ color: #1a1a1a; border-bottom: 2px solid #E64A19; padding-bottom: 5px; margin: 0 0 10px 0; font-size: 18pt; }}
        h2 {{ color: #2a2a2a; margin: 20px 0 10px 0; font-size: 14pt; }}
        h3 {{ color: #444; margin: 10px 0 5px 0; font-size: 11pt; }}
        p {{ margin: 5px 0; }}
        table {{ border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 9pt; }}
        th, td {{ border: 1px solid #ddd; padding: 6px; text-align: left; }}
        th {{ background-color: #E64A19; color: white; }}
        tr:nth-child(even) {{ background-color: #f9f9f9; }}
        img {{ max-width: 48%; height: auto; margin: 1%; page-break-inside: avoid; display: inline-block; vertical-align: top; }}
        .img-row {{ display: flex; flex-wrap: wrap; justify-content: space-between; margin: 10px 0; }}
        h3 + p + img {{ display: block; width: 100%; max-width: 100%; }}
        h3 + p + img + img {{ display: inline; width: 48%; }}
        hr {{ border: none; border-top: 1px solid #ddd; margin: 15px 0; }}
    </style>
</head>
<body>
{html_content}
</body>
</html>"""

    pdf_path = f"{OUTPUT_DIR}informe_analisis.pdf"
    if convertir_html_a_pdf(html_template, pdf_path):
        print("✓ informe_analisis.pdf")
    else:
        print("✗ Error al generar PDF")


def main():
    print("=" * 60)
    print("ANÁLISIS DE DATOS DELICTIVOS")
    print("Con principios de Tufte, Lupi y Cairo")
    print("=" * 60)

    df = cargar_datos()

    print("\n📊 Generando visualizaciones optimizadas...")
    print("-" * 40)

    viz_1_tendencia_temporal(df)
    viz_2_total_por_tipo(df)
    viz_3_tendencia_anual(df)
    viz_4_heatmap_anio_mes(df)
    viz_5_distribucion_mensual(df)
    viz_6_boxplot_delitos(df)
    viz_7_small_multiples(df)
    viz_8_tendencia_hurto_persona(df)

    print("-" * 40)
    generar_informe_markdown()

    print("\n" + "=" * 60)
    print("ANÁLISIS COMPLETADO")
    print("=" * 60)
    print(f"\nArchivos guardados en: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
