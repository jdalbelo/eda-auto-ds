"""Gráficos do relatório, devolvidos como PNG em base64 para embutir no HTML."""

from __future__ import annotations

from base64 import b64encode
from io import BytesIO

import numpy as np
import seaborn as sns
from matplotlib.figure import Figure
from scipy import stats

from eda_auto_ds.idiomas import Tradutor

DPI = 100
COR_PRINCIPAL = "#3b6ea5"
LIMITE_ANOTACAO_HEATMAP = 12
LIMITE_ROTULO = 28


def _em_base64(figura: Figure) -> str:
    buffer = BytesIO()
    figura.savefig(buffer, format="png", dpi=DPI, bbox_inches="tight")
    return b64encode(buffer.getvalue()).decode("ascii")


def _encurtar(texto: str) -> str:
    texto = str(texto)
    return texto if len(texto) <= LIMITE_ROTULO else texto[: LIMITE_ROTULO - 1] + "…"


def distribuicao_numerica(valores: np.ndarray, coluna: str, tradutor: Tradutor) -> str:
    """Histograma, boxplot e Q-Q normal lado a lado."""
    figura = Figure(figsize=(10, 3))
    eixos = figura.subplots(1, 3)
    eixos[0].hist(valores, bins=30, color=COR_PRINCIPAL, edgecolor="white")
    eixos[0].set_title(tradutor.t("graficos.histograma", coluna=_encurtar(coluna)))
    eixos[1].boxplot(
        valores, orientation="horizontal", patch_artist=True, boxprops={"facecolor": COR_PRINCIPAL}
    )
    eixos[1].set_title(tradutor.t("graficos.boxplot"))
    eixos[1].set_yticks([])
    stats.probplot(valores, dist="norm", plot=eixos[2])
    eixos[2].set_title(tradutor.t("graficos.qq"))
    eixos[2].set_xlabel(tradutor.t("graficos.quantis_teoricos"))
    eixos[2].set_ylabel(tradutor.t("graficos.quantis_amostrais"))
    figura.tight_layout()
    return _em_base64(figura)


def barras_horizontais(rotulos: list, valores: list[float], titulo: str, rotulo_eixo: str) -> str:
    altura = max(2.2, 0.32 * len(rotulos) + 1.0)
    figura = Figure(figsize=(7, altura))
    eixo = figura.subplots()
    posicoes = np.arange(len(rotulos))
    eixo.barh(posicoes, valores, color=COR_PRINCIPAL)
    eixo.set_yticks(posicoes, [_encurtar(r) for r in rotulos])
    eixo.invert_yaxis()
    eixo.set_title(titulo)
    eixo.set_xlabel(rotulo_eixo)
    figura.tight_layout()
    return _em_base64(figura)


def matriz_correlacao(colunas: list[str], valores: list[list[float]], titulo: str) -> str:
    matriz = np.array(valores, dtype=float)
    lado = max(4.5, 0.55 * len(colunas) + 2)
    figura = Figure(figsize=(lado, lado * 0.85))
    eixo = figura.subplots()
    sns.heatmap(
        matriz,
        ax=eixo,
        vmin=-1,
        vmax=1,
        cmap="coolwarm",
        annot=len(colunas) <= LIMITE_ANOTACAO_HEATMAP,
        fmt=".2f",
        xticklabels=[_encurtar(c) for c in colunas],
        yticklabels=[_encurtar(c) for c in colunas],
    )
    eixo.set_title(titulo)
    figura.tight_layout()
    return _em_base64(figura)
