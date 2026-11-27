"""Primitivas estatísticas compartilhadas: tamanhos de efeito e correção de múltiplos testes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from statsmodels.stats.multitest import multipletests

METODOS_CORRECAO = {"fdr_bh": "fdr_bh", "bonferroni": "bonferroni"}


def cramer_v_corrigido(tabela_contingencia: pd.DataFrame | np.ndarray) -> float:
    """Cramér's V com correção de viés (Bergsma); 0 para tabelas degeneradas."""
    observado = np.asarray(tabela_contingencia, dtype=float)
    observado = observado[observado.sum(axis=1) > 0][:, observado.sum(axis=0) > 0]
    linhas, colunas = observado.shape
    total = observado.sum()
    if linhas < 2 or colunas < 2 or total < 2:
        return 0.0

    qui_quadrado = chi2_contingency(observado, correction=False)[0]
    fi2 = max(0.0, qui_quadrado / total - (linhas - 1) * (colunas - 1) / (total - 1))
    linhas_corrigidas = linhas - (linhas - 1) ** 2 / (total - 1)
    colunas_corrigidas = colunas - (colunas - 1) ** 2 / (total - 1)
    denominador = min(linhas_corrigidas - 1, colunas_corrigidas - 1)
    return float(np.sqrt(fi2 / denominador)) if denominador > 0 else 0.0


def correlacao_biserial_ranks(estatistica_u: float, tamanho_a: int, tamanho_b: int) -> float:
    """Correlação rank-biserial a partir do U do grupo A (positiva quando A tende a ser maior)."""
    return 2 * estatistica_u / (tamanho_a * tamanho_b) - 1


def corrigir_p_valores(
    p_valores: list[float], metodo: str = "fdr_bh", nivel_significancia: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """Devolve (p ajustados, rejeições). Lista vazia devolve arrays vazios."""
    if len(p_valores) == 0:
        return np.array([]), np.array([], dtype=bool)
    rejeitados, ajustados, _, _ = multipletests(
        p_valores, alpha=nivel_significancia, method=METODOS_CORRECAO[metodo]
    )
    return ajustados, rejeitados


# Limiares de Cohen (pequeno, médio, grande) por medida de tamanho de efeito.
LIMITES_MAGNITUDE = {
    "d_cohen": (0.2, 0.5, 0.8),
    "rank_biserial": (0.1, 0.3, 0.5),
    "eta_quadrado": (0.01, 0.06, 0.14),
    "eta_quadrado_h": (0.01, 0.06, 0.14),
    "correlacao": (0.1, 0.3, 0.5),
    "cramer_v": (0.1, 0.3, 0.5),
}
NOMES_MAGNITUDE = ("desprezivel", "pequeno", "medio", "grande")


def classificar_magnitude(tipo_efeito: str, valor: float) -> str:
    limites = LIMITES_MAGNITUDE[tipo_efeito]
    return NOMES_MAGNITUDE[sum(abs(valor) >= limite for limite in limites)]


def forca_do_efeito(tipo_efeito: str, valor: float) -> float:
    """Leva qualquer medida de efeito para [0, 1], para ranquear associações de tipos diferentes."""
    valor = abs(valor)
    if tipo_efeito == "d_cohen":
        return float(valor / np.sqrt(valor**2 + 4))
    if tipo_efeito in ("eta_quadrado", "eta_quadrado_h"):
        return float(np.sqrt(min(valor, 1.0)))
    return float(min(valor, 1.0))
