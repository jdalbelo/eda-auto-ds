"""Valores ausentes: resumo, teste MCAR de Little e mecanismo provável por coluna."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.estatistica import (
    correlacao_biserial_ranks,
    corrigir_p_valores,
    cramer_v_corrigido,
)
from eda_auto_ds.tipos import TIPOS_NUMERICOS, TipoVariavel

MAXIMO_COLUNAS_MCAR = 30
TAMANHO_MINIMO_GRUPO = 5
EFEITO_MINIMO_ASSOCIACAO = 0.1
TIPOS_IGNORADOS_NA_ASSOCIACAO = (
    TipoVariavel.IDENTIFICADOR,
    TipoVariavel.CONSTANTE,
    TipoVariavel.TEXTO_LIVRE,
    TipoVariavel.DATETIME,
)


def resumir_ausentes(tabela: pd.DataFrame) -> dict:
    ausentes = tabela.isna()
    por_linha = ausentes.sum(axis=1)
    por_coluna = {
        coluna: {
            "quantidade": int(quantidade),
            "percentual": float(100 * quantidade / len(tabela)),
        }
        for coluna, quantidade in ausentes.sum().items()
        if quantidade > 0
    }
    return {
        "total_celulas_ausentes": int(ausentes.to_numpy().sum()),
        "por_coluna": por_coluna,
        "linhas_com_ausentes": int((por_linha > 0).sum()),
        "percentual_linhas_com_ausentes": float(100 * (por_linha > 0).mean()),
        "maximo_ausentes_por_linha": int(por_linha.max()),
    }


def _estimar_media_e_covariancia(
    matriz: np.ndarray, iteracoes: int = 200, tolerancia: float = 1e-5
):
    """Máxima verossimilhança normal multivariada com ausentes, via EM."""
    total_linhas, total_colunas = matriz.shape
    media = np.nanmean(matriz, axis=0)
    covariancia = np.diag(np.nanvar(matriz, axis=0) + 1e-6)
    padroes, indices = np.unique(~np.isnan(matriz), axis=0, return_inverse=True)
    indices = indices.ravel()

    for _ in range(iteracoes):
        soma_linear = np.zeros(total_colunas)
        soma_quadratica = np.zeros((total_colunas, total_colunas))
        for numero_padrao, observado in enumerate(padroes):
            linhas = matriz[indices == numero_padrao].copy()
            faltante = ~observado
            if faltante.any():
                cov_oo = covariancia[np.ix_(observado, observado)]
                cov_fo = covariancia[np.ix_(faltante, observado)]
                coeficientes = np.linalg.solve(cov_oo, cov_fo.T).T
                desvio = linhas[:, observado] - media[observado]
                linhas[:, faltante] = media[faltante] + desvio @ coeficientes.T
                condicional = covariancia[np.ix_(faltante, faltante)] - coeficientes @ cov_fo.T
                correcao = np.zeros((total_colunas, total_colunas))
                correcao[np.ix_(faltante, faltante)] = condicional * len(linhas)
                soma_quadratica += correcao
            soma_linear += linhas.sum(axis=0)
            soma_quadratica += linhas.T @ linhas
        nova_media = soma_linear / total_linhas
        nova_covariancia = soma_quadratica / total_linhas - np.outer(nova_media, nova_media)
        nova_covariancia += np.eye(total_colunas) * 1e-8
        mudanca = max(
            np.abs(nova_media - media).max(), np.abs(nova_covariancia - covariancia).max()
        )
        media, covariancia = nova_media, nova_covariancia
        if mudanca < tolerancia:
            break
    return media, covariancia, padroes, indices


def _estatistica_little(matriz, media, covariancia, padroes, indices):
    estatistica = 0.0
    soma_observadas = 0
    for numero_padrao, observado in enumerate(padroes):
        if not observado.any():
            continue
        linhas = matriz[indices == numero_padrao][:, observado]
        desvio = linhas.mean(axis=0) - media[observado]
        cov_oo = covariancia[np.ix_(observado, observado)]
        estatistica += len(linhas) * desvio @ np.linalg.solve(cov_oo, desvio)
        soma_observadas += int(observado.sum())
    return float(estatistica), soma_observadas - matriz.shape[1]


def testar_mcar_little(
    tabela: pd.DataFrame, tipos: dict[str, TipoVariavel], configuracao: Configuracao
) -> dict:
    """Teste de Little nas colunas numéricas; devolve o motivo quando não é aplicável."""
    colunas = [
        coluna
        for coluna, tipo in tipos.items()
        if tipo in TIPOS_NUMERICOS and pd.api.types.is_numeric_dtype(tabela[coluna])
    ]
    if len(colunas) < 2:
        return {"aplicavel": False, "motivo": "poucas_colunas"}
    if len(colunas) > MAXIMO_COLUNAS_MCAR:
        return {"aplicavel": False, "motivo": "colunas_demais"}
    if not tabela[colunas].isna().any().any():
        return {"aplicavel": False, "motivo": "sem_ausentes"}

    base = tabela[colunas]
    if len(base) > configuracao.limite_linhas_testes_caros:
        base = base.sample(
            configuracao.limite_linhas_testes_caros, random_state=configuracao.semente_aleatoria
        )
    matriz = base.dropna(how="all").to_numpy(dtype=float)

    if len(np.unique(~np.isnan(matriz), axis=0)) < 2:
        return {"aplicavel": False, "motivo": "padrao_unico"}
    try:
        media, covariancia, padroes, indices = _estimar_media_e_covariancia(matriz)
        estatistica, graus_liberdade = _estatistica_little(
            matriz, media, covariancia, padroes, indices
        )
    except np.linalg.LinAlgError:
        return {"aplicavel": False, "motivo": "matriz_singular"}
    if graus_liberdade <= 0:
        return {"aplicavel": False, "motivo": "padrao_unico"}

    p_valor = float(stats.chi2.sf(estatistica, graus_liberdade))
    return {
        "aplicavel": True,
        "estatistica": estatistica,
        "graus_liberdade": graus_liberdade,
        "p_valor": p_valor,
        "rejeita_mcar": p_valor < configuracao.nivel_significancia,
        "colunas": colunas,
    }


def _associar_indicador_numerico(indicador: pd.Series, outra: pd.Series):
    valida = outra.notna()
    com_ausencia = outra[valida & indicador]
    sem_ausencia = outra[valida & ~indicador]
    if min(len(com_ausencia), len(sem_ausencia)) < TAMANHO_MINIMO_GRUPO:
        return None
    resultado = stats.mannwhitneyu(com_ausencia, sem_ausencia, alternative="two-sided")
    efeito = correlacao_biserial_ranks(resultado.statistic, len(com_ausencia), len(sem_ausencia))
    return float(resultado.pvalue), abs(float(efeito))


def _associar_indicador_categorico(indicador: pd.Series, outra: pd.Series, limite_categorias: int):
    valida = outra.notna()
    if outra[valida].nunique() < 2 or outra[valida].nunique() > limite_categorias:
        return None
    contingencia = pd.crosstab(indicador[valida], outra[valida].astype(str))
    if contingencia.shape[0] < 2 or contingencia.shape[1] < 2:
        return None
    qui_quadrado, p_valor, _, _ = stats.chi2_contingency(contingencia, correction=False)
    return float(p_valor), cramer_v_corrigido(contingencia)


def avaliar_mecanismo_ausencia(
    tabela: pd.DataFrame,
    tipos: dict[str, TipoVariavel],
    configuracao: Configuracao,
    coluna_alvo: str | None = None,
) -> dict:
    """Para cada coluna com ausentes, mede a associação do indicador de ausência com as demais."""
    base = tabela
    if len(base) > configuracao.limite_linhas_testes_caros:
        base = base.sample(
            configuracao.limite_linhas_testes_caros, random_state=configuracao.semente_aleatoria
        )

    resultado = {}
    for coluna in base.columns:
        indicador = base[coluna].isna()
        if indicador.sum() == 0 or indicador.all():
            continue
        associacoes = _associacoes_da_coluna(base, indicador, coluna, tipos, configuracao)
        associada_ao_alvo = any(item["coluna"] == coluna_alvo for item in associacoes)
        if associada_ao_alvo:
            classificacao = "informativa"
        elif associacoes:
            classificacao = "provavel_mar"
        else:
            classificacao = "compativel_mcar"
        resultado[coluna] = {
            "classificacao": classificacao,
            "associacoes": associacoes[:5],
            "sugerir_indicador": classificacao != "compativel_mcar",
        }
    return resultado


def _associacoes_da_coluna(base, indicador, coluna, tipos, configuracao) -> list[dict]:
    candidatas = []
    for outra in base.columns:
        if outra == coluna or tipos[outra] in TIPOS_IGNORADOS_NA_ASSOCIACAO:
            continue
        if tipos[outra] in TIPOS_NUMERICOS and pd.api.types.is_numeric_dtype(base[outra]):
            medida = _associar_indicador_numerico(indicador, base[outra])
        else:
            medida = _associar_indicador_categorico(
                indicador, base[outra], configuracao.limite_cardinalidade_media
            )
        if medida is not None:
            candidatas.append((outra, *medida))

    ajustados, _ = corrigir_p_valores(
        [item[1] for item in candidatas],
        configuracao.metodo_correcao,
        configuracao.nivel_significancia,
    )
    associacoes = [
        {"coluna": nome, "p_valor_ajustado": float(p_ajustado), "tamanho_efeito": efeito}
        for (nome, _, efeito), p_ajustado in zip(candidatas, ajustados, strict=True)
        if p_ajustado < configuracao.nivel_significancia and efeito >= EFEITO_MINIMO_ASSOCIACAO
    ]
    return sorted(associacoes, key=lambda item: -item["tamanho_efeito"])
