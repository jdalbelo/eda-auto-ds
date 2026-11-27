"""Análise bivariada e multivariada: correlações, associações, comparação de grupos e VIF."""

from __future__ import annotations

import warnings
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools import add_constant

from eda_auto_ds.achados import Achado
from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.estatistica import (
    classificar_magnitude,
    correlacao_biserial_ranks,
    corrigir_p_valores,
    cramer_v_corrigido,
    forca_do_efeito,
)
from eda_auto_ds.univariada import testar_normalidade

MAXIMO_COLUNAS_POR_LADO = 20
MINIMO_POR_GRUPO = 3
LIMITE_N_GRANDE = 5000
LIMITE_N_PEQUENO = 30
LIMITE_GRUPO_PEQUENO = 10
LIMITE_NUMERO_CONDICAO = 30
TETO_VIF = 1e6


def _amostrar(tabela: pd.DataFrame, configuracao: Configuracao) -> pd.DataFrame:
    if len(tabela) <= configuracao.limite_linhas_testes_caros:
        return tabela
    return tabela.sample(
        configuracao.limite_linhas_testes_caros, random_state=configuracao.semente_aleatoria
    )


def classificar_aviso_de_tamanho(n: int, menor_grupo: int | None = None) -> str | None:
    if n > LIMITE_N_GRANDE:
        return "n_grande"
    if n < LIMITE_N_PEQUENO or (menor_grupo is not None and menor_grupo < LIMITE_GRUPO_PEQUENO):
        return "n_pequeno"
    return None


def correlacionar_numericas(
    tabela: pd.DataFrame, colunas: list[str], configuracao: Configuracao
) -> dict:
    """Pearson, Spearman e Kendall por par, com p ajustado por método e matrizes de correlação."""
    colunas = colunas[:MAXIMO_COLUNAS_POR_LADO]
    if len(colunas) < 2:
        return {"aplicavel": False, "motivo": "poucas_colunas"}
    base = _amostrar(tabela[colunas], configuracao)

    pares: list[dict[str, Any]] = []
    for coluna_a, coluna_b in combinations(colunas, 2):
        completo = base[[coluna_a, coluna_b]].dropna()
        if len(completo) < 5 or completo.nunique().min() < 2:
            continue
        a, b = completo[coluna_a].to_numpy(), completo[coluna_b].to_numpy()
        pearson = stats.pearsonr(a, b)
        spearman = stats.spearmanr(a, b)
        kendall = stats.kendalltau(a, b)
        pares.append(
            {
                "coluna_a": coluna_a,
                "coluna_b": coluna_b,
                "n": int(len(completo)),
                "pearson": {
                    "coeficiente": float(pearson.statistic),
                    "p_valor": float(pearson.pvalue),
                },
                "spearman": {
                    "coeficiente": float(spearman.statistic),
                    "p_valor": float(spearman.pvalue),
                },
                "kendall": {
                    "coeficiente": float(kendall.statistic),
                    "p_valor": float(kendall.pvalue),
                },
            }
        )

    for metodo in ("pearson", "spearman", "kendall"):
        ajustados, _ = corrigir_p_valores(
            [par[metodo]["p_valor"] for par in pares],
            configuracao.metodo_correcao,
            configuracao.nivel_significancia,
        )
        for par, p_ajustado in zip(pares, ajustados, strict=True):
            par[metodo]["p_valor_ajustado"] = float(p_ajustado)
            par[metodo]["magnitude"] = classificar_magnitude(
                "correlacao", par[metodo]["coeficiente"]
            )

    limite = configuracao.limite_correlacao_alta
    return {
        "aplicavel": True,
        "colunas": colunas,
        "pares": pares,
        "matriz_pearson": _matriz(base, "pearson"),
        "matriz_spearman": _matriz(base, "spearman"),
        "pares_muito_correlacionados": [
            {
                "coluna_a": par["coluna_a"],
                "coluna_b": par["coluna_b"],
                "pearson": par["pearson"]["coeficiente"],
                "spearman": par["spearman"]["coeficiente"],
            }
            for par in pares
            if max(abs(par["pearson"]["coeficiente"]), abs(par["spearman"]["coeficiente"]))
            >= limite
        ],
    }


def _matriz(base: pd.DataFrame, metodo: str) -> dict:
    matriz = base.corr(method=metodo).fillna(0.0)
    return {"colunas": matriz.columns.tolist(), "valores": matriz.to_numpy().round(6).tolist()}


def testar_associacao_categorica(
    variavel_a: pd.Series, variavel_b: pd.Series, nivel_significancia: float = 0.05
) -> dict:
    """Qui-quadrado de independência; em tabela 2x2 com esperados < 5 usa Fisher exato."""
    validas = variavel_a.notna() & variavel_b.notna()
    contingencia = pd.crosstab(variavel_a[validas].astype(str), variavel_b[validas].astype(str))
    if contingencia.shape[0] < 2 or contingencia.shape[1] < 2:
        return {"aplicavel": False, "motivo": "variavel_constante"}

    n = int(contingencia.to_numpy().sum())
    esperadas = stats.contingency.expected_freq(contingencia.to_numpy())
    esperadas_baixas = bool((esperadas < 5).any())
    cramer = cramer_v_corrigido(contingencia)
    resultado: dict[str, Any] = {
        "aplicavel": True,
        "n": n,
        "tabela": list(contingencia.shape),
        "cramer_v": cramer,
        "magnitude": classificar_magnitude("cramer_v", cramer),
        "forca": forca_do_efeito("cramer_v", cramer),
        "esperadas_baixas": esperadas_baixas,
        "aviso_n": classificar_aviso_de_tamanho(n),
    }
    if contingencia.shape == (2, 2) and esperadas_baixas:
        razao_chances, p_valor = stats.fisher_exact(contingencia.to_numpy())
        resultado |= {
            "teste": "fisher_exato",
            "estatistica": float(razao_chances),
            "p_valor": float(p_valor),
        }
    else:
        estatistica, p_valor, graus, _ = stats.chi2_contingency(contingencia.to_numpy())
        resultado |= {
            "teste": "qui_quadrado",
            "estatistica": float(estatistica),
            "p_valor": float(p_valor),
            "graus_liberdade": int(graus),
        }
    resultado["significativo"] = resultado["p_valor"] < nivel_significancia
    return resultado


def associar_categoricas(
    tabela: pd.DataFrame, colunas: list[str], configuracao: Configuracao
) -> dict:
    colunas = [
        coluna
        for coluna in colunas
        if 2 <= tabela[coluna].nunique() <= configuracao.limite_cardinalidade_media
    ][:MAXIMO_COLUNAS_POR_LADO]
    if len(colunas) < 2:
        return {"aplicavel": False, "motivo": "poucas_colunas"}

    base = _amostrar(tabela[colunas], configuracao)
    pares = []
    for coluna_a, coluna_b in combinations(colunas, 2):
        resultado = testar_associacao_categorica(
            base[coluna_a], base[coluna_b], configuracao.nivel_significancia
        )
        if resultado["aplicavel"]:
            pares.append({"coluna_a": coluna_a, "coluna_b": coluna_b} | resultado)

    ajustados, _ = corrigir_p_valores(
        [par["p_valor"] for par in pares],
        configuracao.metodo_correcao,
        configuracao.nivel_significancia,
    )
    for par, p_ajustado in zip(pares, ajustados, strict=True):
        par["p_valor_ajustado"] = float(p_ajustado)
        par["significativo"] = bool(p_ajustado < configuracao.nivel_significancia)
    return {"aplicavel": True, "colunas": colunas, "pares": pares}


def comparar_grupos(valores: pd.Series, grupos: pd.Series, configuracao: Configuracao) -> dict:
    """Compara uma variável numérica entre grupos, escolhendo o teste pelos pressupostos.

    Normalidade em cada grupo (Shapiro-Wilk ou D'Agostino-Pearson, conforme o n) e
    homogeneidade de variâncias decidem entre paramétrico e não paramétrico:
    com normalidade em todos os grupos usa-se Levene (centro na média); caso contrário,
    Brown-Forsythe (centro na mediana). Dois grupos: t de Student, Welch ou Mann-Whitney.
    Três ou mais: ANOVA, Welch-ANOVA ou Kruskal-Wallis.
    """
    alfa = configuracao.nivel_significancia
    base = pd.DataFrame({"valor": pd.to_numeric(valores, errors="coerce"), "grupo": grupos})
    base = base.dropna()
    amostras = {
        str(nome): parte["valor"].to_numpy()
        for nome, parte in base.groupby("grupo", observed=True)
        if len(parte) >= MINIMO_POR_GRUPO
    }
    if len(amostras) < 2:
        return {"aplicavel": False, "motivo": "grupos_insuficientes"}

    normalidade = {nome: testar_normalidade(vetor, alfa) for nome, vetor in amostras.items()}
    todos_normais = all(item.get("normal", False) for item in normalidade.values())
    levene = stats.levene(*amostras.values(), center="mean" if todos_normais else "median")
    homogeneas = bool(levene.pvalue >= alfa)

    n = int(sum(len(vetor) for vetor in amostras.values()))
    menor_grupo = min(len(vetor) for vetor in amostras.values())
    resultado: dict[str, Any] = {
        "aplicavel": True,
        "grupos": len(amostras),
        "n": n,
        "menor_grupo": menor_grupo,
        "normalidade_por_grupo": {
            nome: bool(item.get("normal", False)) for nome, item in normalidade.items()
        },
        "todos_normais": todos_normais,
        "homogeneidade": {
            "teste": "levene" if todos_normais else "brown_forsythe",
            "estatistica": float(levene.statistic),
            "p_valor": float(levene.pvalue),
            "homogeneas": homogeneas,
        },
        "aviso_n": classificar_aviso_de_tamanho(n, menor_grupo),
    }
    if len(amostras) == 2:
        primeiro, segundo = amostras.values()
        resultado |= _comparar_dois_grupos(primeiro, segundo, todos_normais, homogeneas)
    else:
        resultado |= _comparar_varios_grupos(list(amostras.values()), todos_normais, homogeneas)
    resultado["magnitude"] = classificar_magnitude(
        resultado["tipo_efeito"], resultado["tamanho_efeito"]
    )
    resultado["forca"] = forca_do_efeito(resultado["tipo_efeito"], resultado["tamanho_efeito"])
    resultado["significativo"] = resultado["p_valor"] < alfa
    return resultado


def _comparar_dois_grupos(a, b, todos_normais: bool, homogeneas: bool) -> dict:
    if not todos_normais:
        u = stats.mannwhitneyu(a, b, alternative="two-sided")
        return {
            "teste": "mann_whitney",
            "criterio": "nao_normal",
            "estatistica": float(u.statistic),
            "p_valor": float(u.pvalue),
            "tamanho_efeito": abs(float(correlacao_biserial_ranks(u.statistic, len(a), len(b)))),
            "tipo_efeito": "rank_biserial",
            "ponto_biserial": _ponto_biserial(a, b),
        }
    resultado_t = stats.ttest_ind(a, b, equal_var=homogeneas)
    if homogeneas:
        variancia_de_referencia = ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (
            len(a) + len(b) - 2
        )
    else:
        variancia_de_referencia = (a.var(ddof=1) + b.var(ddof=1)) / 2
    return {
        "teste": "t_student" if homogeneas else "t_welch",
        "criterio": "normal_homogeneo" if homogeneas else "normal_heterogeneo",
        "estatistica": float(resultado_t.statistic),
        "p_valor": float(resultado_t.pvalue),
        "tamanho_efeito": abs(float((a.mean() - b.mean()) / np.sqrt(variancia_de_referencia))),
        "tipo_efeito": "d_cohen",
        "ponto_biserial": _ponto_biserial(a, b),
    }


def _ponto_biserial(a, b) -> float:
    indicador = np.concatenate([np.ones(len(a)), np.zeros(len(b))])
    return float(stats.pointbiserialr(indicador, np.concatenate([a, b])).statistic)


def _comparar_varios_grupos(amostras: list, todos_normais: bool, homogeneas: bool) -> dict:
    n = sum(len(amostra) for amostra in amostras)
    k = len(amostras)
    if not todos_normais:
        kruskal = stats.kruskal(*amostras)
        return {
            "teste": "kruskal",
            "criterio": "nao_normal",
            "estatistica": float(kruskal.statistic),
            "p_valor": float(kruskal.pvalue),
            "tamanho_efeito": float(np.clip((kruskal.statistic - k + 1) / (n - k), 0, 1)),
            "tipo_efeito": "eta_quadrado_h",
        }

    conjunto = np.concatenate(amostras)
    soma_total = ((conjunto - conjunto.mean()) ** 2).sum()
    soma_entre = sum(len(amostra) * (amostra.mean() - conjunto.mean()) ** 2 for amostra in amostras)
    eta_quadrado = float(soma_entre / soma_total) if soma_total > 0 else 0.0
    if homogeneas:
        anova = stats.f_oneway(*amostras)
        estatistica, p_valor = float(anova.statistic), float(anova.pvalue)
        teste, criterio = "anova", "normal_homogeneo"
    else:
        welch = anova_oneway(amostras, use_var="unequal", welch_correction=True)
        estatistica, p_valor = float(welch.statistic), float(welch.pvalue)
        teste, criterio = "welch_anova", "normal_heterogeneo"
    return {
        "teste": teste,
        "criterio": criterio,
        "estatistica": estatistica,
        "p_valor": p_valor,
        "tamanho_efeito": eta_quadrado,
        "tipo_efeito": "eta_quadrado",
    }


def comparar_numericas_por_categoricas(
    tabela: pd.DataFrame,
    colunas_numericas: list[str],
    colunas_categoricas: list[str],
    configuracao: Configuracao,
) -> dict:
    colunas_numericas = colunas_numericas[:MAXIMO_COLUNAS_POR_LADO]
    colunas_categoricas = [
        coluna
        for coluna in colunas_categoricas
        if 2 <= tabela[coluna].nunique() <= configuracao.limite_cardinalidade_media
    ][:MAXIMO_COLUNAS_POR_LADO]
    if not colunas_numericas or not colunas_categoricas:
        return {"aplicavel": False, "motivo": "sem_pares"}

    base = _amostrar(tabela[colunas_numericas + colunas_categoricas], configuracao)
    comparacoes = []
    for numerica in colunas_numericas:
        for categorica in colunas_categoricas:
            resultado = comparar_grupos(base[numerica], base[categorica], configuracao)
            if resultado["aplicavel"]:
                comparacoes.append({"numerica": numerica, "categorica": categorica} | resultado)

    ajustados, _ = corrigir_p_valores(
        [item["p_valor"] for item in comparacoes],
        configuracao.metodo_correcao,
        configuracao.nivel_significancia,
    )
    for item, p_ajustado in zip(comparacoes, ajustados, strict=True):
        item["p_valor_ajustado"] = float(p_ajustado)
        item["significativo"] = bool(p_ajustado < configuracao.nivel_significancia)
    return {"aplicavel": True, "comparacoes": comparacoes}


def calcular_multicolinearidade(
    tabela: pd.DataFrame, colunas: list[str], configuracao: Configuracao
) -> dict:
    """VIF de cada coluna e número de condição da matriz padronizada (casos completos)."""
    base = _amostrar(tabela[colunas].dropna(), configuracao)
    base = base.loc[:, base.std() > 0]
    if base.shape[1] < 2:
        return {"aplicavel": False, "motivo": "poucas_colunas"}
    if len(base) < 3 * base.shape[1]:
        return {"aplicavel": False, "motivo": "poucas_linhas"}

    matriz = add_constant(base, has_constant="add").to_numpy(dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vifs = {
            coluna: float(min(variance_inflation_factor(matriz, posicao + 1), TETO_VIF))
            for posicao, coluna in enumerate(base.columns)
        }
    padronizada = ((base - base.mean()) / base.std()).to_numpy()
    return {
        "aplicavel": True,
        "vif": vifs,
        "colunas_vif_alto": [
            coluna for coluna, vif in vifs.items() if vif > configuracao.limite_vif
        ],
        "numero_condicao": float(np.linalg.cond(padronizada)),
        "limite_vif": configuracao.limite_vif,
    }


def gerar_achados_bivariada(resultado: dict, configuracao: Configuracao) -> list[Achado]:
    alfa = configuracao.nivel_significancia
    achados: list[Achado] = []

    for par in resultado.get("correlacoes", {}).get("pares_muito_correlacionados", []):
        achados.append(
            Achado(
                "bivariada.correlacao_alta",
                {
                    "coluna_a": par["coluna_a"],
                    "coluna_b": par["coluna_b"],
                    "pearson": par["pearson"],
                    "spearman": par["spearman"],
                },
                "media",
            )
        )

    for par in resultado.get("categoricas", {}).get("pares", []):
        chave = "significativa" if par["significativo"] else "nao_significativa"
        achados.append(
            Achado(
                f"bivariada.categoricas.{chave}",
                {
                    "teste": par["teste"],
                    "p_valor": par["p_valor"],
                    "p_ajustado": par["p_valor_ajustado"],
                    "alfa": alfa,
                    "coluna_a": par["coluna_a"],
                    "coluna_b": par["coluna_b"],
                    "cramer_v": par["cramer_v"],
                },
                "baixa",
            )
        )
        if par["teste"] == "fisher_exato":
            achados.append(
                Achado(
                    "bivariada.categoricas.escolha_fisher",
                    {"coluna_a": par["coluna_a"], "coluna_b": par["coluna_b"]},
                    "baixa",
                )
            )
        elif par["esperadas_baixas"]:
            achados.append(
                Achado(
                    "bivariada.categoricas.esperadas_baixas",
                    {"coluna_a": par["coluna_a"], "coluna_b": par["coluna_b"]},
                    "media",
                )
            )

    for item in resultado.get("grupos", {}).get("comparacoes", []):
        achados += achados_de_comparacao(item, item["numerica"], item["categorica"], alfa)

    multicolinearidade = resultado.get("multicolinearidade", {})
    if multicolinearidade.get("aplicavel"):
        for coluna in multicolinearidade["colunas_vif_alto"]:
            achados.append(
                Achado(
                    "bivariada.vif_alto",
                    {
                        "coluna": coluna,
                        "vif": multicolinearidade["vif"][coluna],
                        "limite": multicolinearidade["limite_vif"],
                    },
                    "media",
                    coluna,
                )
            )
        if multicolinearidade["numero_condicao"] > LIMITE_NUMERO_CONDICAO:
            achados.append(
                Achado(
                    "bivariada.numero_condicao_alto",
                    {"numero_condicao": multicolinearidade["numero_condicao"]},
                    "media",
                )
            )
    return achados


def achados_de_comparacao(item: dict, numerica: str, categorica: str, alfa: float) -> list[Achado]:
    """Explica a escolha do teste e o resultado de uma comparação entre grupos."""
    chave_resultado = "significativo" if item["significativo"] else "nao_significativo"
    p_ajustado = item.get("p_valor_ajustado", item["p_valor"])
    parametros_base = {"numerica": numerica, "categorica": categorica}
    achados = [
        Achado(
            f"bivariada.grupos.escolha.{item['teste']}",
            parametros_base | {"p_valor": item["homogeneidade"]["p_valor"]},
            "baixa",
        ),
        Achado(
            f"bivariada.grupos.{chave_resultado}",
            parametros_base
            | {
                "teste": item["teste"],
                "p_valor": item["p_valor"],
                "p_ajustado": p_ajustado,
                "alfa": alfa,
                "efeito_nome": item["tipo_efeito"],
                "efeito": item["tamanho_efeito"],
            },
            "baixa",
        ),
    ]
    if item["aviso_n"]:
        achados.append(
            Achado(
                f"bivariada.aviso.{item['aviso_n']}", parametros_base | {"n": item["n"]}, "media"
            )
        )
    return achados
