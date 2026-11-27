"""Qualidade dos dados: dimensões, duplicatas, inconsistências, colunas problemáticas e leakage."""

from __future__ import annotations

import re
import warnings

import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from eda_auto_ds.achados import Achado
from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.tipos import Tarefa, TipoVariavel

PONTUACAO_LEAKAGE = 0.98
TIPOS_SEM_LEAKAGE = (
    TipoVariavel.IDENTIFICADOR,
    TipoVariavel.CONSTANTE,
    TipoVariavel.TEXTO_LIVRE,
    TipoVariavel.DATETIME,
)


def resumir_dimensoes(tabela: pd.DataFrame) -> dict:
    return {
        "linhas": int(tabela.shape[0]),
        "colunas": int(tabela.shape[1]),
        "memoria_mb": float(tabela.memory_usage(deep=True).sum() / 1e6),
    }


def analisar_duplicatas(tabela: pd.DataFrame) -> dict:
    duplicadas = int(tabela.duplicated().sum())
    return {
        "linhas_duplicadas": duplicadas,
        "percentual_linhas_duplicadas": float(100 * duplicadas / len(tabela)),
        "colunas_duplicadas": _colunas_duplicadas(tabela),
    }


def _colunas_duplicadas(tabela: pd.DataFrame) -> list[dict]:
    candidatas: dict[tuple, list[str]] = {}
    pares = []
    for coluna in tabela.columns:
        resumo = int(pd.util.hash_pandas_object(tabela[coluna], index=False).sum())
        chave = (str(tabela[coluna].dtype), resumo)
        for anterior in candidatas.get(chave, []):
            if tabela[coluna].equals(tabela[anterior]):
                pares.append({"coluna": coluna, "igual_a": anterior})
                break
        else:
            candidatas.setdefault(chave, []).append(coluna)
    return pares


def detectar_inconsistencias(tabela: pd.DataFrame, contagem_tokens: dict[str, int]) -> dict:
    """Marcadores de ausência, espaços sobrando e o mesmo valor escrito de formas diferentes."""
    resultado = {}
    for coluna in tabela.select_dtypes(include=["object", "string"]).columns:
        textos = tabela[coluna].dropna().astype(str)
        aparados = textos.str.strip()
        espacos = int((textos != aparados).sum())
        variantes_por_valor = aparados.groupby(aparados.str.lower()).nunique()
        com_variantes = int((variantes_por_valor > 1).sum())
        tokens = contagem_tokens.get(coluna, 0)
        if espacos or com_variantes or tokens:
            resultado[coluna] = {
                "tokens_ausentes": tokens,
                "valores_com_espacos": espacos,
                "valores_com_variantes_de_caixa": com_variantes,
            }
    return resultado


def classificar_colunas_problematicas(
    tabela: pd.DataFrame, tipos: dict[str, TipoVariavel], configuracao: Configuracao
) -> dict:
    quase_constantes = []
    alta_cardinalidade = []
    for coluna, tipo in tipos.items():
        valores = tabela[coluna].dropna()
        if tipo == TipoVariavel.CONSTANTE or valores.empty:
            continue
        proporcao_dominante = float(valores.value_counts(normalize=True).iloc[0])
        if proporcao_dominante >= configuracao.limite_quase_constante:
            quase_constantes.append(
                {"coluna": coluna, "percentual_dominante": 100 * proporcao_dominante}
            )
        categorica = tipo in (TipoVariavel.CATEGORICA_NOMINAL, TipoVariavel.CATEGORICA_ORDINAL)
        if categorica and valores.nunique() > configuracao.limite_cardinalidade_media:
            alta_cardinalidade.append({"coluna": coluna, "categorias": int(valores.nunique())})
    return {
        "constantes": [c for c, t in tipos.items() if t == TipoVariavel.CONSTANTE],
        "quase_constantes": quase_constantes,
        "alta_cardinalidade": alta_cardinalidade,
        "identificadores": [c for c, t in tipos.items() if t == TipoVariavel.IDENTIFICADOR],
    }


def _normalizar_nome(nome: str) -> str:
    return re.sub(r"[^a-z0-9]", "", nome.lower())


def _preparar_feature(serie: pd.Series):
    if pd.api.types.is_numeric_dtype(serie) and not pd.api.types.is_bool_dtype(serie):
        return serie.fillna(serie.median()).to_numpy(dtype=float)
    return pd.factorize(serie.astype(str))[0]


def _pontuar_coluna(x, y, tarefa: Tarefa, semente: int) -> float:
    """Desempenho de uma árvore usando só esta coluna, em validação cruzada."""
    if tarefa == Tarefa.REGRESSAO:
        modelo, metrica = DecisionTreeRegressor(max_depth=6, random_state=semente), "r2"
    else:
        modelo, metrica = (
            DecisionTreeClassifier(max_depth=6, random_state=semente),
            "balanced_accuracy",
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(cross_val_score(modelo, x.reshape(-1, 1), y, cv=3, scoring=metrica).mean())


def detectar_leakage(
    tabela: pd.DataFrame,
    tipos: dict[str, TipoVariavel],
    coluna_alvo: str,
    tarefa: Tarefa,
    configuracao: Configuracao,
) -> list[dict]:
    """Colunas que sozinhas predizem o alvo quase perfeitamente, ou cujo nome contém o do alvo."""
    base = tabela.dropna(subset=[coluna_alvo])
    if len(base) > configuracao.limite_linhas_testes_caros:
        base = base.sample(
            configuracao.limite_linhas_testes_caros, random_state=configuracao.semente_aleatoria
        )
    if len(base) < 30:
        return []

    y = base[coluna_alvo].to_numpy(dtype=float) if tarefa == Tarefa.REGRESSAO else None
    if y is None:
        y = pd.factorize(base[coluna_alvo])[0]
    nome_alvo = _normalizar_nome(coluna_alvo)

    suspeitas = []
    for coluna in tabela.columns:
        if coluna == coluna_alvo or tipos[coluna] in TIPOS_SEM_LEAKAGE:
            continue
        if base[coluna].isna().all():
            continue
        pontuacao = _pontuar_coluna(
            _preparar_feature(base[coluna]), y, tarefa, configuracao.semente_aleatoria
        )
        if pontuacao >= PONTUACAO_LEAKAGE:
            suspeitas.append(
                {"coluna": coluna, "motivo": "associacao_quase_perfeita", "pontuacao": pontuacao}
            )
        elif len(nome_alvo) >= 3 and nome_alvo in _normalizar_nome(coluna):
            suspeitas.append(
                {"coluna": coluna, "motivo": "nome_contem_alvo", "pontuacao": pontuacao}
            )
    return suspeitas


def gerar_achados(resultado: dict) -> list[Achado]:
    """Converte os resultados da etapa de qualidade em achados traduzíveis."""
    achados: list[Achado] = []

    duplicatas = resultado.get("duplicatas", {})
    if duplicatas.get("linhas_duplicadas"):
        achados.append(
            Achado(
                "achados.duplicatas_linhas",
                {
                    "quantidade": duplicatas["linhas_duplicadas"],
                    "percentual": duplicatas["percentual_linhas_duplicadas"],
                },
                "media",
            )
        )
    for par in duplicatas.get("colunas_duplicadas", []):
        achados.append(Achado("achados.colunas_duplicadas", dict(par), "media", par["coluna"]))

    problematicas = resultado.get("problematicas", {})
    for coluna in problematicas.get("constantes", []):
        achados.append(Achado("achados.coluna_constante", {"coluna": coluna}, "alta", coluna))
    for item in problematicas.get("quase_constantes", []):
        achados.append(
            Achado(
                "achados.coluna_quase_constante",
                {"coluna": item["coluna"], "percentual": item["percentual_dominante"]},
                "media",
                item["coluna"],
            )
        )
    for item in problematicas.get("alta_cardinalidade", []):
        achados.append(
            Achado(
                "achados.alta_cardinalidade",
                {"coluna": item["coluna"], "categorias": item["categorias"]},
                "media",
                item["coluna"],
            )
        )
    for coluna in problematicas.get("identificadores", []):
        achados.append(Achado("achados.coluna_id", {"coluna": coluna}, "media", coluna))

    achados += _achados_de_ausentes(resultado.get("ausentes", {}))

    for coluna, item in resultado.get("inconsistencias", {}).items():
        if item["tokens_ausentes"]:
            achados.append(
                Achado(
                    "achados.tokens_ausentes",
                    {"coluna": coluna, "quantidade": item["tokens_ausentes"]},
                    "media",
                    coluna,
                )
            )
        if item["valores_com_espacos"]:
            achados.append(
                Achado(
                    "achados.espacos_sobrando",
                    {"coluna": coluna, "quantidade": item["valores_com_espacos"]},
                    "baixa",
                    coluna,
                )
            )
        if item["valores_com_variantes_de_caixa"]:
            achados.append(
                Achado(
                    "achados.variantes_caixa",
                    {"coluna": coluna, "quantidade": item["valores_com_variantes_de_caixa"]},
                    "media",
                    coluna,
                )
            )

    for item in resultado.get("leakage", []):
        chave = (
            "achados.leakage_associacao"
            if item["motivo"] == "associacao_quase_perfeita"
            else "achados.leakage_nome"
        )
        achados.append(
            Achado(
                chave,
                {"coluna": item["coluna"], "pontuacao": item["pontuacao"]},
                "alta" if chave.endswith("associacao") else "media",
                item["coluna"],
            )
        )
    return achados


def _achados_de_ausentes(ausentes: dict) -> list[Achado]:
    achados = []
    for coluna, item in ausentes.get("por_coluna", {}).items():
        if item["percentual"] >= 5:
            severidade = "alta" if item["percentual"] >= 40 else "media"
            achados.append(
                Achado(
                    "achados.ausentes_na_coluna",
                    {"coluna": coluna, "percentual": item["percentual"]},
                    severidade,
                    coluna,
                )
            )
    mcar = ausentes.get("mcar", {})
    if mcar.get("aplicavel"):
        chave = "achados.mcar_rejeitado" if mcar["rejeita_mcar"] else "achados.mcar_nao_rejeitado"
        achados.append(
            Achado(
                chave, {"p_valor": mcar["p_valor"]}, "media" if mcar["rejeita_mcar"] else "baixa"
            )
        )
    for coluna, item in ausentes.get("mecanismo", {}).items():
        if item["classificacao"] == "informativa":
            achados.append(
                Achado("achados.ausencia_informativa", {"coluna": coluna}, "media", coluna)
            )
    return achados
