"""Análise da variável alvo: balanceamento, relação com as variáveis e divisão treino/teste."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from eda_auto_ds.achados import Achado
from eda_auto_ds.bivariada import (
    classificar_aviso_de_tamanho,
    comparar_grupos,
    gerar_achados_bivariada,
    testar_associacao_categorica,
)
from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.estatistica import classificar_magnitude, corrigir_p_valores, forca_do_efeito
from eda_auto_ds.temporal import detectar_serie_temporal
from eda_auto_ds.tipos import (
    PADRAO_NOME_ID,
    TIPOS_CATEGORICOS,
    TIPOS_NUMERICOS,
    Tarefa,
    TipoVariavel,
)
from eda_auto_ds.univariada import analisar_numerica, testar_normalidade

MINIMO_EXEMPLOS_SMOTE = 6
CLASSIFICACAO = (Tarefa.CLASSIFICACAO_BINARIA, Tarefa.MULTICLASSE)
RECOMENDACOES_POR_NIVEL = {
    "balanceado": [],
    "leve": ["class_weight", "estratificar"],
    "moderado": ["class_weight", "estratificar", "metricas"],
    "severo": ["class_weight", "smote", "undersampling", "estratificar", "metricas"],
}


def _nivel_de_desbalanceamento(razao: float) -> str:
    if razao < 1.5:
        return "balanceado"
    if razao < 3:
        return "leve"
    if razao < 10:
        return "moderado"
    return "severo"


def analisar_classes(serie_alvo: pd.Series, coluna_alvo: str) -> dict:
    contagem = serie_alvo.dropna().astype(str).value_counts()
    proporcoes = contagem / contagem.sum()
    razao = float(contagem.iloc[0] / contagem.iloc[-1])
    entropia = float(stats.entropy(contagem.to_numpy(), base=2))
    nivel = _nivel_de_desbalanceamento(razao)

    recomendacoes = list(RECOMENDACOES_POR_NIVEL[nivel])
    classe_pequena = int(contagem.iloc[-1])
    if classe_pequena < MINIMO_EXEMPLOS_SMOTE:
        recomendacoes = [item for item in recomendacoes if item != "smote"]
        recomendacoes.append("poucos_exemplos")

    resultado = {
        "classes": [
            {
                "classe": classe,
                "quantidade": int(contagem[classe]),
                "proporcao": float(proporcoes[classe]),
            }
            for classe in contagem.index
        ],
        "razao_desbalanceamento": razao,
        "entropia": entropia,
        "entropia_normalizada": entropia / np.log2(len(contagem)) if len(contagem) > 1 else 0.0,
        "nivel": nivel,
        "maioria": str(contagem.index[0]),
        "minoria": str(contagem.index[-1]),
        "quantidade_minoria": classe_pequena,
        "recomendacoes": recomendacoes,
    }
    resultado["achados"] = _achados_de_classes(coluna_alvo, resultado)
    return resultado


def _achados_de_classes(coluna_alvo: str, resultado: dict) -> list[Achado]:
    severidade = {"balanceado": "baixa", "leve": "baixa", "moderado": "media", "severo": "alta"}
    achados = [
        Achado(
            f"alvo.classes.{resultado['nivel']}",
            {
                "coluna": coluna_alvo,
                "razao": resultado["razao_desbalanceamento"],
                "maioria": resultado["maioria"],
                "minoria": resultado["minoria"],
            },
            severidade[resultado["nivel"]],
            coluna_alvo,
        )
    ]
    for chave in resultado["recomendacoes"]:
        achados.append(
            Achado(
                f"alvo.recomendacao.{chave}",
                {"coluna": coluna_alvo, "quantidade": resultado["quantidade_minoria"]},
                "media" if chave in ("smote", "poucos_exemplos") else "baixa",
                coluna_alvo,
            )
        )
    return achados


def analisar_alvo_regressao(
    serie_alvo: pd.Series, coluna_alvo: str, configuracao: Configuracao
) -> dict:
    resultado = analisar_numerica(serie_alvo, coluna_alvo, configuracao)
    transformacao = resultado["transformacao"]
    resultado["achados"].append(
        Achado(
            f"alvo.regressao.transformacao.{transformacao['transformacao']}",
            {
                "coluna": coluna_alvo,
                "antes": transformacao["assimetria_antes"],
                "depois": transformacao["assimetria_depois"],
            },
            "baixa",
            coluna_alvo,
        )
    )
    return resultado


def _colunas_candidatas(
    tabela: pd.DataFrame,
    tipos: dict[str, TipoVariavel],
    coluna_alvo: str,
    configuracao: Configuracao,
) -> tuple[list[str], list[dict]]:
    candidatas, ignoradas = [], []
    for coluna, tipo in tipos.items():
        if coluna == coluna_alvo:
            continue
        if tipo not in TIPOS_NUMERICOS + TIPOS_CATEGORICOS:
            ignoradas.append({"coluna": coluna, "motivo": "tipo_sem_teste"})
        elif (
            tipo in TIPOS_CATEGORICOS
            and tabela[coluna].nunique() > configuracao.limite_cardinalidade_media
        ):
            ignoradas.append({"coluna": coluna, "motivo": "cardinalidade_alta"})
        else:
            candidatas.append(coluna)
    return candidatas, ignoradas


def calcular_informacao_mutua(
    tabela: pd.DataFrame,
    tipos: dict[str, TipoVariavel],
    coluna_alvo: str,
    tarefa: Tarefa,
    configuracao: Configuracao,
) -> dict[str, float]:
    colunas, _ = _colunas_candidatas(tabela, tipos, coluna_alvo, configuracao)
    base = tabela.dropna(subset=[coluna_alvo])
    if len(base) > configuracao.limite_linhas_testes_caros:
        base = base.sample(
            configuracao.limite_linhas_testes_caros, random_state=configuracao.semente_aleatoria
        )
    if not colunas or len(base) < 10:
        return {}

    variaveis = {}
    discretas = []
    for coluna in colunas:
        if tipos[coluna] in TIPOS_NUMERICOS and pd.api.types.is_numeric_dtype(base[coluna]):
            variaveis[coluna] = base[coluna].fillna(base[coluna].median()).to_numpy(dtype=float)
            discretas.append(tipos[coluna] == TipoVariavel.NUMERICA_DISCRETA)
        else:
            variaveis[coluna] = pd.factorize(base[coluna].astype(str))[0]
            discretas.append(True)
    matriz = pd.DataFrame(variaveis)

    if tarefa in CLASSIFICACAO:
        alvo = pd.factorize(base[coluna_alvo])[0]
        valores = mutual_info_classif(
            matriz, alvo, discrete_features=discretas, random_state=configuracao.semente_aleatoria
        )
    else:
        alvo = base[coluna_alvo].to_numpy(dtype=float)
        valores = mutual_info_regression(
            matriz, alvo, discrete_features=discretas, random_state=configuracao.semente_aleatoria
        )
    return {coluna: float(valor) for coluna, valor in zip(colunas, valores, strict=True)}


def _correlacionar_com_alvo(feature: pd.Series, alvo: pd.Series, alfa: float) -> dict:
    """Pearson se as duas variáveis forem normais, senão Spearman."""
    completo = pd.DataFrame({"f": feature, "a": alvo}).dropna()
    if len(completo) < 5 or completo.nunique().min() < 2:
        return {"aplicavel": False, "motivo": "dados_insuficientes"}
    normais = all(
        testar_normalidade(completo[coluna], alfa).get("normal", False) for coluna in ("f", "a")
    )
    teste = "pearson" if normais else "spearman"
    resultado = (stats.pearsonr if normais else stats.spearmanr)(completo["f"], completo["a"])
    coeficiente = float(resultado.statistic)
    return {
        "aplicavel": True,
        "teste": teste,
        "n": int(len(completo)),
        "estatistica": coeficiente,
        "p_valor": float(resultado.pvalue),
        "tamanho_efeito": abs(coeficiente),
        "coeficiente": coeficiente,
        "tipo_efeito": "correlacao",
        "magnitude": classificar_magnitude("correlacao", coeficiente),
        "forca": forca_do_efeito("correlacao", coeficiente),
        "aviso_n": classificar_aviso_de_tamanho(len(completo)),
    }


def _testar_feature(
    tabela: pd.DataFrame,
    coluna: str,
    tipo: TipoVariavel,
    coluna_alvo: str,
    tarefa: Tarefa,
    configuracao: Configuracao,
) -> tuple[str, dict, tuple[str, str] | None]:
    """Devolve a família do teste, o resultado e, para grupos, (coluna numérica, coluna de grupos)."""
    alfa = configuracao.nivel_significancia
    feature_numerica = tipo in TIPOS_NUMERICOS and pd.api.types.is_numeric_dtype(tabela[coluna])
    if tarefa in CLASSIFICACAO:
        if feature_numerica:
            resultado = comparar_grupos(tabela[coluna], tabela[coluna_alvo], configuracao)
            return "grupos", resultado, (coluna, coluna_alvo)
        resultado = testar_associacao_categorica(tabela[coluna], tabela[coluna_alvo], alfa)
        if resultado["aplicavel"]:
            resultado["tamanho_efeito"] = resultado["cramer_v"]
            resultado["tipo_efeito"] = "cramer_v"
        return "categorica", resultado, None
    if feature_numerica:
        return (
            "correlacao",
            _correlacionar_com_alvo(tabela[coluna], tabela[coluna_alvo], alfa),
            None,
        )
    resultado = comparar_grupos(tabela[coluna_alvo], tabela[coluna], configuracao)
    return "grupos", resultado, (coluna_alvo, coluna)


def ranquear_variaveis(
    tabela: pd.DataFrame,
    tipos: dict[str, TipoVariavel],
    coluna_alvo: str,
    tarefa: Tarefa,
    configuracao: Configuracao,
    informacao_mutua: dict[str, float] | None = None,
) -> dict:
    """Testa cada feature contra o alvo com o teste adequado e ordena pela força do efeito."""
    base = tabela
    if len(base) > configuracao.limite_linhas_testes_caros:
        base = base.sample(
            configuracao.limite_linhas_testes_caros, random_state=configuracao.semente_aleatoria
        )
    colunas, ignoradas = _colunas_candidatas(base, tipos, coluna_alvo, configuracao)

    entradas = []
    for coluna in colunas:
        familia, resultado, eixos = _testar_feature(
            base, coluna, tipos[coluna], coluna_alvo, tarefa, configuracao
        )
        if not resultado["aplicavel"]:
            ignoradas.append({"coluna": coluna, "motivo": resultado["motivo"]})
            continue
        entradas.append(
            {
                "coluna": coluna,
                "tipo": tipos[coluna].value,
                "familia": familia,
                "eixos": eixos,
                "teste": resultado["teste"],
                "p_valor": resultado["p_valor"],
                "tamanho_efeito": resultado["tamanho_efeito"],
                "tipo_efeito": resultado["tipo_efeito"],
                "magnitude": resultado["magnitude"],
                "forca": resultado["forca"],
                "n": resultado["n"],
                "aviso_n": resultado["aviso_n"],
                "informacao_mutua": (informacao_mutua or {}).get(coluna),
                "bruto": resultado,
            }
        )

    ajustados, _ = corrigir_p_valores(
        [entrada["p_valor"] for entrada in entradas],
        configuracao.metodo_correcao,
        configuracao.nivel_significancia,
    )
    for entrada, p_ajustado in zip(entradas, ajustados, strict=True):
        entrada["p_valor_ajustado"] = float(p_ajustado)
        entrada["significativo"] = bool(p_ajustado < configuracao.nivel_significancia)
        entrada["bruto"]["p_valor_ajustado"] = entrada["p_valor_ajustado"]
        entrada["bruto"]["significativo"] = entrada["significativo"]

    entradas.sort(key=lambda entrada: entrada["forca"], reverse=True)
    for posicao, entrada in enumerate(entradas, start=1):
        entrada["posicao"] = posicao
    return {"aplicavel": True, "ranking": entradas, "ignoradas": ignoradas}


def gerar_achados_ranking(
    coluna_alvo: str, resultado: dict, configuracao: Configuracao
) -> list[Achado]:
    alfa = configuracao.nivel_significancia
    comparacoes, pares, achados = [], [], []
    for entrada in resultado["ranking"]:
        bruto = entrada["bruto"]
        if entrada["familia"] == "grupos":
            numerica, categorica = entrada["eixos"]
            comparacoes.append({"numerica": numerica, "categorica": categorica} | bruto)
        elif entrada["familia"] == "categorica":
            pares.append({"coluna_a": entrada["coluna"], "coluna_b": coluna_alvo} | bruto)
        else:
            chave = "significativa" if entrada["significativo"] else "nao_significativa"
            achados.append(
                Achado(
                    f"alvo.correlacao.{chave}",
                    {
                        "teste": entrada["teste"].capitalize(),
                        "coluna": entrada["coluna"],
                        "p_valor": entrada["p_valor"],
                        "p_ajustado": entrada["p_valor_ajustado"],
                        "alfa": alfa,
                        "coeficiente": bruto["coeficiente"],
                    },
                    "baixa",
                    entrada["coluna"],
                )
            )
            achados.append(
                Achado(
                    f"alvo.correlacao.escolha_{entrada['teste']}",
                    {"coluna": entrada["coluna"]},
                    "baixa",
                    entrada["coluna"],
                )
            )
    achados += gerar_achados_bivariada(
        {"grupos": {"comparacoes": comparacoes}, "categoricas": {"pares": pares}}, configuracao
    )

    significativas = [
        entrada["coluna"] for entrada in resultado["ranking"] if entrada["significativo"]
    ]
    if significativas:
        achados.append(
            Achado(
                "alvo.ranking.topo",
                {"coluna": coluna_alvo, "variaveis": ", ".join(significativas[:3])},
                "baixa",
            )
        )
    else:
        achados.append(
            Achado("alvo.ranking.nenhuma_significativa", {"coluna": coluna_alvo}, "media")
        )
    return achados


def sugerir_divisao(
    tabela: pd.DataFrame, tipos: dict[str, TipoVariavel], coluna_alvo: str, tarefa: Tarefa
) -> dict:
    """Temporal se houver série temporal, por grupo se houver entidade repetida, senão estratificada."""
    coluna_data = detectar_serie_temporal(tabela, tipos)
    if coluna_data is not None:
        return {"estrategia": "temporal", "coluna": coluna_data, "motivo": "serie_temporal"}

    for coluna in tabela.columns:
        if coluna == coluna_alvo or not PADRAO_NOME_ID.search(coluna):
            continue
        valores = tabela[coluna].dropna()
        if 2 <= valores.nunique() <= 0.5 * len(valores):
            return {"estrategia": "grupo", "coluna": coluna, "motivo": "entidade_repetida"}

    if tarefa in CLASSIFICACAO:
        if tabela[coluna_alvo].value_counts().min() < 2:
            return {"estrategia": "aleatoria", "coluna": None, "motivo": "classe_com_um_exemplo"}
        return {"estrategia": "estratificada", "coluna": coluna_alvo, "motivo": "classificacao"}
    if abs(float(pd.to_numeric(tabela[coluna_alvo], errors="coerce").skew())) > 1:
        return {
            "estrategia": "estratificada_em_faixas",
            "coluna": coluna_alvo,
            "motivo": "alvo_assimetrico",
        }
    return {"estrategia": "aleatoria", "coluna": None, "motivo": "regressao"}


def gerar_achado_divisao(coluna_alvo: str, divisao: dict) -> Achado:
    return Achado(
        f"alvo.divisao.{divisao['estrategia']}",
        {"coluna": divisao["coluna"] or coluna_alvo, "alvo": coluna_alvo},
        "media",
    )
