"""Análise univariada de variáveis numéricas e categóricas."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from statsmodels.stats.diagnostic import lilliefors

from eda_auto_ds.achados import Achado
from eda_auto_ds.configuracao import Configuracao

LIMITE_SHAPIRO = 5000
LIMITE_AMOSTRA_PEQUENA = 30
ORDEM_DE_PREFERENCIA = ("log", "log1p", "raiz_quadrada", "box_cox", "yeo_johnson")


def descrever_numerica(serie: pd.Series) -> dict:
    valores = pd.to_numeric(serie, errors="coerce").dropna()
    q1, mediana, q3 = valores.quantile([0.25, 0.5, 0.75])
    media = valores.mean()
    moda = valores.mode()
    return {
        "n": int(len(valores)),
        "media": float(media),
        "mediana": float(mediana),
        "moda": float(moda.iloc[0]),
        "desvio_padrao": float(valores.std()),
        "variancia": float(valores.var()),
        "minimo": float(valores.min()),
        "q1": float(q1),
        "q3": float(q3),
        "maximo": float(valores.max()),
        "iqr": float(q3 - q1),
        "assimetria": float(valores.skew()),
        "curtose": float(valores.kurt()),
        "coeficiente_variacao": float(valores.std() / abs(media)) if media != 0 else float("nan"),
        "zeros": int((valores == 0).sum()),
        "negativos": int((valores < 0).sum()),
    }


def _anderson_darling(valores: np.ndarray) -> tuple[float, float]:
    """A² e p-valor aproximado (D'Agostino e Stephens, 1986), com média e variância estimadas.

    Implementado aqui porque o scipy mudou a assinatura de `anderson` na 1.17, que não roda
    no Python 3.10.
    """
    n = len(valores)
    ordenados = np.sort((valores - valores.mean()) / valores.std(ddof=1))
    cdf = np.clip(stats.norm.cdf(ordenados), 1e-12, 1 - 1e-12)
    indices = np.arange(1, n + 1)
    a2 = -n - np.sum((2 * indices - 1) * (np.log(cdf) + np.log1p(-cdf[::-1]))) / n
    a2_ajustado = a2 * (1 + 0.75 / n + 2.25 / n**2)

    if a2_ajustado >= 10:
        # a aproximação deixa de valer (o termo quadrático volta a crescer); p é ~0
        p_valor = 0.0
    elif a2_ajustado >= 0.6:
        p_valor = np.exp(1.2937 - 5.709 * a2_ajustado + 0.0186 * a2_ajustado**2)
    elif a2_ajustado >= 0.34:
        p_valor = np.exp(0.9177 - 4.279 * a2_ajustado - 1.38 * a2_ajustado**2)
    elif a2_ajustado >= 0.2:
        p_valor = 1 - np.exp(-8.318 + 42.796 * a2_ajustado - 59.938 * a2_ajustado**2)
    else:
        p_valor = 1 - np.exp(-13.436 + 101.14 * a2_ajustado - 223.73 * a2_ajustado**2)
    return float(a2), float(np.clip(p_valor, 0, 1))


def testar_normalidade(valores, nivel_significancia: float = 0.05) -> dict:
    """Roda os testes aplicáveis ao tamanho da amostra.

    O teste principal é o Shapiro-Wilk até n = 5000; acima disso ele perde confiabilidade e
    o principal passa a ser o D'Agostino-Pearson. Os demais entram como confirmação.
    """
    valores = np.asarray(valores, dtype=float)
    valores = valores[~np.isnan(valores)]
    n = len(valores)
    if n < 3 or np.ptp(valores) == 0:
        return {"aplicavel": False, "n": n}

    resultados: dict[str, tuple[float, float]] = {}
    if n <= LIMITE_SHAPIRO:
        resultado = stats.shapiro(valores)
        resultados["shapiro_wilk"] = (float(resultado.statistic), float(resultado.pvalue))
    if n >= 8:
        resultado = stats.normaltest(valores)
        resultados["dagostino_pearson"] = (float(resultado.statistic), float(resultado.pvalue))
        resultados["anderson_darling"] = _anderson_darling(valores)
    if n >= 5:
        estatistica, p_valor = lilliefors(valores, dist="norm")
        resultados["lilliefors"] = (float(estatistica), float(p_valor))

    testes = {
        nome: {
            "estatistica": estatistica,
            "p_valor": p_valor,
            "rejeita_normalidade": p_valor < nivel_significancia,
        }
        for nome, (estatistica, p_valor) in resultados.items()
    }
    principal = "shapiro_wilk" if n <= LIMITE_SHAPIRO else "dagostino_pearson"
    if principal not in testes:
        principal = next(iter(testes))
    return {
        "aplicavel": True,
        "n": n,
        "teste_principal": principal,
        "normal": not testes[principal]["rejeita_normalidade"],
        "amostra_pequena": n < LIMITE_AMOSTRA_PEQUENA,
        "amostra_grande": n > LIMITE_SHAPIRO,
        "testes": testes,
    }


def detectar_outliers(serie: pd.Series, configuracao: Configuracao) -> dict:
    """Outliers por IQR (Tukey) e z-score modificado (MAD); Isolation Forest é opcional."""
    valores = pd.to_numeric(serie, errors="coerce").dropna()
    q1, q3 = valores.quantile([0.25, 0.75])
    iqr = q3 - q1
    inferior, superior = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    fora_do_iqr = (valores < inferior) | (valores > superior)

    mediana = valores.median()
    mad = (valores - mediana).abs().median()
    if mad > 0:
        z_modificado = (0.6745 * (valores - mediana) / mad).abs()
        fora_do_mad = z_modificado > 3.5
        extremos = z_modificado > 10
    else:
        fora_do_mad = extremos = pd.Series(False, index=valores.index)

    resultado = {
        "iqr": {
            "limite_inferior": float(inferior),
            "limite_superior": float(superior),
            "quantidade": int(fora_do_iqr.sum()),
            "proporcao": float(fora_do_iqr.mean()),
        },
        "mad": {
            "quantidade": int(fora_do_mad.sum()),
            "proporcao": float(fora_do_mad.mean()),
            "mad_zero": bool(mad == 0),
        },
        "extremos": int(extremos.sum()),
        "isolation_forest": None,
    }
    if configuracao.usar_isolation_forest and len(valores) >= 20:
        amostra = valores.sample(
            min(len(valores), configuracao.limite_linhas_testes_caros),
            random_state=configuracao.semente_aleatoria,
        )
        floresta = IsolationForest(random_state=configuracao.semente_aleatoria)
        previsoes = floresta.fit_predict(amostra.to_numpy().reshape(-1, 1))
        resultado["isolation_forest"] = {
            "quantidade": int((previsoes == -1).sum()),
            "proporcao": float((previsoes == -1).mean()),
        }
    resultado["recomendacao"] = _recomendar_tratamento_outliers(resultado, valores.skew())
    return resultado


def _recomendar_tratamento_outliers(outliers: dict, assimetria: float) -> str:
    proporcao = outliers["iqr"]["proporcao"]
    if outliers["iqr"]["quantidade"] == 0:
        return "nenhum"
    if abs(assimetria) > 1:
        return "transformar"
    if outliers["extremos"] > 0 and proporcao < 0.01:
        return "remover"
    if proporcao <= 0.05:
        return "winsorizar"
    return "manter"


def _distancia_da_normal(valores: np.ndarray) -> float:
    """Termo da estatística de Jarque-Bera sem o n (compara transformações do mesmo vetor)."""
    return float(
        stats.skew(valores, bias=False) ** 2 + stats.kurtosis(valores, bias=False) ** 2 / 4
    )


def recomendar_transformacao(serie: pd.Series, normalidade: dict) -> dict:
    """Testa as transformações possíveis para o domínio e recomenda a mais simples que serve.

    A distância da normal (assimetria e curtose) tem que cair ao menos 30%. Box-Cox e
    Yeo-Johnson ajustam o lambda aos dados e sempre ficam um pouco à frente do log, então só
    entram quando nenhuma transformação simples chega a 1,5x da melhor distância (ou a 0,1).
    """
    valores = pd.to_numeric(serie, errors="coerce").dropna().to_numpy(dtype=float)
    assimetria = float(stats.skew(valores, bias=False))
    curtose = float(stats.kurtosis(valores, bias=False))
    sem_mudanca = {
        "transformacao": "nenhuma",
        "assimetria_antes": assimetria,
        "assimetria_depois": assimetria,
        "curtose_antes": curtose,
        "curtose_depois": curtose,
    }
    if normalidade.get("normal") and abs(assimetria) < 0.5:
        return sem_mudanca
    if abs(assimetria) < 0.5 and curtose <= 3:
        return sem_mudanca

    candidatas: dict[str, np.ndarray] = {}
    if valores.min() > 0:
        candidatas["log"] = np.log(valores)
        candidatas["raiz_quadrada"] = np.sqrt(valores)
        candidatas["box_cox"] = stats.boxcox(valores)[0]
    elif valores.min() >= 0:
        candidatas["log1p"] = np.log1p(valores)
        candidatas["raiz_quadrada"] = np.sqrt(valores)
    candidatas["yeo_johnson"] = stats.yeojohnson(valores)[0]

    distancias = {nome: _distancia_da_normal(vetor) for nome, vetor in candidatas.items()}
    tolerancia = max(1.5 * min(distancias.values()), 0.1)
    escolhida = next(
        nome for nome in ORDEM_DE_PREFERENCIA if distancias.get(nome, np.inf) <= tolerancia
    )
    if distancias[escolhida] >= 0.7 * _distancia_da_normal(valores):
        return sem_mudanca
    transformada = candidatas[escolhida]
    return {
        "transformacao": escolhida,
        "assimetria_antes": assimetria,
        "assimetria_depois": float(stats.skew(transformada, bias=False)),
        "curtose_antes": curtose,
        "curtose_depois": float(stats.kurtosis(transformada, bias=False)),
    }


def recomendar_escala(descricao: dict, normalidade: dict, outliers: dict) -> dict:
    if outliers["iqr"]["proporcao"] > 0.01 or abs(descricao["assimetria"]) > 1:
        return {"escala": "RobustScaler", "motivo": "robusta"}
    if normalidade.get("normal"):
        return {"escala": "StandardScaler", "motivo": "padrao"}
    return {"escala": "MinMaxScaler", "motivo": "minmax"}


def analisar_numerica(serie: pd.Series, coluna: str, configuracao: Configuracao) -> dict:
    descricao = descrever_numerica(serie)
    normalidade = testar_normalidade(
        pd.to_numeric(serie, errors="coerce").dropna(), configuracao.nivel_significancia
    )
    outliers = detectar_outliers(serie, configuracao)
    transformacao = recomendar_transformacao(serie, normalidade)
    escala = recomendar_escala(descricao, normalidade, outliers)
    resultado: dict[str, Any] = {
        "descricao": descricao,
        "normalidade": normalidade,
        "outliers": outliers,
        "transformacao": transformacao,
        "escala": escala,
    }
    resultado["achados"] = gerar_achados_numerica(coluna, resultado, configuracao)
    return resultado


def gerar_achados_numerica(
    coluna: str, resultado: dict, configuracao: Configuracao
) -> list[Achado]:
    achados = []
    normalidade = resultado["normalidade"]
    if normalidade["aplicavel"]:
        achados += _achados_de_normalidade(coluna, normalidade, configuracao.nivel_significancia)

    descricao = resultado["descricao"]
    if abs(descricao["assimetria"]) < 0.5:
        forma = "simetrica"
    else:
        forma = "direita" if descricao["assimetria"] > 0 else "esquerda"
    achados.append(
        Achado(
            f"univariada.assimetria.{forma}",
            {
                "coluna": coluna,
                "assimetria": descricao["assimetria"],
                "curtose": descricao["curtose"],
            },
            "baixa",
            coluna,
        )
    )

    outliers = resultado["outliers"]
    recomendacao = outliers["recomendacao"]
    achados.append(
        Achado(
            f"univariada.outliers.{recomendacao}",
            {
                "coluna": coluna,
                "quantidade": outliers["iqr"]["quantidade"],
                "percentual": 100 * outliers["iqr"]["proporcao"],
                "quantidade_mad": outliers["mad"]["quantidade"],
            },
            "baixa" if recomendacao in ("nenhum", "manter") else "media",
            coluna,
        )
    )

    transformacao = resultado["transformacao"]
    achados.append(
        Achado(
            f"univariada.transformacao.{transformacao['transformacao']}",
            {
                "coluna": coluna,
                "antes": transformacao["assimetria_antes"],
                "depois": transformacao["assimetria_depois"],
            },
            "baixa",
            coluna,
        )
    )
    achados.append(
        Achado(
            f"univariada.escala.{resultado['escala']['motivo']}",
            {"coluna": coluna},
            "baixa",
            coluna,
        )
    )
    return achados


def _achados_de_normalidade(coluna: str, normalidade: dict, alfa: float) -> list[Achado]:
    principal = normalidade["teste_principal"]
    teste = normalidade["testes"][principal]
    chave = "rejeita" if teste["rejeita_normalidade"] else "aceita"
    achados = [
        Achado(
            f"univariada.normalidade.{chave}",
            {
                "coluna": coluna,
                "teste": principal,
                "p_valor": teste["p_valor"],
                "alfa": alfa,
            },
            "baixa",
            coluna,
        ),
        Achado(
            "univariada.normalidade.escolha_grande"
            if normalidade["amostra_grande"]
            else "univariada.normalidade.escolha_padrao",
            {"n": normalidade["n"]},
            "baixa",
            coluna,
        ),
    ]
    if normalidade["amostra_grande"]:
        achados.append(
            Achado("univariada.normalidade.n_grande", {"n": normalidade["n"]}, "media", coluna)
        )
    if normalidade["amostra_pequena"]:
        achados.append(
            Achado("univariada.normalidade.n_pequeno", {"n": normalidade["n"]}, "media", coluna)
        )
    return achados


def analisar_categorica(serie: pd.Series, coluna: str, configuracao: Configuracao) -> dict:
    valores = serie.dropna().astype(str)
    contagem = valores.value_counts()
    proporcoes = contagem / len(valores)
    categorias = len(contagem)
    entropia = float(stats.entropy(contagem.to_numpy(), base=2))
    raras = proporcoes[proporcoes < configuracao.limite_categoria_rara]

    resultado = {
        "n": int(len(valores)),
        "categorias": int(categorias),
        "frequencias": [
            {
                "categoria": categoria,
                "quantidade": int(contagem[categoria]),
                "proporcao": float(proporcoes[categoria]),
            }
            for categoria in contagem.index[:20]
        ],
        "entropia": entropia,
        "entropia_normalizada": entropia / np.log2(categorias) if categorias > 1 else 0.0,
        "dominante": {"categoria": contagem.index[0], "proporcao": float(proporcoes.iloc[0])},
        "raras": raras.index.tolist(),
        "proporcao_linhas_raras": float(raras.sum()),
        "sugerir_agrupamento": len(raras) >= 2,
    }
    resultado["achados"] = gerar_achados_categorica(coluna, resultado, configuracao)
    return resultado


def gerar_achados_categorica(
    coluna: str, resultado: dict, configuracao: Configuracao
) -> list[Achado]:
    dominante = resultado["dominante"]
    achados = [
        Achado(
            "univariada.categoria_dominante",
            {
                "coluna": coluna,
                "categoria": dominante["categoria"],
                "percentual": 100 * dominante["proporcao"],
            },
            "media" if dominante["proporcao"] >= 0.9 else "baixa",
            coluna,
        ),
        Achado(
            "univariada.entropia",
            {
                "coluna": coluna,
                "entropia": resultado["entropia"],
                "entropia_normalizada": resultado["entropia_normalizada"],
            },
            "baixa",
            coluna,
        ),
    ]
    if resultado["sugerir_agrupamento"]:
        achados.append(
            Achado(
                "univariada.categorias_raras",
                {
                    "coluna": coluna,
                    "quantidade": len(resultado["raras"]),
                    "percentual_limite": 100 * configuracao.limite_categoria_rara,
                    "percentual": 100 * resultado["proporcao_linhas_raras"],
                },
                "media",
                coluna,
            )
        )
    return achados
