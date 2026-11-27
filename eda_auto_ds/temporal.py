"""Análise de colunas de data e hora e teste de estacionariedade."""

from __future__ import annotations

import warnings

import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller

from eda_auto_ds.achados import Achado
from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.datas import converter_datas
from eda_auto_ds.tipos import TipoVariavel

MINIMO_PONTOS_SERIE = 20
FATOR_LACUNA = 3


def converter_para_datetime(serie: pd.Series) -> pd.Series:
    return converter_datas(serie)


def _inferir_frequencia(datas_unicas: pd.Series) -> str | None:
    if len(datas_unicas) < 3:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            frequencia = pd.infer_freq(pd.DatetimeIndex(datas_unicas))
        except ValueError:
            return None
    return None if frequencia is None else str(frequencia)


def _testar_uniformidade(contagens: pd.Series) -> dict:
    """Qui-quadrado de aderência à uniforme; o efeito é o w de Cohen dividido por √(k-1)."""
    total = contagens.sum()
    resultado = stats.chisquare(contagens)
    efeito = (resultado.statistic / (total * (len(contagens) - 1))) ** 0.5
    return {"p_valor": float(resultado.pvalue), "tamanho_efeito": float(efeito)}


def _sugerir_variaveis(datas: pd.Series) -> dict:
    candidatas = {
        "ano": datas.dt.year,
        "mes": datas.dt.month,
        "dia_do_mes": datas.dt.day,
        "dia_da_semana": datas.dt.day_of_week,
        "hora": datas.dt.hour,
    }
    variaveis_derivadas = [nome for nome, valores in candidatas.items() if valores.nunique() > 1]
    if "dia_da_semana" in variaveis_derivadas:
        variaveis_derivadas.append("fim_de_semana")
    variaveis_derivadas.append("dias_desde_inicio")
    ciclicas = [nome for nome in ("mes", "dia_da_semana", "hora") if nome in variaveis_derivadas]
    return {"variaveis": variaveis_derivadas, "ciclicas": ciclicas}


def analisar_datetime(serie: pd.Series, coluna: str, configuracao: Configuracao) -> dict:
    datas = converter_para_datetime(serie).dropna().sort_values()
    if len(datas) < 2:
        return {"aplicavel": False}

    unicas = datas.drop_duplicates()
    intervalos = unicas.diff().dropna()
    mediana_intervalo = intervalos.median()
    lacunas = (
        intervalos[intervalos > FATOR_LACUNA * mediana_intervalo]
        if mediana_intervalo > pd.Timedelta(0)
        else intervalos.iloc[0:0]
    )
    amplitude = datas.max() - datas.min()

    sazonalidade = {}
    if amplitude >= pd.Timedelta(days=14):
        sazonalidade["dia_da_semana"] = _testar_uniformidade(
            datas.dt.day_of_week.value_counts().reindex(range(7), fill_value=0)
        )
    if amplitude >= pd.Timedelta(days=365):
        sazonalidade["mes"] = _testar_uniformidade(
            datas.dt.month.value_counts().reindex(range(1, 13), fill_value=0)
        )
    for item in sazonalidade.values():
        item["significativa"] = item["p_valor"] < configuracao.nivel_significancia

    resultado = {
        "aplicavel": True,
        "inicio": datas.min().isoformat(),
        "fim": datas.max().isoformat(),
        "amplitude_dias": int(amplitude.days),
        "frequencia": _inferir_frequencia(unicas),
        "mediana_intervalo_dias": float(mediana_intervalo / pd.Timedelta(days=1)),
        "lacunas": {
            "quantidade": int(len(lacunas)),
            "maior_dias": float(lacunas.max() / pd.Timedelta(days=1)) if len(lacunas) else 0.0,
        },
        "sazonalidade": sazonalidade,
        "sugestao": _sugerir_variaveis(datas),
    }
    resultado["achados"] = gerar_achados_datetime(coluna, resultado)
    return resultado


def gerar_achados_datetime(coluna: str, resultado: dict) -> list[Achado]:
    achados = [
        Achado(
            "temporal.faixa",
            {
                "coluna": coluna,
                "inicio": resultado["inicio"][:10],
                "fim": resultado["fim"][:10],
                "dias": resultado["amplitude_dias"],
            },
            "baixa",
            coluna,
        ),
        Achado(
            "temporal.variaveis_derivadas",
            {"coluna": coluna, "variaveis": ", ".join(resultado["sugestao"]["variaveis"])},
            "baixa",
            coluna,
        ),
    ]
    if resultado["lacunas"]["quantidade"]:
        achados.append(
            Achado(
                "temporal.lacunas",
                {
                    "coluna": coluna,
                    "quantidade": resultado["lacunas"]["quantidade"],
                    "maior_dias": int(resultado["lacunas"]["maior_dias"]),
                },
                "media",
                coluna,
            )
        )
    for nome, item in resultado["sazonalidade"].items():
        if item["significativa"]:
            achados.append(
                Achado(
                    f"temporal.sazonalidade.{nome}",
                    {
                        "coluna": coluna,
                        "p_valor": item["p_valor"],
                        "efeito": item["tamanho_efeito"],
                    },
                    "baixa",
                    coluna,
                )
            )
    return achados


def detectar_serie_temporal(tabela: pd.DataFrame, tipos: dict[str, TipoVariavel]) -> str | None:
    """Primeira coluna de data com pontos suficientes, quase sem repetição e frequência regular."""
    for coluna, tipo in tipos.items():
        if tipo != TipoVariavel.DATETIME:
            continue
        datas = converter_para_datetime(tabela[coluna]).dropna()
        unicas = datas.drop_duplicates().sort_values()
        if len(unicas) < MINIMO_PONTOS_SERIE or len(unicas) < 0.9 * len(datas):
            continue
        if _inferir_frequencia(unicas) is not None:
            return coluna
    return None


def testar_estacionariedade(valores: pd.Series, nivel_significancia: float = 0.05) -> dict:
    """Dickey-Fuller aumentado (H0: a série tem raiz unitária, ou seja, não é estacionária)."""
    valores = pd.to_numeric(valores, errors="coerce").dropna()
    if len(valores) < MINIMO_PONTOS_SERIE or valores.nunique() < 3:
        return {"aplicavel": False}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        estatistica, p_valor, defasagens, observacoes, criticos, _ = adfuller(
            valores, autolag="AIC"
        )
    return {
        "aplicavel": True,
        "estatistica": float(estatistica),
        "p_valor": float(p_valor),
        "defasagens": int(defasagens),
        "observacoes": int(observacoes),
        "valores_criticos": {nivel: float(valor) for nivel, valor in criticos.items()},
        "estacionaria": bool(p_valor < nivel_significancia),
    }


def gerar_achado_estacionariedade(coluna: str, resultado: dict, alfa: float) -> Achado:
    chave = "estacionaria" if resultado["estacionaria"] else "nao_estacionaria"
    return Achado(
        f"temporal.adf.{chave}",
        {"coluna": coluna, "p_valor": resultado["p_valor"], "alfa": alfa},
        "baixa" if resultado["estacionaria"] else "media",
        coluna,
    )
