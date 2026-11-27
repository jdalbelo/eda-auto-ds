import numpy as np
import pandas as pd
import pytest

from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.pipeline import executar_analise


@pytest.fixture(scope="session")
def tabela_mista():
    gerador = np.random.default_rng(7)
    linhas = 400
    sinal = gerador.normal(size=linhas)
    dados = pd.DataFrame(
        {
            "id": range(linhas),
            "y": (sinal + gerador.normal(size=linhas) > 0).astype(int),
            "idade": gerador.normal(40, 10, linhas),
            "renda": gerador.lognormal(8, 1, linhas),
            "sinal": sinal,
            "sexo": gerador.choice(["m", "f"], linhas),
            "cidade": gerador.choice(list("abcdefghijkl"), linhas),
            "data": pd.date_range("2024-01-01", periods=linhas),
        }
    )
    dados.loc[:40, "idade"] = np.nan
    return dados


@pytest.fixture(scope="session")
def resultado_pt(tabela_mista):
    return executar_analise(tabela_mista, "y", configuracao=Configuracao(idioma="pt-BR"))


@pytest.fixture(scope="session")
def resultado_en(tabela_mista):
    return executar_analise(tabela_mista, "y", configuracao=Configuracao(idioma="en"))


@pytest.fixture(scope="session")
def tabela_com_problemas():
    gerador = np.random.default_rng(11)
    linhas = 600
    base = gerador.normal(size=linhas)
    alvo = (gerador.random(linhas) < 0.06).astype(int)
    dados = pd.DataFrame(
        {
            "id": range(linhas),
            "x": base,
            "x_dobro": base * 2 + gerador.normal(0, 0.01, linhas),
            "vazamento": alvo * 10 + gerador.normal(0, 0.1, linhas),
            "pais": "BR",
            "y": alvo,
        }
    )
    dados.loc[gerador.choice(linhas, 90, replace=False), "x"] = np.nan
    return pd.concat([dados, dados.iloc[:10]], ignore_index=True)
