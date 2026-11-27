import numpy as np
import pandas as pd
import pytest

from eda_auto_ds.ausentes import (
    avaliar_mecanismo_ausencia,
    resumir_ausentes,
    testar_mcar_little,
)
from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.tipos import inferir_tipos


@pytest.fixture
def configuracao():
    return Configuracao()


def _gerar_tabela_correlacionada(gerador, linhas=300):
    base = gerador.normal(size=linhas)
    return pd.DataFrame(
        {
            "x1": base + gerador.normal(scale=0.5, size=linhas),
            "x2": 0.6 * base + gerador.normal(size=linhas),
            "x3": gerador.normal(size=linhas),
        }
    )


def test_resumo_conta_ausentes_por_coluna_e_por_linha():
    tabela = pd.DataFrame({"a": [1, None, 3, None], "b": [None, None, 1, 2], "c": [1, 2, 3, 4]})
    resumo = resumir_ausentes(tabela)
    assert resumo["total_celulas_ausentes"] == 4
    assert resumo["por_coluna"]["a"] == {"quantidade": 2, "percentual": 50.0}
    assert "c" not in resumo["por_coluna"]
    assert resumo["linhas_com_ausentes"] == 3
    assert resumo["maximo_ausentes_por_linha"] == 2


def test_little_nao_rejeita_mcar_quando_ausencia_e_aleatoria(configuracao):
    gerador = np.random.default_rng(10)
    tabela = _gerar_tabela_correlacionada(gerador)
    tabela.loc[gerador.random(len(tabela)) < 0.2, "x2"] = np.nan
    tabela.loc[gerador.random(len(tabela)) < 0.2, "x3"] = np.nan
    resultado = testar_mcar_little(tabela, inferir_tipos(tabela, configuracao), configuracao)
    assert resultado["aplicavel"]
    assert resultado["p_valor"] > 0.05
    assert not resultado["rejeita_mcar"]


def test_little_rejeita_mcar_quando_ausencia_depende_de_outra_variavel(configuracao):
    gerador = np.random.default_rng(11)
    tabela = _gerar_tabela_correlacionada(gerador, linhas=500)
    probabilidade = np.where(tabela["x1"] > tabela["x1"].median(), 0.6, 0.02)
    tabela.loc[gerador.random(len(tabela)) < probabilidade, "x2"] = np.nan
    resultado = testar_mcar_little(tabela, inferir_tipos(tabela, configuracao), configuracao)
    assert resultado["p_valor"] < 0.01
    assert resultado["rejeita_mcar"]


def test_little_tem_taxa_de_falso_positivo_proxima_do_nivel_nominal(configuracao):
    gerador = np.random.default_rng(12)
    rejeicoes = 0
    simulacoes = 120
    for _ in range(simulacoes):
        tabela = _gerar_tabela_correlacionada(gerador, linhas=200)
        tabela.loc[gerador.random(200) < 0.2, "x2"] = np.nan
        tabela.loc[gerador.random(200) < 0.2, "x3"] = np.nan
        tipos = inferir_tipos(tabela, configuracao)
        rejeicoes += testar_mcar_little(tabela, tipos, configuracao)["rejeita_mcar"]
    assert rejeicoes / simulacoes < 0.15


@pytest.mark.parametrize(
    ("tabela", "motivo"),
    [
        (pd.DataFrame({"x1": np.arange(50.5, 100.5), "texto": ["a", "b"] * 25}), "poucas_colunas"),
        (
            pd.DataFrame({"x1": np.random.default_rng(0).normal(size=50)}).assign(
                x2=lambda t: t["x1"] * 2 + np.random.default_rng(1).normal(size=50)
            ),
            "sem_ausentes",
        ),
    ],
)
def test_little_informa_o_motivo_quando_nao_e_aplicavel(tabela, motivo, configuracao):
    resultado = testar_mcar_little(tabela, inferir_tipos(tabela, configuracao), configuracao)
    assert resultado == {"aplicavel": False, "motivo": motivo}


def test_little_com_padrao_unico_nao_e_aplicavel(configuracao):
    gerador = np.random.default_rng(3)
    tabela = pd.DataFrame({"x1": gerador.normal(size=40), "x2": gerador.normal(size=40)})
    tabela["x3"] = np.nan
    tipos = {
        "x1": inferir_tipos(tabela, configuracao)["x1"],
        "x2": inferir_tipos(tabela, configuracao)["x2"],
        "x3": inferir_tipos(tabela, configuracao)["x1"],
    }
    resultado = testar_mcar_little(tabela, tipos, configuracao)
    assert resultado == {"aplicavel": False, "motivo": "padrao_unico"}


def test_mecanismo_detecta_mar_quando_ausencia_depende_de_outra_coluna(configuracao):
    gerador = np.random.default_rng(20)
    tabela = pd.DataFrame(
        {
            "idade": gerador.integers(18, 80, 600).astype(float),
            "ruido": gerador.normal(size=600),
            "renda": gerador.normal(5000, 800, 600),
        }
    )
    tabela.loc[tabela["idade"] > 60, "renda"] = np.nan
    mecanismo = avaliar_mecanismo_ausencia(
        tabela, inferir_tipos(tabela, configuracao), configuracao
    )
    assert mecanismo["renda"]["classificacao"] == "provavel_mar"
    assert mecanismo["renda"]["associacoes"][0]["coluna"] == "idade"
    assert mecanismo["renda"]["sugerir_indicador"]


def test_mecanismo_compativel_com_mcar_quando_ausencia_e_aleatoria(configuracao):
    gerador = np.random.default_rng(21)
    tabela = pd.DataFrame(
        {
            "a": gerador.normal(size=600),
            "b": gerador.normal(size=600),
            "c": gerador.normal(size=600),
        }
    )
    tabela.loc[gerador.random(600) < 0.2, "c"] = np.nan
    mecanismo = avaliar_mecanismo_ausencia(
        tabela, inferir_tipos(tabela, configuracao), configuracao
    )
    assert mecanismo["c"]["classificacao"] == "compativel_mcar"
    assert not mecanismo["c"]["sugerir_indicador"]


def test_mecanismo_marca_ausencia_informativa_quando_ligada_ao_alvo(configuracao):
    gerador = np.random.default_rng(22)
    alvo = gerador.integers(0, 2, 800)
    tabela = pd.DataFrame({"alvo": alvo, "exame": gerador.normal(size=800)})
    tabela.loc[(alvo == 1) & (gerador.random(800) < 0.7), "exame"] = np.nan
    mecanismo = avaliar_mecanismo_ausencia(
        tabela, inferir_tipos(tabela, configuracao), configuracao, coluna_alvo="alvo"
    )
    assert mecanismo["exame"]["classificacao"] == "informativa"


def test_mecanismo_associa_ausencia_a_coluna_categorica(configuracao):
    gerador = np.random.default_rng(23)
    tabela = pd.DataFrame(
        {
            "regiao": gerador.choice(["norte", "sul", "leste"], 600),
            "valor": gerador.normal(size=600),
        }
    )
    tabela.loc[tabela["regiao"] == "sul", "valor"] = np.nan
    mecanismo = avaliar_mecanismo_ausencia(
        tabela, inferir_tipos(tabela, configuracao), configuracao
    )
    assert mecanismo["valor"]["associacoes"][0]["coluna"] == "regiao"
