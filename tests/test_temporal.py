import numpy as np
import pandas as pd
import pytest

from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.idiomas import Tradutor
from eda_auto_ds.temporal import (
    analisar_datetime,
    detectar_serie_temporal,
    gerar_achado_estacionariedade,
    testar_estacionariedade,
)
from eda_auto_ds.tipos import TipoVariavel


@pytest.fixture
def configuracao():
    return Configuracao()


def test_datetime_diario_tem_faixa_frequencia_e_sem_lacunas(configuracao):
    datas = pd.Series(pd.date_range("2024-01-01", "2024-12-31"))
    resultado = analisar_datetime(datas, "dia", configuracao)
    assert resultado["inicio"].startswith("2024-01-01")
    assert resultado["amplitude_dias"] == 365
    assert resultado["frequencia"] == "D"
    assert resultado["lacunas"]["quantidade"] == 0
    assert not resultado["sazonalidade"]["dia_da_semana"]["significativa"]


def test_datetime_aceita_datas_em_texto(configuracao):
    datas = pd.Series(pd.date_range("2024-01-01", periods=60).astype(str))
    assert analisar_datetime(datas, "dia", configuracao)["amplitude_dias"] == 59


def test_datetime_detecta_lacuna(configuracao):
    datas = pd.date_range("2024-01-01", "2024-03-31").to_series()
    sem_buraco = datas[(datas < "2024-02-10") | (datas > "2024-03-01")]
    resultado = analisar_datetime(sem_buraco.reset_index(drop=True), "dia", configuracao)
    assert resultado["lacunas"]["quantidade"] == 1
    assert resultado["lacunas"]["maior_dias"] == 22


def test_datetime_detecta_sazonalidade_semanal(configuracao):
    dias_uteis = [dia for dia in pd.date_range("2024-01-01", "2024-06-30") if dia.day_of_week < 5]
    resultado = analisar_datetime(pd.Series(dias_uteis), "dia", configuracao)
    assert resultado["sazonalidade"]["dia_da_semana"]["significativa"]
    chaves = [achado.chave for achado in resultado["achados"]]
    assert "temporal.sazonalidade.dia_da_semana" in chaves


def test_datetime_curto_nao_testa_sazonalidade_mensal(configuracao):
    datas = pd.Series(pd.date_range("2024-01-01", periods=60))
    assert "mes" not in analisar_datetime(datas, "dia", configuracao)["sazonalidade"]


def test_datetime_sugere_features_apenas_para_o_que_varia(configuracao):
    datas = pd.Series(pd.date_range("2024-01-01", "2024-06-30"))
    sugestao = analisar_datetime(datas, "dia", configuracao)["sugestao"]
    assert "ano" not in sugestao["variaveis"]
    assert "hora" not in sugestao["variaveis"]
    assert {"mes", "dia_do_mes", "dia_da_semana", "fim_de_semana", "dias_desde_inicio"} <= set(
        sugestao["variaveis"]
    )
    assert sugestao["ciclicas"] == ["mes", "dia_da_semana"]


def test_datetime_com_horas_sugere_hora_ciclica(configuracao):
    datas = pd.Series(pd.date_range("2024-01-01", periods=200, freq="h"))
    sugestao = analisar_datetime(datas, "momento", configuracao)["sugestao"]
    assert "hora" in sugestao["variaveis"] and "hora" in sugestao["ciclicas"]


def test_datetime_com_um_unico_valor_nao_se_aplica(configuracao):
    assert analisar_datetime(pd.Series(["2024-01-01"]), "dia", configuracao) == {"aplicavel": False}


def test_serie_temporal_e_detectada_em_coluna_regular():
    tabela = pd.DataFrame({"dia": pd.date_range("2024-01-01", periods=100), "v": range(100)})
    tipos = {"dia": TipoVariavel.DATETIME, "v": TipoVariavel.NUMERICA_CONTINUA}
    assert detectar_serie_temporal(tabela, tipos) == "dia"


def test_serie_temporal_nao_e_detectada_com_datas_irregulares_ou_repetidas():
    gerador = np.random.default_rng(1)
    irregular = pd.Timestamp("2024-01-01") + pd.to_timedelta(
        np.sort(gerador.choice(10_000, 100, replace=False)), unit="h"
    )
    tipos = {"dia": TipoVariavel.DATETIME}
    assert detectar_serie_temporal(pd.DataFrame({"dia": irregular}), tipos) is None

    repetida = pd.DataFrame({"dia": pd.to_datetime(["2024-01-01", "2024-01-02"] * 50)})
    assert detectar_serie_temporal(repetida, tipos) is None


def test_adf_classifica_passeio_aleatorio_como_nao_estacionario():
    gerador = np.random.default_rng(7)
    passeio = pd.Series(np.cumsum(gerador.normal(size=300)))
    resultado = testar_estacionariedade(passeio)
    assert resultado["aplicavel"]
    assert not resultado["estacionaria"]


def test_adf_classifica_ruido_branco_como_estacionario():
    gerador = np.random.default_rng(8)
    resultado = testar_estacionariedade(pd.Series(gerador.normal(size=300)))
    assert resultado["estacionaria"]
    assert resultado["p_valor"] < 0.001


def test_adf_nao_se_aplica_a_serie_curta():
    assert testar_estacionariedade(pd.Series(range(10))) == {"aplicavel": False}


@pytest.mark.parametrize("idioma", ["pt-BR", "en"])
def test_achados_temporais_tem_traducao(idioma, configuracao):
    tradutor = Tradutor(idioma)
    dias = [dia for dia in pd.date_range("2024-01-01", "2025-06-30") if dia.day_of_week < 5]
    dias = [
        dia for dia in dias if not (pd.Timestamp("2024-03-01") < dia < pd.Timestamp("2024-04-01"))
    ]
    achados = analisar_datetime(pd.Series(dias), "dia", configuracao)["achados"]
    gerador = np.random.default_rng(3)
    for serie in (np.cumsum(gerador.normal(size=300)), gerador.normal(size=300)):
        resultado = testar_estacionariedade(pd.Series(serie))
        achados.append(gerar_achado_estacionariedade("v", resultado, 0.05))

    chaves = {achado.chave for achado in achados}
    assert {
        "temporal.lacunas",
        "temporal.adf.estacionaria",
        "temporal.adf.nao_estacionaria",
    } <= chaves
    for achado in achados:
        assert tradutor.t(achado.chave, **achado.parametros)
