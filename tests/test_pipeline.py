import logging

import numpy as np
import pandas as pd
import pytest

from eda_auto_ds import pipeline
from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.idiomas import Tradutor
from eda_auto_ds.pipeline import executar_analise, resolver_tarefa
from eda_auto_ds.tipos import Tarefa, TipoVariavel


@pytest.fixture
def tabela():
    gerador = np.random.default_rng(0)
    linhas = 800
    sinal = gerador.normal(size=linhas)
    dados = pd.DataFrame(
        {
            "id": range(linhas),
            "y": (sinal + gerador.normal(size=linhas) > 0).astype(int),
            "idade": gerador.normal(40, 10, linhas),
            "renda": gerador.lognormal(8, 1, linhas),
            "sinal": sinal,
            "sexo": gerador.choice(["m", "f"], linhas),
            "nivel": gerador.choice(["baixo", "medio", "alto"], linhas),
            "cor": gerador.choice(list("abcd"), linhas),
            "data": pd.date_range("2024-01-01", periods=linhas),
        }
    )
    dados.loc[:60, "idade"] = np.nan
    dados.loc[100:130, "cor"] = "N/A"
    return dados


def test_analise_completa_de_classificacao(tabela):
    resultado = executar_analise(tabela, "y")
    assert resultado.tarefa == Tarefa.CLASSIFICACAO_BINARIA and resultado.tarefa_inferida
    assert resultado.avisos == []
    assert set(resultado.univariada["numericas"]) == {"idade", "renda", "sinal"}
    assert {"correlacoes", "categoricas", "grupos"} <= set(resultado.bivariada)
    assert {"classes", "ranking", "divisao"} <= set(resultado.analise_alvo)
    assert "y" not in resultado.codificacao and "id" in resultado.codificacao
    assert "construir_pipeline" in resultado.codigo_preprocessamento
    assert resultado.dimensoes["linhas"] == 800
    assert resultado.qualidade["ausentes"]["mecanismo"]


def test_tokens_de_ausente_sao_convertidos_antes_das_analises(tabela):
    resultado = executar_analise(tabela, "y")
    assert resultado.qualidade["ausentes"]["por_coluna"]["cor"]["quantidade"] == 31


def test_achados_nao_ficam_duplicados_dentro_dos_resultados(tabela):
    resultado = executar_analise(tabela, "y")
    assert all("achados" not in item for item in resultado.univariada["numericas"].values())
    assert "achados" not in resultado.analise_alvo["classes"]
    ordem = ("alta", "media", "baixa")
    severidades = [ordem.index(a.severidade) for a in resultado.achados]
    assert severidades == sorted(severidades)


def test_sem_alvo_pula_etapas_supervisionadas(tabela):
    resultado = executar_analise(tabela.drop(columns="y"))
    assert resultado.tarefa == Tarefa.SEM_ALVO and resultado.analise_alvo == {}
    assert resultado.codificacao["cor"].codificador_recomendado == "one_hot"


def test_tarefa_informada_prevalece_sobre_a_inferencia(tabela):
    resultado = executar_analise(tabela, "y", tarefa="multiclasse")
    assert resultado.tarefa == Tarefa.MULTICLASSE and not resultado.tarefa_inferida


@pytest.mark.parametrize("informada", ["classificacao", "classification"])
def test_tarefa_generica_de_classificacao_escolhe_binaria_ou_multiclasse(informada):
    binaria = pd.Series([0, 1] * 10)
    varias = pd.Series(list("abc") * 10)
    assert resolver_tarefa(informada, binaria, TipoVariavel.BINARIA)[0] == (
        Tarefa.CLASSIFICACAO_BINARIA
    )
    assert resolver_tarefa(informada, varias, TipoVariavel.CATEGORICA_NOMINAL)[0] == (
        Tarefa.MULTICLASSE
    )


def test_tarefa_desconhecida_levanta_erro_em_portugues():
    with pytest.raises(ValueError, match="tarefa 'xyz' desconhecida"):
        resolver_tarefa("xyz", pd.Series([1, 2, 3]), TipoVariavel.NUMERICA_DISCRETA)


def test_alvo_inexistente_levanta_erro_claro(tabela):
    with pytest.raises(ValueError, match="coluna alvo 'z' não existe"):
        executar_analise(tabela, "z")


def test_regressao_com_alvo_continuo(tabela):
    resultado = executar_analise(tabela.drop(columns="y"), "renda", tarefa="regressao")
    assert resultado.tarefa == Tarefa.REGRESSAO
    assert "distribuicao" in resultado.analise_alvo
    assert resultado.analise_alvo["distribuicao"]["transformacao"]["transformacao"] != "nenhuma"


def test_falha_em_uma_etapa_vira_aviso_e_as_outras_continuam(tabela, monkeypatch, caplog):
    original = pipeline.analisar_numerica

    def com_defeito(serie, coluna, configuracao):
        if coluna == "renda":
            raise RuntimeError("defeito simulado")
        return original(serie, coluna, configuracao)

    monkeypatch.setattr(pipeline, "analisar_numerica", com_defeito)
    with caplog.at_level(logging.WARNING, logger="eda_auto_ds"):
        resultado = executar_analise(tabela, "y")
    assert [a.parametros["etapa"] for a in resultado.avisos] == ["univariada.renda"]
    assert "defeito simulado" in resultado.avisos[0].parametros["erro"]
    assert "renda" not in resultado.univariada["numericas"]
    assert "idade" in resultado.univariada["numericas"]
    assert resultado.codigo_preprocessamento
    assert "etapa 'univariada.renda' falhou" in caplog.text


def test_falha_na_bivariada_nao_derruba_o_resto(tabela, monkeypatch):
    def quebrar(*argumentos):
        raise ValueError("sem memória")

    monkeypatch.setattr(pipeline, "correlacionar_numericas", quebrar)
    resultado = executar_analise(tabela, "y")
    assert any(a.parametros["etapa"] == "bivariada.correlacoes" for a in resultado.avisos)
    assert "categoricas" in resultado.bivariada
    assert "correlacoes" not in resultado.bivariada


def test_amostragem_e_reprodutivel_e_gera_achado():
    gerador = np.random.default_rng(1)
    grande = pd.DataFrame({"x": gerador.normal(size=3000), "y": gerador.integers(0, 2, 3000)})
    configuracao = Configuracao(limite_linhas_amostragem=1000)
    primeira = executar_analise(grande, "y", configuracao=configuracao)
    segunda = executar_analise(grande, "y", configuracao=configuracao)
    assert primeira.amostragem == {
        "aplicada": True,
        "linhas_originais": 3000,
        "linhas_analisadas": 1000,
    }
    assert primeira.univariada["numericas"]["x"] == segunda.univariada["numericas"]["x"]
    assert "avisos.amostragem" in {a.chave for a in primeira.achados}
    assert primeira.dimensoes["linhas"] == 3000


def test_leitura_de_csv_equivale_a_dataframe(tabela, tmp_path):
    caminho = tmp_path / "dados.csv"
    tabela.to_csv(caminho, index=False)
    do_arquivo = executar_analise(caminho, "y")
    assert do_arquivo.origem == str(caminho)
    assert executar_analise(tabela, "y").origem == "DataFrame"
    assert set(do_arquivo.tipos) == set(tabela.columns)


@pytest.mark.parametrize("idioma", ["pt-BR", "en"])
def test_todo_achado_e_aviso_tem_traducao(tabela, idioma, monkeypatch):
    def quebrar(*argumentos):
        raise ZeroDivisionError("divisão por zero simulada")

    monkeypatch.setattr(pipeline, "calcular_multicolinearidade", quebrar)
    resultado = executar_analise(tabela, "y", configuracao=Configuracao(idioma=idioma))
    tradutor = Tradutor(idioma)
    assert resultado.avisos
    for achado in [*resultado.achados, *resultado.avisos]:
        texto = tradutor.t(achado.chave, **achado.parametros)
        assert texto and "{" not in texto


def test_achados_de_data_nao_se_repetem(tabela):
    resultado = executar_analise(tabela, "y")
    assert "achados" not in resultado.univariada["datetime"]["data"]
    chaves = [(a.chave, a.coluna, repr(sorted(a.parametros.items()))) for a in resultado.achados]
    assert len(chaves) == len(set(chaves))
