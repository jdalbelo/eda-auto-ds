"""Testes de regressão para erros que passavam sem aviso."""

import numpy as np
import pandas as pd
import pytest

from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.idiomas import Tradutor
from eda_auto_ds.pipeline import executar_analise
from eda_auto_ds.relatorio.montagem import montar_documento


def executar_script(codigo):
    espaco = {}
    exec(compile(codigo, "sugestao_preprocessamento.py", "exec"), espaco)
    return espaco


def test_target_encoder_em_regressao_com_alvo_inteiro_gera_uma_coluna():
    gerador = np.random.default_rng(0)
    tabela = pd.DataFrame(
        {
            "cidade": gerador.choice([f"c{i}" for i in range(30)], 600),
            "y": gerador.integers(0, 40, 600),
        }
    )
    resultado = executar_analise(tabela, "y", "regressao")
    preprocessador = executar_script(resultado.codigo_preprocessamento)[
        "construir_preprocessador"
    ]()

    transformada = preprocessador.fit_transform(tabela[["cidade"]], tabela["y"])

    assert transformada.shape == (600, 1)


@pytest.fixture
def tabela_com_vazamento():
    gerador = np.random.default_rng(1)
    alvo = gerador.integers(0, 2, 400)
    return pd.DataFrame(
        {
            "vaz": alvo * 10 + gerador.normal(0, 0.1, 400),
            "y_anterior": gerador.normal(size=400),
            "x": gerador.normal(size=400),
            "y": alvo,
        }
    ).rename(columns={"y_anterior": "alvo_anterior", "y": "alvo"})


def colunas_usadas(codigo):
    preprocessador = executar_script(codigo)["construir_preprocessador"]()
    return {coluna for _, _, colunas in preprocessador.transformers for coluna in colunas}


def test_coluna_com_vazamento_fica_fora_do_script(tabela_com_vazamento):
    resultado = executar_analise(tabela_com_vazamento, "alvo")

    assert "vaz" not in colunas_usadas(resultado.codigo_preprocessamento)
    assert "vaz" in executar_script(resultado.codigo_preprocessamento)["COLUNAS_DESCARTADAS"]
    assert resultado.codificacao["vaz"].justificativa.chave.endswith(".vazamento")


def test_suspeita_so_pelo_nome_continua_no_script(tabela_com_vazamento):
    resultado = executar_analise(tabela_com_vazamento, "alvo")

    assert "alvo_anterior" in colunas_usadas(resultado.codigo_preprocessamento)


def test_usuario_pode_manter_coluna_apontada_como_vazamento(tabela_com_vazamento):
    configuracao = Configuracao(manter_colunas_com_vazamento=["vaz"])

    resultado = executar_analise(tabela_com_vazamento, "alvo", configuracao=configuracao)

    assert configuracao.manter_colunas_com_vazamento == ["vaz"]
    assert "vaz" in colunas_usadas(resultado.codigo_preprocessamento)


@pytest.mark.parametrize("idioma", ["pt-BR", "en"])
def test_relatorio_explica_o_descarte_por_vazamento(tabela_com_vazamento, idioma):
    resultado = executar_analise(
        tabela_com_vazamento, "alvo", configuracao=Configuracao(idioma=idioma)
    )
    documento = montar_documento(resultado, com_graficos=False)
    texto = str(documento)
    sem_valor = Tradutor(idioma).t("relatorio.checklist.descartar", colunas="vaz")

    assert resultado.codificacao["vaz"].justificativa.chave.endswith(".vazamento")
    assert resultado.codificacao["vaz"].renderizar(Tradutor(idioma))["justificativa"] in texto
    assert sem_valor not in texto


def tabela_de_datas(textos):
    gerador = np.random.default_rng(2)
    return pd.DataFrame({"data": textos, "y": gerador.integers(0, 2, len(textos))})


DIAS = pd.date_range("2024-01-01", periods=300)


@pytest.mark.parametrize(
    "formato", ["%d/%m/%Y", "%d-%m-%Y", "%d/%m/%y", "%d/%m/%Y %H:%M", "%m/%d/%Y", "%Y-%m-%d"]
)
def test_datas_sao_lidas_na_ordem_certa(formato):
    resultado = executar_analise(tabela_de_datas(DIAS.strftime(formato)), "y")

    analise = resultado.univariada["datetime"]["data"]
    assert (analise["inicio"][:10], analise["fim"][:10]) == ("2024-01-01", "2024-10-26")
    assert analise["frequencia"] == "D"
    assert resultado.analise_alvo["divisao"]["estrategia"] == "temporal"
    assert not [a for a in resultado.achados if a.chave.startswith("achados.data")]


# todos os dias e meses até 12: não há como saber a ordem só pelos valores
AMBIGUAS = [f"{dia:02d}/{mes:02d}/2024" for mes in range(1, 4) for dia in range(1, 13)]


@pytest.mark.parametrize(
    ("preferencia", "fim", "avisa"),
    [(None, "2024-03-12", True), (True, "2024-03-12", False), (False, "2024-12-03", False)],
)
def test_datas_ambiguas_usam_dia_primeiro_e_avisam(preferencia, fim, avisa):
    configuracao = Configuracao(datas_dia_primeiro=preferencia)

    resultado = executar_analise(tabela_de_datas(AMBIGUAS), "y", configuracao=configuracao)

    assert resultado.univariada["datetime"]["data"]["fim"][:10] == fim
    chaves = [a.chave for a in resultado.achados]
    assert ("achados.data_ambigua" in chaves) is avisa


@pytest.mark.parametrize("idioma", ["pt-BR", "en"])
def test_data_fora_do_formato_vira_ausente_em_vez_de_inverter(idioma):
    textos = list(DIAS.strftime("%d/%m/%Y"))
    textos[5] = "03/25/2024"

    resultado = executar_analise(
        tabela_de_datas(textos), "y", configuracao=Configuracao(idioma=idioma)
    )

    [achado] = [a for a in resultado.achados if a.chave == "achados.datas_invalidas"]
    assert achado.parametros == {"coluna": "data", "quantidade": 1}
    assert "data" in Tradutor(idioma).t(achado.chave, **achado.parametros)


@pytest.mark.parametrize("formato", ["%d/%m/%Y", "%d/%m/%y %H:%M", "%m/%d/%Y"])
def test_script_gerado_le_as_datas_na_mesma_ordem_da_analise(formato):
    tabela = tabela_de_datas(DIAS.strftime(formato))
    codigo = executar_analise(tabela, "y").codigo_preprocessamento
    espaco = executar_script(codigo)
    # inclui datas que sozinhas seriam ambíguas, um ausente e o formato do treino
    novos = pd.DataFrame(
        {"data": [pd.Timestamp("2024-03-05").strftime(formato), None]}, dtype=object
    )

    preprocessador = espaco["construir_preprocessador"]().fit(tabela[["data"]], tabela["y"])
    [extrator] = [t for _, t, colunas in preprocessador.transformers_ if colunas == ["data"]]
    componentes = extrator.named_steps["extrator"].transform(novos)

    assert componentes.iloc[0][["data_ano", "data_mes", "data_dia_semana"]].tolist() == [2024, 3, 1]
    assert componentes.iloc[1].isna().all()


@pytest.mark.parametrize("marcador", [None, np.nan, pd.NA], ids=["None", "nan", "NA"])
def test_script_gerado_imputa_qualquer_marcador_de_ausente_em_texto(marcador):
    gerador = np.random.default_rng(3)
    palavras = [f"palavra{i}" for i in range(80)]
    tabela = pd.DataFrame(
        {
            "cor": gerador.choice(["azul", "verde", "rosa"], 300, p=[0.6, 0.2, 0.2]),
            "comentario": [" ".join(gerador.choice(palavras, 8)) for _ in range(300)],
            "y": gerador.integers(0, 2, 300),
        }
    )
    codigo = executar_analise(tabela, "y").codigo_preprocessamento
    entradas = tabela[["cor", "comentario"]].astype(object)
    entradas.iloc[:20] = marcador
    preprocessador = executar_script(codigo)["construir_preprocessador"]()

    preprocessador.fit(entradas, tabela["y"])

    # o ausente tem que ser tratado como a moda ("azul") e como texto vazio
    ausente = preprocessador.transform(entradas.iloc[[0]])
    esperado = preprocessador.transform(
        pd.DataFrame({"cor": ["azul"], "comentario": [""]}, dtype=object)
    )
    np.testing.assert_allclose(densa(ausente), densa(esperado))


def densa(matriz):
    return matriz.toarray() if hasattr(matriz, "toarray") else np.asarray(matriz, float)
