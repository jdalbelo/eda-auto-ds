import numpy as np
import pandas as pd
import pytest

from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.tipos import (
    Tarefa,
    TipoVariavel,
    converter_colunas,
    inferir_tarefa,
    inferir_tipo_coluna,
    inferir_tipos,
    obter_ordens,
)


@pytest.fixture
def configuracao():
    return Configuracao()


@pytest.fixture
def gerador():
    return np.random.default_rng(0)


CASOS_TIPOS = [
    ("continua", lambda g: pd.Series(g.normal(size=200)), TipoVariavel.NUMERICA_CONTINUA),
    ("discreta", lambda g: pd.Series(g.integers(0, 6, size=200)), TipoVariavel.NUMERICA_DISCRETA),
    ("binaria_int", lambda g: pd.Series(g.integers(0, 2, size=200)), TipoVariavel.BINARIA),
    ("binaria_texto", lambda g: pd.Series(g.choice(["sim", "nao"], 200)), TipoVariavel.BINARIA),
    ("binaria_bool", lambda g: pd.Series(g.choice([True, False], 200)), TipoVariavel.BINARIA),
    (
        "cidade",
        lambda g: pd.Series(g.choice(["A", "B", "C", "D"], 200)),
        TipoVariavel.CATEGORICA_NOMINAL,
    ),
    ("id_cliente", lambda g: pd.Series(range(1, 201)), TipoVariavel.IDENTIFICADOR),
    ("constante", lambda g: pd.Series(["x"] * 200), TipoVariavel.CONSTANTE),
    ("vazia", lambda g: pd.Series([np.nan] * 200), TipoVariavel.CONSTANTE),
    (
        "criado_em",
        lambda g: pd.Series(pd.date_range("2024-01-01", periods=200).astype(str)),
        TipoVariavel.DATETIME,
    ),
    (
        "data_nativa",
        lambda g: pd.Series(pd.date_range("2024-01-01", periods=200)),
        TipoVariavel.DATETIME,
    ),
]


@pytest.mark.parametrize(("nome", "construir", "esperado"), CASOS_TIPOS)
def test_inferencia_de_tipo_por_caso(nome, construir, esperado, gerador, configuracao):
    assert inferir_tipo_coluna(construir(gerador), nome, configuracao) == esperado


def test_numero_em_texto_com_virgula_decimal_e_numerico(gerador, configuracao):
    serie = pd.Series([f"{valor:.2f}".replace(".", ",") for valor in gerador.normal(size=100)])
    assert inferir_tipo_coluna(serie, "preco", configuracao) == TipoVariavel.NUMERICA_CONTINUA


def test_texto_longo_e_unico_vira_texto_livre(configuracao):
    serie = pd.Series([f"cliente reclamou do atendimento número {i} na loja" for i in range(100)])
    assert inferir_tipo_coluna(serie, "comentario", configuracao) == TipoVariavel.TEXTO_LIVRE


def test_texto_unico_curto_vira_identificador(configuracao):
    serie = pd.Series([f"AB{i:04d}" for i in range(100)])
    assert inferir_tipo_coluna(serie, "protocolo", configuracao) == TipoVariavel.IDENTIFICADOR


def test_ordinal_e_detectada_por_vocabulario_conhecido(gerador, configuracao):
    serie = pd.Series(gerador.choice(["baixo", "médio", "alto"], 100))
    assert inferir_tipo_coluna(serie, "risco", configuracao) == TipoVariavel.CATEGORICA_ORDINAL


def test_ordem_inferida_respeita_a_escala_e_mantem_a_grafia(gerador, configuracao):
    tabela = pd.DataFrame({"risco": gerador.choice(["alto", "médio", "baixo"], 100)})
    tipos = inferir_tipos(tabela, configuracao)
    assert obter_ordens(tabela, tipos, configuracao)["risco"] == ["baixo", "médio", "alto"]


def test_ordem_informada_pelo_usuario_tem_prioridade(gerador):
    configuracao = Configuracao(ordens_ordinais={"nivel": ["jr", "pl", "sr"]})
    tabela = pd.DataFrame({"nivel": gerador.choice(["jr", "pl", "sr"], 50)})
    tipos = inferir_tipos(tabela, configuracao)
    assert tipos["nivel"] == TipoVariavel.CATEGORICA_ORDINAL
    assert obter_ordens(tabela, tipos, configuracao)["nivel"] == ["jr", "pl", "sr"]


def test_tipo_manual_sobrescreve_inferencia(gerador):
    configuracao = Configuracao(tipos_manuais={"codigo": "categorica_nominal"})
    serie = pd.Series(range(1, 101))
    assert inferir_tipo_coluna(serie, "codigo", configuracao) == TipoVariavel.CATEGORICA_NOMINAL


def test_inferir_tipos_cobre_todas_as_colunas(gerador, configuracao):
    tabela = pd.DataFrame({"a": gerador.normal(size=50), "b": gerador.choice(["x", "y", "z"], 50)})
    assert set(inferir_tipos(tabela, configuracao)) == {"a", "b"}


@pytest.mark.parametrize(
    ("tipo_alvo", "valores", "esperada"),
    [
        (TipoVariavel.BINARIA, [0, 1] * 10, Tarefa.CLASSIFICACAO_BINARIA),
        (TipoVariavel.CATEGORICA_NOMINAL, list("abc") * 10, Tarefa.MULTICLASSE),
        (TipoVariavel.NUMERICA_DISCRETA, [1, 2, 3, 4] * 10, Tarefa.MULTICLASSE),
        (TipoVariavel.NUMERICA_CONTINUA, list(np.linspace(0, 1, 40)), Tarefa.REGRESSAO),
    ],
)
def test_tarefa_e_inferida_pelo_tipo_do_alvo(tipo_alvo, valores, esperada):
    tarefa, inferida = inferir_tarefa(pd.Series(valores), tipo_alvo)
    assert tarefa == esperada and inferida


def test_tarefa_informada_nao_e_marcada_como_inferida():
    tarefa, inferida = inferir_tarefa(
        pd.Series([1, 2, 3]), TipoVariavel.NUMERICA_DISCRETA, "regressao"
    )
    assert tarefa == Tarefa.REGRESSAO and not inferida


def test_converter_colunas_transforma_texto_em_numero_e_data(configuracao):
    tabela = pd.DataFrame(
        {
            "preco": [f"{valor:.2f}".replace(".", ",") for valor in np.linspace(1, 50, 60)],
            "criado_em": pd.date_range("2024-01-01", periods=60).astype(str),
            "cidade": ["a", "b", "c"] * 20,
        }
    )
    tipos = inferir_tipos(tabela, configuracao)
    convertida = converter_colunas(tabela, tipos)
    assert pd.api.types.is_numeric_dtype(convertida["preco"])
    assert pd.api.types.is_datetime64_any_dtype(convertida["criado_em"])
    assert convertida["cidade"].dtype == tabela["cidade"].dtype
    assert not pd.api.types.is_numeric_dtype(tabela["preco"])


def test_converter_colunas_mantem_nulos_nas_mesmas_posicoes(configuracao):
    tabela = pd.DataFrame({"nota": ["1,5", None, "2,5", "3,5"] * 15})
    convertida = converter_colunas(tabela, inferir_tipos(tabela, configuracao))
    assert convertida["nota"].isna().tolist() == tabela["nota"].isna().tolist()
    assert convertida["nota"].iloc[0] == 1.5


def test_identificador_numerico_com_poucas_repeticoes(configuracao):
    serie = pd.Series(list(range(1, 101)) + [5, 7, 9])
    assert inferir_tipo_coluna(serie, "id_cliente", configuracao) == TipoVariavel.IDENTIFICADOR


def test_inteiro_repetido_sem_nome_de_id_nao_e_identificador(gerador, configuracao):
    serie = pd.Series(gerador.integers(0, 1000, 200))
    assert inferir_tipo_coluna(serie, "pontos", configuracao) != TipoVariavel.IDENTIFICADOR
