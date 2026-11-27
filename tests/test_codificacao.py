import numpy as np
import pandas as pd
import pytest

from eda_auto_ds import codificacao
from eda_auto_ds.codificacao import (
    REGRAS,
    ContextoColuna,
    Regra,
    decidir_coluna,
    recomendar_codificacao,
    registrar_regra,
    resolver_familia,
)
from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.idiomas import Tradutor, carregar_textos
from eda_auto_ds.tipos import Tarefa, TipoVariavel, inferir_tipos, obter_ordens


def contexto(tipo, **sobrescritas):
    base = {
        "coluna": "x",
        "tipo": tipo,
        "familia": "linear",
        "tarefa": Tarefa.CLASSIFICACAO_BINARIA,
        "cardinalidade": 5,
        "proporcao_ausente": 0.0,
        "categorias_raras": 0,
        "ja_numerica": False,
        "ordem": None,
        "configuracao": Configuracao(),
    }
    base.update(sobrescritas)
    return ContextoColuna(**base)


@pytest.mark.parametrize(
    ("tipo", "sobrescritas", "codificador", "precisa"),
    [
        (TipoVariavel.IDENTIFICADOR, {}, "descartar", False),
        (TipoVariavel.CONSTANTE, {}, "descartar", False),
        (TipoVariavel.NUMERICA_CONTINUA, {}, "nenhum", False),
        (TipoVariavel.NUMERICA_DISCRETA, {}, "nenhum", False),
        (TipoVariavel.BINARIA, {"ja_numerica": True}, "nenhum", False),
        (TipoVariavel.BINARIA, {}, "binario", True),
        (TipoVariavel.CATEGORICA_ORDINAL, {"ordem": ["a", "b"]}, "ordinal", True),
        (TipoVariavel.CATEGORICA_NOMINAL, {"cardinalidade": 4}, "one_hot", True),
        (TipoVariavel.CATEGORICA_NOMINAL, {"cardinalidade": 10}, "one_hot", True),
        (TipoVariavel.CATEGORICA_NOMINAL, {"cardinalidade": 11}, "alvo", True),
        (TipoVariavel.CATEGORICA_NOMINAL, {"cardinalidade": 50}, "alvo", True),
        (TipoVariavel.CATEGORICA_NOMINAL, {"cardinalidade": 51}, "alvo", True),
        (TipoVariavel.DATETIME, {}, "componentes_datetime", True),
        (TipoVariavel.TEXTO_LIVRE, {}, "tfidf", True),
    ],
)
def test_regras_por_tipo_na_familia_linear(tipo, sobrescritas, codificador, precisa):
    decisao = decidir_coluna(contexto(tipo, **sobrescritas))
    assert decisao.codificador_recomendado == codificador
    assert decisao.precisa_codificador is precisa


@pytest.mark.parametrize(
    ("familia", "cardinalidade", "esperado"),
    [
        ("linear", 30, "alvo"),
        ("rede_neural", 30, "alvo"),
        ("arvore", 30, "ordinal_arbitrario"),
        ("arvore", 200, "alvo"),
        ("arvore", 5, "one_hot"),
    ],
)
def test_cardinalidade_media_depende_da_familia(familia, cardinalidade, esperado):
    decisao = decidir_coluna(
        contexto(TipoVariavel.CATEGORICA_NOMINAL, familia=familia, cardinalidade=cardinalidade)
    )
    assert decisao.codificador_recomendado == esperado


def test_sem_alvo_cai_em_alternativas_sem_supervisao():
    media = decidir_coluna(
        contexto(TipoVariavel.CATEGORICA_NOMINAL, tarefa=Tarefa.SEM_ALVO, cardinalidade=30)
    )
    alta = decidir_coluna(
        contexto(TipoVariavel.CATEGORICA_NOMINAL, tarefa=Tarefa.SEM_ALVO, cardinalidade=300)
    )
    assert media.codificador_recomendado == "one_hot"
    assert alta.codificador_recomendado == "ordinal_arbitrario"
    assert any(o.chave.endswith("sem_alvo") for o in alta.observacoes)


def test_one_hot_do_linear_descarta_a_primeira_e_arvore_nao():
    linear = decidir_coluna(contexto(TipoVariavel.CATEGORICA_NOMINAL))
    arvore = decidir_coluna(contexto(TipoVariavel.CATEGORICA_NOMINAL, familia="arvore"))
    assert linear.parametros["drop"] == "first"
    assert "drop" not in arvore.parametros
    assert linear.parametros["handle_unknown"] == "ignore"


def test_categorias_raras_ativam_agrupamento_de_infrequentes():
    decisao = decidir_coluna(contexto(TipoVariavel.CATEGORICA_NOMINAL, categorias_raras=3))
    assert decisao.parametros["min_frequency"] == Configuracao().limite_categoria_rara
    assert decisao.parametros["handle_unknown"] == "infrequent_if_exist"
    assert any(o.chave.endswith("raras_agrupadas") for o in decisao.observacoes)

    uma_rara = decidir_coluna(contexto(TipoVariavel.CATEGORICA_NOMINAL, categorias_raras=1))
    assert "min_frequency" not in uma_rara.parametros


def test_ordinal_usa_a_ordem_informada_e_reserva_codigo_para_desconhecidos():
    decisao = decidir_coluna(
        contexto(TipoVariavel.CATEGORICA_ORDINAL, ordem=["baixo", "medio", "alto"])
    )
    assert decisao.parametros["categories"] == [["baixo", "medio", "alto"]]
    assert decisao.parametros["unknown_value"] == -1


def test_alvo_usa_a_semente_da_configuracao():
    configuracao = Configuracao(semente_aleatoria=7)
    decisao = decidir_coluna(
        contexto(TipoVariavel.CATEGORICA_NOMINAL, cardinalidade=30, configuracao=configuracao)
    )
    assert decisao.parametros["random_state"] == 7


def test_ausentes_geram_observacao_apenas_quando_ha_codificador():
    com_codificador = decidir_coluna(
        contexto(TipoVariavel.CATEGORICA_NOMINAL, proporcao_ausente=0.12)
    )
    numerica = decidir_coluna(contexto(TipoVariavel.NUMERICA_CONTINUA, proporcao_ausente=0.12))
    assert any(o.chave.endswith("ausentes") for o in com_codificador.observacoes)
    assert not any(o.chave.endswith("ausentes") for o in numerica.observacoes)


@pytest.mark.parametrize(
    ("familia", "observacao"),
    [
        ("linear", "escala_necessaria"),
        ("rede_neural", "escala_necessaria"),
        ("arvore", "escala_dispensavel"),
    ],
)
def test_numericas_recebem_orientacao_de_escala_pela_familia(familia, observacao):
    decisao = decidir_coluna(contexto(TipoVariavel.NUMERICA_CONTINUA, familia=familia))
    assert [o.chave.rsplit(".", 1)[1] for o in decisao.observacoes] == [observacao]


def test_datetime_so_usa_componentes_ciclicos_fora_de_arvore():
    assert decidir_coluna(contexto(TipoVariavel.DATETIME)).parametros["ciclico"] is True
    arvore = decidir_coluna(contexto(TipoVariavel.DATETIME, familia="arvore"))
    assert arvore.parametros["ciclico"] is False


def test_familia_auto_equivale_a_linear():
    assert resolver_familia("auto") == "linear"
    assert resolver_familia("arvore") == "arvore"


def test_multiclasse_acrescenta_aviso_do_target_encoder():
    decisao = decidir_coluna(
        contexto(TipoVariavel.CATEGORICA_NOMINAL, cardinalidade=30, tarefa=Tarefa.MULTICLASSE)
    )
    assert any(o.chave.endswith("alvo_multiclasse") for o in decisao.observacoes)


@pytest.fixture
def regras_restauradas():
    original = list(REGRAS)
    yield
    REGRAS[:] = original


def test_regra_propria_tem_prioridade_quando_registrada_antes(regras_restauradas):
    regra = Regra(
        "nominal_com_tres_categorias",
        lambda c: c.tipo == TipoVariavel.CATEGORICA_NOMINAL and c.cardinalidade == 3,
        lambda c: ("ordinal_arbitrario", {}),
    )
    registrar_regra(regra, antes_de="nominal_baixa")
    decisao = decidir_coluna(contexto(TipoVariavel.CATEGORICA_NOMINAL, cardinalidade=3))
    assert decisao.codificador_recomendado == "ordinal_arbitrario"
    assert decisao.justificativa.chave == "codificacao.justificativa.nominal_com_tres_categorias"
    outra = decidir_coluna(contexto(TipoVariavel.CATEGORICA_NOMINAL, cardinalidade=4))
    assert outra.codificador_recomendado == "one_hot"


def test_coluna_sem_regra_levanta_erro_claro(regras_restauradas):
    REGRAS.clear()
    with pytest.raises(LookupError, match="'x'"):
        decidir_coluna(contexto(TipoVariavel.NUMERICA_CONTINUA))


def test_toda_regra_tem_justificativa_traduzida_nos_dois_idiomas():
    for idioma in ("pt-BR", "en"):
        textos = carregar_textos(idioma)
        for regra in codificacao.REGRAS:
            assert regra.chave_justificativa in textos


@pytest.fixture
def tabela_mista():
    gerador = np.random.default_rng(3)
    linhas = 400
    return pd.DataFrame(
        {
            "id_cliente": range(linhas),
            "alvo": gerador.integers(0, 2, linhas),
            "idade": gerador.normal(40, 10, linhas),
            "ativo": gerador.choice(["sim", "nao"], linhas),
            "nivel": gerador.choice(["baixo", "medio", "alto"], linhas),
            "cor": gerador.choice(["azul", "verde", "rosa", "preto"], linhas),
            "cidade": gerador.choice([f"c{i}" for i in range(30)], linhas),
            "constante": "x",
            "data": pd.date_range("2024-01-01", periods=linhas),
        }
    )


def test_recomendar_codificacao_cobre_todas_as_colunas_menos_o_alvo(tabela_mista):
    configuracao = Configuracao()
    tipos = inferir_tipos(tabela_mista, configuracao)
    decisoes = recomendar_codificacao(
        tabela_mista,
        tipos,
        configuracao,
        coluna_alvo="alvo",
        tarefa=Tarefa.CLASSIFICACAO_BINARIA,
        ordens=obter_ordens(tabela_mista, tipos, configuracao),
    )
    assert set(decisoes) == set(tabela_mista.columns) - {"alvo"}
    codificadores = {c: d.codificador_recomendado for c, d in decisoes.items()}
    assert codificadores == {
        "id_cliente": "descartar",
        "idade": "nenhum",
        "ativo": "binario",
        "nivel": "ordinal",
        "cor": "one_hot",
        "cidade": "alvo",
        "constante": "descartar",
        "data": "componentes_datetime",
    }
    assert decisoes["nivel"].parametros["categories"] == [["baixo", "medio", "alto"]]


@pytest.mark.parametrize("idioma", ["pt-BR", "en"])
@pytest.mark.parametrize("familia", ["linear", "arvore", "rede_neural", "auto"])
def test_decisoes_renderizam_nos_dois_idiomas_com_os_campos_da_especificacao(
    idioma, familia, tabela_mista
):
    tabela_mista.loc[tabela_mista.index[:20], "cor"] = None
    configuracao = Configuracao(familia_modelo=familia)
    tipos = inferir_tipos(tabela_mista, configuracao)
    decisoes = recomendar_codificacao(
        tabela_mista,
        tipos,
        configuracao,
        coluna_alvo="alvo",
        tarefa=Tarefa.MULTICLASSE,
        ordens=obter_ordens(tabela_mista, tipos, configuracao),
    )
    tradutor = Tradutor(idioma)
    for decisao in decisoes.values():
        texto = decisao.renderizar(tradutor)
        assert set(texto) >= {
            "precisa_codificador",
            "codificador_recomendado",
            "justificativa",
            "observacoes",
        }
        assert texto["justificativa"] and "{" not in texto["justificativa"]
        assert all(obs and "{" not in obs for obs in texto["observacoes"])


def test_todas_as_observacoes_possiveis_tem_traducao():
    chaves_usadas = set()
    for tarefa in (Tarefa.MULTICLASSE, Tarefa.SEM_ALVO):
        for familia in ("linear", "arvore", "rede_neural"):
            for tipo, cardinalidade in (
                (TipoVariavel.CATEGORICA_NOMINAL, 5),
                (TipoVariavel.CATEGORICA_NOMINAL, 30),
                (TipoVariavel.CATEGORICA_NOMINAL, 300),
                (TipoVariavel.BINARIA, 2),
                (TipoVariavel.CATEGORICA_ORDINAL, 3),
                (TipoVariavel.NUMERICA_CONTINUA, 100),
                (TipoVariavel.DATETIME, 100),
            ):
                decisao = decidir_coluna(
                    contexto(
                        tipo,
                        proporcao_ausente=0.1,
                        categorias_raras=2,
                        tarefa=tarefa,
                        familia=familia,
                        cardinalidade=cardinalidade,
                        ordem=["a", "b", "c"],
                    )
                )
                chaves_usadas.update(o.chave for o in decisao.observacoes)
    for idioma in ("pt-BR", "en"):
        assert chaves_usadas <= set(carregar_textos(idioma))
    assert len(chaves_usadas) >= 15
