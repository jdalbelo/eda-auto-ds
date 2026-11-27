import numpy as np
import pandas as pd
import pytest

from eda_auto_ds.ausentes import avaliar_mecanismo_ausencia
from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.idiomas import Tradutor, carregar_textos
from eda_auto_ds.imputacao import (
    REGRAS_IMPUTACAO,
    ContextoImputacao,
    RegraImputacao,
    decidir_imputacao,
    recomendar_imputacao,
    registrar_regra_imputacao,
)
from eda_auto_ds.tipos import TipoVariavel, inferir_tipos
from eda_auto_ds.univariada import analisar_numerica


def contexto(tipo, **sobrescritas):
    base = {
        "coluna": "x",
        "tipo": tipo,
        "proporcao_ausente": 0.1,
        "n_linhas": 1000,
        "mecanismo": "compativel_mcar",
        "associada_a_numerica": False,
        "assimetria": 0.0,
        "proporcao_outliers": 0.0,
        "configuracao": Configuracao(),
    }
    base.update(sobrescritas)
    return ContextoImputacao(**base)


@pytest.mark.parametrize(
    ("tipo", "sobrescritas", "estrategia", "indicador"),
    [
        (TipoVariavel.NUMERICA_CONTINUA, {"proporcao_ausente": 0.02}, "media", False),
        (TipoVariavel.NUMERICA_CONTINUA, {"assimetria": 2.0}, "mediana", True),
        (TipoVariavel.NUMERICA_CONTINUA, {"proporcao_outliers": 0.05}, "mediana", True),
        (TipoVariavel.NUMERICA_CONTINUA, {"assimetria": None}, "mediana", True),
        (TipoVariavel.NUMERICA_DISCRETA, {"proporcao_ausente": 0.8}, "mediana", True),
        (TipoVariavel.NUMERICA_CONTINUA, {"mecanismo": "informativa"}, "media", True),
        (
            TipoVariavel.NUMERICA_CONTINUA,
            {"mecanismo": "provavel_mar", "associada_a_numerica": True, "n_linhas": 1500},
            "knn",
            True,
        ),
        (
            TipoVariavel.NUMERICA_CONTINUA,
            {"mecanismo": "provavel_mar", "associada_a_numerica": True, "n_linhas": 15000},
            "iterativa",
            True,
        ),
        (
            TipoVariavel.NUMERICA_CONTINUA,
            {"mecanismo": "provavel_mar", "associada_a_numerica": True, "n_linhas": 50000},
            "media",
            True,
        ),
        (
            TipoVariavel.NUMERICA_CONTINUA,
            {"mecanismo": "provavel_mar", "associada_a_numerica": False},
            "media",
            True,
        ),
        (
            TipoVariavel.NUMERICA_CONTINUA,
            {"mecanismo": "provavel_mar", "associada_a_numerica": True, "proporcao_ausente": 0.4},
            "media",
            True,
        ),
        (TipoVariavel.CATEGORICA_NOMINAL, {"proporcao_ausente": 0.03}, "moda", False),
        (TipoVariavel.CATEGORICA_NOMINAL, {"proporcao_ausente": 0.2}, "constante", True),
        (TipoVariavel.CATEGORICA_NOMINAL, {"mecanismo": "informativa"}, "constante", True),
        (TipoVariavel.CATEGORICA_NOMINAL, {"proporcao_ausente": 0.9}, "constante", True),
        (TipoVariavel.CATEGORICA_ORDINAL, {"proporcao_ausente": 0.3}, "moda", True),
        (TipoVariavel.BINARIA, {"proporcao_ausente": 0.03}, "moda", False),
        (TipoVariavel.DATETIME, {}, "mediana", True),
        (TipoVariavel.TEXTO_LIVRE, {}, "constante", True),
    ],
)
def test_estrategia_e_indicador_por_situacao(tipo, sobrescritas, estrategia, indicador):
    decisao = decidir_imputacao(contexto(tipo, **sobrescritas))
    assert decisao.estrategia == estrategia
    assert decisao.indicador_ausencia is indicador
    assert decisao.parametros.get("add_indicator", False) is indicador


def test_colunas_sem_ausentes_ganham_imputacao_preventiva_sem_indicador():
    numerica = decidir_imputacao(contexto(TipoVariavel.NUMERICA_CONTINUA, proporcao_ausente=0.0))
    nominal = decidir_imputacao(contexto(TipoVariavel.CATEGORICA_NOMINAL, proporcao_ausente=0.0))
    texto = decidir_imputacao(contexto(TipoVariavel.TEXTO_LIVRE, proporcao_ausente=0.0))
    data = decidir_imputacao(contexto(TipoVariavel.DATETIME, proporcao_ausente=0.0))
    assert all(d.preventiva and not d.indicador_ausencia for d in (numerica, nominal, texto, data))
    assert numerica.estrategia == "media"
    assert nominal.estrategia == "moda"
    assert texto.parametros["fill_value"] == ""
    assert data.estrategia == "mediana"


def test_parametros_seguem_os_nomes_do_sklearn():
    simples = decidir_imputacao(contexto(TipoVariavel.CATEGORICA_NOMINAL, proporcao_ausente=0.3))
    assert simples.parametros["strategy"] == "constant"
    assert simples.parametros["fill_value"] == "ausente"

    iterativa = decidir_imputacao(
        contexto(
            TipoVariavel.NUMERICA_CONTINUA,
            mecanismo="provavel_mar",
            associada_a_numerica=True,
            n_linhas=10000,
            configuracao=Configuracao(semente_aleatoria=11),
        )
    )
    assert iterativa.multivariada
    assert iterativa.parametros["random_state"] == 11


def test_observacoes_acompanham_a_decisao():
    muito = decidir_imputacao(contexto(TipoVariavel.NUMERICA_CONTINUA, proporcao_ausente=0.7))
    chaves = {o.chave.rsplit(".", 1)[1] for o in muito.observacoes}
    assert {"indicador", "considerar_descartar"} <= chaves

    informativa = decidir_imputacao(
        contexto(TipoVariavel.NUMERICA_CONTINUA, mecanismo="informativa")
    )
    assert "ausencia_informativa" in {o.chave.rsplit(".", 1)[1] for o in informativa.observacoes}

    sem_ausentes = decidir_imputacao(
        contexto(TipoVariavel.NUMERICA_CONTINUA, proporcao_ausente=0.0)
    )
    assert sem_ausentes.observacoes == []


@pytest.fixture
def regras_restauradas():
    original = list(REGRAS_IMPUTACAO)
    yield
    REGRAS_IMPUTACAO[:] = original


def test_regra_propria_de_imputacao_tem_prioridade(regras_restauradas):
    regra = RegraImputacao(
        "numerica_zero",
        lambda c: c.coluna == "quantidade",
        lambda c: ("constante", {"strategy": "constant", "fill_value": 0}),
    )
    registrar_regra_imputacao(regra, antes_de="sem_ausentes_numerica")
    decisao = decidir_imputacao(
        contexto(TipoVariavel.NUMERICA_DISCRETA, coluna="quantidade", proporcao_ausente=0.2)
    )
    assert decisao.parametros["fill_value"] == 0
    assert decisao.justificativa.chave == "imputacao.justificativa.numerica_zero"


def test_toda_regra_de_imputacao_tem_justificativa_nos_dois_idiomas():
    for idioma in ("pt-BR", "en"):
        textos = carregar_textos(idioma)
        for regra in REGRAS_IMPUTACAO:
            assert f"imputacao.justificativa.{regra.nome}" in textos


@pytest.fixture
def tabela_com_ausentes():
    gerador = np.random.default_rng(21)
    linhas = 1200
    base = gerador.normal(size=linhas)
    alvo = gerador.integers(0, 2, linhas)
    com_dependencia = gerador.normal(size=linhas) + 2 * base
    com_dependencia[base > 0.8] = np.nan
    aleatoria = gerador.lognormal(size=linhas)
    aleatoria[gerador.random(linhas) < 0.1] = np.nan
    cidade = gerador.choice(["a", "b", "c", "d"], linhas).astype(object)
    cidade[gerador.random(linhas) < 0.25] = None
    return pd.DataFrame(
        {
            "id_cliente": range(linhas),
            "alvo": alvo,
            "base": base,
            "dependente": com_dependencia,
            "aleatoria": aleatoria,
            "cidade": cidade,
            "completa": gerador.normal(size=linhas),
        }
    )


def test_recomendar_imputacao_usa_mecanismo_e_analise_numerica(tabela_com_ausentes):
    configuracao = Configuracao()
    tipos = inferir_tipos(tabela_com_ausentes, configuracao)
    mecanismo = avaliar_mecanismo_ausencia(tabela_com_ausentes, tipos, configuracao, "alvo")
    analises = {
        coluna: analisar_numerica(tabela_com_ausentes[coluna], coluna, configuracao)
        for coluna, tipo in tipos.items()
        if tipo == TipoVariavel.NUMERICA_CONTINUA and coluna != "alvo"
    }
    decisoes = recomendar_imputacao(
        tabela_com_ausentes,
        tipos,
        configuracao,
        mecanismo=mecanismo,
        analises_numericas=analises,
        coluna_alvo="alvo",
    )
    assert "alvo" not in decisoes and "id_cliente" not in decisoes
    assert decisoes["dependente"].estrategia == "knn"
    assert decisoes["dependente"].indicador_ausencia
    assert decisoes["aleatoria"].estrategia == "mediana"
    assert decisoes["cidade"].estrategia == "constante"
    assert decisoes["completa"].preventiva


@pytest.mark.parametrize("idioma", ["pt-BR", "en"])
def test_decisoes_de_imputacao_renderizam_sem_chaves_soltas(idioma):
    tradutor = Tradutor(idioma)
    for tipo in TipoVariavel:
        if tipo in (TipoVariavel.IDENTIFICADOR, TipoVariavel.CONSTANTE):
            continue
        for ausente in (0.0, 0.02, 0.2, 0.8):
            for mecanismo in ("compativel_mcar", "provavel_mar", "informativa", None):
                decisao = decidir_imputacao(
                    contexto(
                        tipo,
                        proporcao_ausente=ausente,
                        mecanismo=mecanismo,
                        associada_a_numerica=True,
                    )
                )
                texto = decisao.renderizar(tradutor)
                assert texto["justificativa"] and "{" not in texto["justificativa"]
                assert all(obs and "{" not in obs for obs in texto["observacoes"])
