import numpy as np
import pandas as pd
import pytest

from eda_auto_ds.analise_alvo import (
    analisar_alvo_regressao,
    analisar_classes,
    calcular_informacao_mutua,
    gerar_achado_divisao,
    gerar_achados_ranking,
    ranquear_variaveis,
    sugerir_divisao,
)
from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.idiomas import Tradutor
from eda_auto_ds.tipos import Tarefa, inferir_tipos


@pytest.fixture
def configuracao():
    return Configuracao()


@pytest.fixture
def gerador():
    return np.random.default_rng(33)


@pytest.fixture
def tabela_classificacao(gerador):
    linhas = 600
    alvo = gerador.integers(0, 2, linhas)
    return pd.DataFrame(
        {
            "id_cliente": range(linhas),
            "alvo": alvo,
            "x_forte": gerador.normal(alvo * 1.5, 1.0),
            "x_ruido": gerador.normal(size=linhas),
            "cat_forte": np.where(gerador.random(linhas) < 0.8, np.where(alvo == 1, "a", "b"), "c"),
            "cat_ruido": gerador.choice(["p", "q", "r"], linhas),
            "muitas": gerador.choice([f"k{i}" for i in range(60)], linhas),
        }
    )


@pytest.fixture
def tabela_regressao(gerador):
    linhas = 500
    x_linear = gerador.normal(size=linhas)
    grupo = gerador.choice(["a", "b", "c"], linhas)
    deslocamento = pd.Series(grupo).map({"a": 0.0, "b": 1.0, "c": 2.0}).to_numpy()
    return pd.DataFrame(
        {
            "alvo": 3 * x_linear + deslocamento + gerador.normal(size=linhas),
            "x_linear": x_linear,
            "x_ruido": gerador.normal(size=linhas),
            "grupo": grupo,
            "grupo_ruido": gerador.choice(["m", "n"], linhas),
        }
    )


@pytest.mark.parametrize(
    ("proporcoes", "nivel", "deve_ter", "nao_deve_ter"),
    [
        ((50, 50), "balanceado", [], ["class_weight", "metricas"]),
        ((200, 100), "leve", ["class_weight", "estratificar"], ["smote", "metricas"]),
        ((400, 100), "moderado", ["class_weight", "estratificar", "metricas"], ["smote"]),
        ((950, 50), "severo", ["class_weight", "smote", "undersampling", "metricas"], []),
    ],
)
def test_nivel_de_desbalanceamento_e_recomendacoes(proporcoes, nivel, deve_ter, nao_deve_ter):
    serie = pd.Series(["maioria"] * proporcoes[0] + ["minoria"] * proporcoes[1])
    resultado = analisar_classes(serie, "alvo")
    assert resultado["nivel"] == nivel
    assert resultado["razao_desbalanceamento"] == pytest.approx(proporcoes[0] / proporcoes[1])
    assert set(deve_ter) <= set(resultado["recomendacoes"])
    assert not set(nao_deve_ter) & set(resultado["recomendacoes"])
    assert resultado["maioria"] == "maioria" and resultado["minoria"] == "minoria"


def test_classes_balanceadas_tem_entropia_maxima():
    resultado = analisar_classes(pd.Series([0, 1, 2] * 40), "alvo")
    assert resultado["entropia_normalizada"] == pytest.approx(1.0)
    assert sum(item["proporcao"] for item in resultado["classes"]) == pytest.approx(1.0)


def test_classe_com_poucos_exemplos_troca_smote_por_aviso():
    serie = pd.Series(["a"] * 500 + ["b"] * 4)
    resultado = analisar_classes(serie, "alvo")
    assert "smote" not in resultado["recomendacoes"]
    assert "poucos_exemplos" in resultado["recomendacoes"]


def test_ranking_de_classificacao_poe_as_features_informativas_no_topo(
    tabela_classificacao, configuracao
):
    tipos = inferir_tipos(tabela_classificacao, configuracao)
    resultado = ranquear_variaveis(
        tabela_classificacao, tipos, "alvo", Tarefa.CLASSIFICACAO_BINARIA, configuracao
    )
    ordem = [entrada["coluna"] for entrada in resultado["ranking"]]
    assert set(ordem[:2]) == {"x_forte", "cat_forte"}
    significativas = {e["coluna"] for e in resultado["ranking"] if e["significativo"]}
    assert significativas == {"x_forte", "cat_forte"}
    assert [e["posicao"] for e in resultado["ranking"]] == list(range(1, len(ordem) + 1))


def test_ranking_usa_o_teste_certo_para_cada_tipo_de_feature(tabela_classificacao, configuracao):
    tipos = inferir_tipos(tabela_classificacao, configuracao)
    resultado = ranquear_variaveis(
        tabela_classificacao, tipos, "alvo", Tarefa.CLASSIFICACAO_BINARIA, configuracao
    )
    por_coluna = {e["coluna"]: e for e in resultado["ranking"]}
    assert por_coluna["x_forte"]["familia"] == "grupos"
    assert por_coluna["x_forte"]["eixos"] == ("x_forte", "alvo")
    assert por_coluna["cat_forte"]["familia"] == "categorica"
    assert por_coluna["cat_forte"]["tipo_efeito"] == "cramer_v"
    assert all(e["p_valor_ajustado"] >= e["p_valor"] - 1e-12 for e in resultado["ranking"])


def test_ranking_ignora_id_e_alta_cardinalidade_com_motivo(tabela_classificacao, configuracao):
    tipos = inferir_tipos(tabela_classificacao, configuracao)
    resultado = ranquear_variaveis(
        tabela_classificacao, tipos, "alvo", Tarefa.CLASSIFICACAO_BINARIA, configuracao
    )
    motivos = {item["coluna"]: item["motivo"] for item in resultado["ignoradas"]}
    assert motivos["id_cliente"] == "tipo_sem_teste"
    assert motivos["muitas"] == "cardinalidade_alta"


def test_ranking_multiclasse_funciona(gerador, configuracao):
    alvo = gerador.choice(["x", "y", "z"], 600)
    deslocamento = pd.Series(alvo).map({"x": 0.0, "y": 1.0, "z": 3.0}).to_numpy()
    tabela = pd.DataFrame(
        {"alvo": alvo, "forte": gerador.normal(deslocamento), "ruido": gerador.normal(size=600)}
    )
    resultado = ranquear_variaveis(
        tabela, inferir_tipos(tabela, configuracao), "alvo", Tarefa.MULTICLASSE, configuracao
    )
    assert resultado["ranking"][0]["coluna"] == "forte"
    assert resultado["ranking"][0]["significativo"]


def test_ranking_de_regressao_usa_correlacao_e_comparacao_de_grupos(tabela_regressao, configuracao):
    tipos = inferir_tipos(tabela_regressao, configuracao)
    resultado = ranquear_variaveis(tabela_regressao, tipos, "alvo", Tarefa.REGRESSAO, configuracao)
    por_coluna = {e["coluna"]: e for e in resultado["ranking"]}
    assert por_coluna["x_linear"]["familia"] == "correlacao"
    assert por_coluna["x_linear"]["teste"] == "pearson"
    assert por_coluna["x_linear"]["significativo"]
    assert not por_coluna["x_ruido"]["significativo"]
    assert por_coluna["grupo"]["familia"] == "grupos"
    assert por_coluna["grupo"]["eixos"] == ("alvo", "grupo")
    assert por_coluna["grupo"]["significativo"]
    assert resultado["ranking"][0]["coluna"] == "x_linear"


def test_regressao_com_feature_assimetrica_usa_spearman(gerador, configuracao):
    x = gerador.lognormal(0, 1, 400)
    tabela = pd.DataFrame({"alvo": np.log(x) + gerador.normal(scale=0.3, size=400), "x": x})
    resultado = ranquear_variaveis(
        tabela, inferir_tipos(tabela, configuracao), "alvo", Tarefa.REGRESSAO, configuracao
    )
    assert resultado["ranking"][0]["teste"] == "spearman"


def test_informacao_mutua_e_maior_nas_features_informativas(
    tabela_classificacao, tabela_regressao, configuracao
):
    tipos = inferir_tipos(tabela_classificacao, configuracao)
    informacao = calcular_informacao_mutua(
        tabela_classificacao, tipos, "alvo", Tarefa.CLASSIFICACAO_BINARIA, configuracao
    )
    assert informacao["x_forte"] > informacao["x_ruido"]
    assert informacao["cat_forte"] > informacao["cat_ruido"]
    assert "id_cliente" not in informacao

    tipos = inferir_tipos(tabela_regressao, configuracao)
    informacao = calcular_informacao_mutua(
        tabela_regressao, tipos, "alvo", Tarefa.REGRESSAO, configuracao
    )
    assert informacao["x_linear"] > informacao["x_ruido"]


def test_informacao_mutua_entra_no_ranking_quando_informada(tabela_classificacao, configuracao):
    tipos = inferir_tipos(tabela_classificacao, configuracao)
    informacao = calcular_informacao_mutua(
        tabela_classificacao, tipos, "alvo", Tarefa.CLASSIFICACAO_BINARIA, configuracao
    )
    resultado = ranquear_variaveis(
        tabela_classificacao,
        tipos,
        "alvo",
        Tarefa.CLASSIFICACAO_BINARIA,
        configuracao,
        informacao_mutua=informacao,
    )
    assert all(e["informacao_mutua"] is not None for e in resultado["ranking"])


def test_informacao_mutua_com_poucas_linhas_devolve_vazio(configuracao):
    tabela = pd.DataFrame({"alvo": [0, 1] * 3, "x": range(6)})
    tipos = inferir_tipos(tabela, configuracao)
    resultado = calcular_informacao_mutua(
        tabela, tipos, "alvo", Tarefa.CLASSIFICACAO_BINARIA, configuracao
    )
    assert resultado == {}


def test_divisao_temporal_quando_ha_serie_regular(gerador, configuracao):
    tabela = pd.DataFrame(
        {"dia": pd.date_range("2024-01-01", periods=120), "alvo": gerador.integers(0, 2, 120)}
    )
    divisao = sugerir_divisao(
        tabela, inferir_tipos(tabela, configuracao), "alvo", Tarefa.CLASSIFICACAO_BINARIA
    )
    assert divisao == {"estrategia": "temporal", "coluna": "dia", "motivo": "serie_temporal"}


def test_divisao_por_grupo_quando_ha_entidade_repetida(gerador, configuracao):
    tabela = pd.DataFrame(
        {
            "id_paciente": np.repeat(range(100), 4),
            "alvo": gerador.integers(0, 2, 400),
            "x": gerador.normal(size=400),
        }
    )
    divisao = sugerir_divisao(
        tabela, inferir_tipos(tabela, configuracao), "alvo", Tarefa.CLASSIFICACAO_BINARIA
    )
    assert divisao["estrategia"] == "grupo" and divisao["coluna"] == "id_paciente"


def test_divisao_estratificada_para_classificacao(tabela_classificacao, configuracao):
    tabela = tabela_classificacao.drop(columns="id_cliente")
    divisao = sugerir_divisao(
        tabela, inferir_tipos(tabela, configuracao), "alvo", Tarefa.CLASSIFICACAO_BINARIA
    )
    assert divisao["estrategia"] == "estratificada" and divisao["coluna"] == "alvo"


def test_divisao_nao_estratifica_classe_com_um_exemplo(gerador, configuracao):
    tabela = pd.DataFrame({"alvo": ["a"] * 99 + ["b"], "x": gerador.normal(size=100)})
    divisao = sugerir_divisao(
        tabela, inferir_tipos(tabela, configuracao), "alvo", Tarefa.CLASSIFICACAO_BINARIA
    )
    assert divisao["estrategia"] == "aleatoria"
    assert divisao["motivo"] == "classe_com_um_exemplo"


def test_divisao_de_regressao_simetrica_e_aleatoria_e_assimetrica_vai_por_faixas(
    tabela_regressao, gerador, configuracao
):
    divisao = sugerir_divisao(
        tabela_regressao, inferir_tipos(tabela_regressao, configuracao), "alvo", Tarefa.REGRESSAO
    )
    assert divisao["estrategia"] == "aleatoria"

    assimetrica = pd.DataFrame(
        {"alvo": gerador.lognormal(0, 1.5, 500), "x": gerador.normal(size=500)}
    )
    divisao = sugerir_divisao(
        assimetrica, inferir_tipos(assimetrica, configuracao), "alvo", Tarefa.REGRESSAO
    )
    assert divisao["estrategia"] == "estratificada_em_faixas"


def test_alvo_de_regressao_traz_transformacao_sugerida(gerador, configuracao):
    serie = pd.Series(gerador.lognormal(1, 0.8, 500))
    resultado = analisar_alvo_regressao(serie, "preco", configuracao)
    assert resultado["transformacao"]["transformacao"] == "log"
    assert "alvo.regressao.transformacao.log" in {a.chave for a in resultado["achados"]}


@pytest.mark.parametrize("idioma", ["pt-BR", "en"])
def test_achados_do_alvo_tem_traducao_nos_dois_idiomas(
    idioma, tabela_classificacao, tabela_regressao, gerador, configuracao
):
    tradutor = Tradutor(idioma)
    achados = []
    for proporcao in ((50, 50), (950, 50), (500, 4)):
        serie = pd.Series(["a"] * proporcao[0] + ["b"] * proporcao[1])
        achados += analisar_classes(serie, "alvo")["achados"]
    for tabela, tarefa in (
        (tabela_classificacao, Tarefa.CLASSIFICACAO_BINARIA),
        (tabela_regressao, Tarefa.REGRESSAO),
    ):
        tipos = inferir_tipos(tabela, configuracao)
        ranking = ranquear_variaveis(tabela, tipos, "alvo", tarefa, configuracao)
        achados += gerar_achados_ranking("alvo", ranking, configuracao)
        achados.append(gerar_achado_divisao("alvo", sugerir_divisao(tabela, tipos, "alvo", tarefa)))
    resultado_regressao = analisar_alvo_regressao(
        pd.Series(gerador.lognormal(size=300)), "preco", configuracao
    )
    achados += resultado_regressao["achados"]

    chaves = {achado.chave for achado in achados}
    assert {
        "alvo.classes.balanceado",
        "alvo.classes.severo",
        "alvo.recomendacao.poucos_exemplos",
        "alvo.ranking.topo",
        "alvo.correlacao.significativa",
        "alvo.correlacao.escolha_pearson",
        "alvo.divisao.estratificada",
        "alvo.divisao.aleatoria",
    } <= chaves
    for achado in achados:
        assert tradutor.t(achado.chave, **achado.parametros)


def test_ranking_sem_features_significativas_gera_achado_proprio(gerador, configuracao):
    tabela = pd.DataFrame(
        {
            "alvo": gerador.integers(0, 2, 300),
            "r1": gerador.normal(size=300),
            "r2": gerador.normal(size=300),
        }
    )
    ranking = ranquear_variaveis(
        tabela,
        inferir_tipos(tabela, configuracao),
        "alvo",
        Tarefa.CLASSIFICACAO_BINARIA,
        configuracao,
    )
    chaves = {a.chave for a in gerar_achados_ranking("alvo", ranking, configuracao)}
    assert "alvo.ranking.nenhuma_significativa" in chaves
