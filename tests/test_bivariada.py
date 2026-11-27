import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LinearRegression

from eda_auto_ds.bivariada import (
    associar_categoricas,
    calcular_multicolinearidade,
    comparar_grupos,
    comparar_numericas_por_categoricas,
    correlacionar_numericas,
    gerar_achados_bivariada,
    testar_associacao_categorica,
)
from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.idiomas import Tradutor


@pytest.fixture
def configuracao():
    return Configuracao()


@pytest.fixture
def gerador():
    return np.random.default_rng(11)


def _grupos(valores_por_grupo):
    valores = np.concatenate(valores_por_grupo)
    rotulos = np.repeat(
        [f"g{indice}" for indice in range(len(valores_por_grupo))],
        [len(vetor) for vetor in valores_por_grupo],
    )
    return pd.Series(valores), pd.Series(rotulos)


def _welch_anova_manual(amostras):
    k = len(amostras)
    n = np.array([len(a) for a in amostras])
    medias = np.array([a.mean() for a in amostras])
    variancias = np.array([a.var(ddof=1) for a in amostras])
    pesos = n / variancias
    media_ponderada = (pesos * medias).sum() / pesos.sum()
    termo = ((1 - pesos / pesos.sum()) ** 2 / (n - 1)).sum()
    estatistica = ((pesos * (medias - media_ponderada) ** 2).sum() / (k - 1)) / (
        1 + 2 * (k - 2) / (k**2 - 1) * termo
    )
    return stats.f.sf(estatistica, k - 1, (k**2 - 1) / (3 * termo))


def test_correlacao_confere_com_scipy_nos_tres_metodos(gerador, configuracao):
    x = gerador.normal(size=200)
    tabela = pd.DataFrame(
        {"x": x, "y": 0.7 * x + gerador.normal(size=200), "z": gerador.normal(size=200)}
    )
    resultado = correlacionar_numericas(tabela, ["x", "y", "z"], configuracao)
    par = next(p for p in resultado["pares"] if (p["coluna_a"], p["coluna_b"]) == ("x", "y"))
    assert par["pearson"]["coeficiente"] == pytest.approx(
        stats.pearsonr(tabela["x"], tabela["y"])[0]
    )
    assert par["spearman"]["p_valor"] == pytest.approx(stats.spearmanr(tabela["x"], tabela["y"])[1])
    assert par["kendall"]["coeficiente"] == pytest.approx(
        stats.kendalltau(tabela["x"], tabela["y"])[0]
    )
    assert len(resultado["pares"]) == 3


def test_correlacao_ajusta_p_valores_e_nunca_diminui_o_p(gerador, configuracao):
    tabela = pd.DataFrame(gerador.normal(size=(150, 5)), columns=list("abcde"))
    resultado = correlacionar_numericas(tabela, list("abcde"), configuracao)
    for par in resultado["pares"]:
        for metodo in ("pearson", "spearman", "kendall"):
            assert par[metodo]["p_valor_ajustado"] >= par[metodo]["p_valor"] - 1e-12


def test_correlacao_marca_pares_muito_correlacionados(gerador, configuracao):
    x = gerador.normal(size=300)
    tabela = pd.DataFrame(
        {
            "x": x,
            "quase_x": 2 * x + gerador.normal(scale=0.05, size=300),
            "w": gerador.normal(size=300),
        }
    )
    resultado = correlacionar_numericas(tabela, ["x", "quase_x", "w"], configuracao)
    pares = resultado["pares_muito_correlacionados"]
    assert [(p["coluna_a"], p["coluna_b"]) for p in pares] == [("x", "quase_x")]


def test_matriz_de_correlacao_e_simetrica_com_diagonal_um(gerador, configuracao):
    tabela = pd.DataFrame(gerador.normal(size=(100, 4)), columns=list("abcd"))
    resultado = correlacionar_numericas(tabela, list("abcd"), configuracao)
    matriz = np.array(resultado["matriz_pearson"]["valores"])
    assert np.allclose(matriz, matriz.T)
    assert np.allclose(np.diag(matriz), 1.0)


def test_correlacao_ignora_coluna_constante_e_exige_duas_colunas(configuracao):
    tabela = pd.DataFrame({"a": range(20), "b": [1] * 20, "c": np.arange(20) ** 2})
    resultado = correlacionar_numericas(tabela, ["a", "b", "c"], configuracao)
    assert [(p["coluna_a"], p["coluna_b"]) for p in resultado["pares"]] == [("a", "c")]
    assert correlacionar_numericas(tabela, ["a"], configuracao)["aplicavel"] is False


def test_associacao_categorica_usa_qui_quadrado_e_confere_com_scipy(gerador):
    a = pd.Series(gerador.choice(["x", "y", "z"], 400))
    probabilidade = np.where(a == "x", 0.8, 0.5)
    b = pd.Series(np.where(gerador.random(400) < probabilidade, "s", "n"))
    resultado = testar_associacao_categorica(a, b)
    esperado = stats.chi2_contingency(pd.crosstab(a, b))
    assert resultado["teste"] == "qui_quadrado"
    assert resultado["estatistica"] == pytest.approx(esperado[0])
    assert resultado["p_valor"] == pytest.approx(esperado[1])
    assert resultado["graus_liberdade"] == 2
    assert resultado["significativo"]
    assert 0 < resultado["cramer_v"] < 1


def test_associacao_categorica_2x2_com_esperados_baixos_usa_fisher():
    a = pd.Series(["s"] * 8 + ["n"] * 7)
    b = pd.Series(["x"] * 6 + ["y"] * 2 + ["x"] * 1 + ["y"] * 6)
    resultado = testar_associacao_categorica(a, b)
    esperado = stats.fisher_exact(pd.crosstab(a, b).to_numpy())
    assert resultado["teste"] == "fisher_exato"
    assert resultado["p_valor"] == pytest.approx(esperado[1])


def test_associacao_categorica_2x2_com_esperados_altos_fica_no_qui_quadrado(gerador):
    a = pd.Series(gerador.choice(["s", "n"], 200))
    b = pd.Series(gerador.choice(["x", "y"], 200))
    assert testar_associacao_categorica(a, b)["teste"] == "qui_quadrado"


def test_associacao_categorica_maior_que_2x2_com_esperados_baixos_avisa_sem_fisher():
    a = pd.Series(list("abc") * 6)
    b = pd.Series(list("xyz") * 6)
    resultado = testar_associacao_categorica(a, b)
    assert resultado["teste"] == "qui_quadrado"
    assert resultado["esperadas_baixas"]


def test_associacao_categorica_ignora_nulos_e_rejeita_constante():
    a = pd.Series(["s", "n", None, "s"] * 30)
    b = pd.Series(["x", "x", "x", "x"] * 30)
    assert testar_associacao_categorica(a, b) == {
        "aplicavel": False,
        "motivo": "variavel_constante",
    }


def test_associar_categoricas_ajusta_p_e_filtra_alta_cardinalidade(gerador, configuracao):
    tabela = pd.DataFrame(
        {
            "a": gerador.choice(["x", "y"], 300),
            "b": gerador.choice(["p", "q", "r"], 300),
            "c": gerador.choice(["m", "n"], 300),
            "muitas": [f"c{i}" for i in range(300)],
        }
    )
    resultado = associar_categoricas(tabela, ["a", "b", "c", "muitas"], configuracao)
    assert resultado["colunas"] == ["a", "b", "c"]
    assert len(resultado["pares"]) == 3
    assert all(par["p_valor_ajustado"] >= par["p_valor"] - 1e-12 for par in resultado["pares"])


def test_dois_grupos_normais_homogeneos_usam_t_de_student(gerador, configuracao):
    a, b = gerador.normal(10, 2, 120), gerador.normal(11, 2, 120)
    resultado = comparar_grupos(*_grupos([a, b]), configuracao)
    assert resultado["teste"] == "t_student"
    assert resultado["homogeneidade"]["teste"] == "levene"
    assert resultado["p_valor"] == pytest.approx(stats.ttest_ind(a, b, equal_var=True).pvalue)
    desvio_combinado = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    assert resultado["tamanho_efeito"] == pytest.approx(abs(a.mean() - b.mean()) / desvio_combinado)
    assert resultado["tipo_efeito"] == "d_cohen"
    indicador = np.r_[np.ones(120), np.zeros(120)]
    esperado = stats.pointbiserialr(indicador, np.r_[a, b])[0]
    assert resultado["ponto_biserial"] == pytest.approx(esperado)


def test_dois_grupos_normais_com_variancias_diferentes_usam_welch(gerador, configuracao):
    a, b = gerador.normal(10, 1, 150), gerador.normal(10.5, 4, 150)
    resultado = comparar_grupos(*_grupos([a, b]), configuracao)
    assert resultado["teste"] == "t_welch"
    assert resultado["p_valor"] == pytest.approx(stats.ttest_ind(a, b, equal_var=False).pvalue)


def test_dois_grupos_assimetricos_usam_mann_whitney(gerador, configuracao):
    a, b = gerador.lognormal(0, 1, 150), gerador.lognormal(0.4, 1, 150)
    resultado = comparar_grupos(*_grupos([a, b]), configuracao)
    assert resultado["teste"] == "mann_whitney"
    assert resultado["homogeneidade"]["teste"] == "brown_forsythe"
    assert resultado["p_valor"] == pytest.approx(stats.mannwhitneyu(a, b).pvalue)
    assert resultado["tipo_efeito"] == "rank_biserial"
    assert 0 <= resultado["tamanho_efeito"] <= 1


def test_tres_grupos_normais_homogeneos_usam_anova_e_eta_quadrado(gerador, configuracao):
    amostras = [gerador.normal(media, 2, 100) for media in (10, 11, 12.5)]
    resultado = comparar_grupos(*_grupos(amostras), configuracao)
    assert resultado["teste"] == "anova"
    assert resultado["p_valor"] == pytest.approx(stats.f_oneway(*amostras).pvalue)
    conjunto = np.concatenate(amostras)
    entre = sum(len(a) * (a.mean() - conjunto.mean()) ** 2 for a in amostras)
    total = ((conjunto - conjunto.mean()) ** 2).sum()
    assert resultado["tamanho_efeito"] == pytest.approx(entre / total)
    assert resultado["tipo_efeito"] == "eta_quadrado"


def test_tres_grupos_normais_heterogeneos_usam_welch_anova(gerador, configuracao):
    amostras = [gerador.normal(10, 1, 100), gerador.normal(11, 3, 100), gerador.normal(12, 6, 100)]
    resultado = comparar_grupos(*_grupos(amostras), configuracao)
    assert resultado["teste"] == "welch_anova"
    assert resultado["p_valor"] == pytest.approx(_welch_anova_manual(amostras))


def test_tres_grupos_assimetricos_usam_kruskal(gerador, configuracao):
    amostras = [gerador.lognormal(m, 1, 120) for m in (0, 0.3, 0.8)]
    resultado = comparar_grupos(*_grupos(amostras), configuracao)
    kruskal = stats.kruskal(*amostras)
    assert resultado["teste"] == "kruskal"
    assert resultado["p_valor"] == pytest.approx(kruskal.pvalue)
    assert resultado["tamanho_efeito"] == pytest.approx((kruskal.statistic - 3 + 1) / (360 - 3))


def test_comparacao_descarta_grupos_com_menos_de_tres_observacoes(gerador, configuracao):
    valores = pd.Series(np.r_[gerador.normal(size=50), gerador.normal(size=50), [1.0, 2.0]])
    grupos = pd.Series(["a"] * 50 + ["b"] * 50 + ["c"] * 2)
    assert comparar_grupos(valores, grupos, configuracao)["grupos"] == 2
    so_um = pd.Series(["a"] * 100 + ["b"] * 2)
    assert comparar_grupos(valores, so_um, configuracao) == {
        "aplicavel": False,
        "motivo": "grupos_insuficientes",
    }


def test_comparacao_avisa_amostra_grande_e_pequena(gerador, configuracao):
    grande = comparar_grupos(
        *_grupos([gerador.normal(size=3500), gerador.normal(size=3500)]), configuracao
    )
    pequena = comparar_grupos(
        *_grupos([gerador.normal(size=8), gerador.normal(size=8)]), configuracao
    )
    assert grande["aviso_n"] == "n_grande"
    assert pequena["aviso_n"] == "n_pequeno"


def test_comparar_numericas_por_categoricas_ajusta_p_e_ignora_cardinalidade_alta(
    gerador, configuracao
):
    tabela = pd.DataFrame(
        {
            "n1": gerador.normal(size=300),
            "n2": gerador.normal(size=300),
            "c1": gerador.choice(["a", "b"], 300),
            "c2": gerador.choice(["x", "y", "z"], 300),
            "muitas": [f"k{i}" for i in range(300)],
        }
    )
    resultado = comparar_numericas_por_categoricas(
        tabela, ["n1", "n2"], ["c1", "c2", "muitas"], configuracao
    )
    assert len(resultado["comparacoes"]) == 4
    assert all(
        item["p_valor_ajustado"] >= item["p_valor"] - 1e-12 for item in resultado["comparacoes"]
    )
    assert (
        comparar_numericas_por_categoricas(tabela, [], ["c1"], configuracao)["aplicavel"] is False
    )


def test_vif_confere_com_regressao_auxiliar_e_acusa_colinearidade(gerador, configuracao):
    x1, x2 = gerador.normal(size=400), gerador.normal(size=400)
    tabela = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "soma": x1 + x2 + gerador.normal(scale=0.1, size=400),
            "livre": gerador.normal(size=400),
        }
    )
    resultado = calcular_multicolinearidade(tabela, list(tabela.columns), configuracao)
    outros = tabela.drop(columns="soma")
    r2 = LinearRegression().fit(outros, tabela["soma"]).score(outros, tabela["soma"])
    assert resultado["vif"]["soma"] == pytest.approx(1 / (1 - r2), rel=1e-6)
    assert set(resultado["colunas_vif_alto"]) == {"x1", "x2", "soma"}
    assert resultado["vif"]["livre"] < 1.2
    assert resultado["numero_condicao"] > 10


def test_vif_de_colunas_independentes_e_proximo_de_um(gerador, configuracao):
    tabela = pd.DataFrame(gerador.normal(size=(500, 3)), columns=list("abc"))
    resultado = calcular_multicolinearidade(tabela, list("abc"), configuracao)
    assert all(vif < 1.1 for vif in resultado["vif"].values())
    assert resultado["colunas_vif_alto"] == []


def test_vif_com_colinearidade_perfeita_fica_no_teto(gerador, configuracao):
    x = gerador.normal(size=100)
    tabela = pd.DataFrame({"x": x, "dobro": 2 * x, "outra": gerador.normal(size=100)})
    resultado = calcular_multicolinearidade(tabela, ["x", "dobro", "outra"], configuracao)
    assert resultado["vif"]["x"] >= 1e5
    assert resultado["numero_condicao"] > 1e6


def test_vif_nao_se_aplica_com_poucas_linhas_ou_colunas(gerador, configuracao):
    pequena = pd.DataFrame(gerador.normal(size=(5, 3)), columns=list("abc"))
    resultado = calcular_multicolinearidade(pequena, list("abc"), configuracao)
    assert resultado["motivo"] == "poucas_linhas"
    uma = pd.DataFrame({"a": gerador.normal(size=50)})
    assert calcular_multicolinearidade(uma, ["a"], configuracao)["motivo"] == "poucas_colunas"


@pytest.mark.parametrize("idioma", ["pt-BR", "en"])
def test_achados_bivariados_tem_traducao_nos_dois_idiomas(idioma, gerador, configuracao):
    tradutor = Tradutor(idioma)
    x = gerador.normal(size=400)
    tabela = pd.DataFrame(
        {
            "x": x,
            "quase_x": x + gerador.normal(scale=0.05, size=400),
            "livre": gerador.normal(size=400),
            "c1": np.where(x > 0, "alto", "baixo"),
            "c2": gerador.choice(["a", "b"], 400),
            "c3": gerador.choice(list("pqr"), 400),
            "assimetrica": gerador.lognormal(size=400),
        }
    )
    resultado = {
        "correlacoes": correlacionar_numericas(tabela, ["x", "quase_x", "livre"], configuracao),
        "categoricas": associar_categoricas(tabela, ["c1", "c2", "c3"], configuracao),
        "grupos": comparar_numericas_por_categoricas(
            tabela, ["x", "assimetrica"], ["c1", "c3"], configuracao
        ),
        "multicolinearidade": calcular_multicolinearidade(
            tabela, ["x", "quase_x", "livre"], configuracao
        ),
    }
    pequena_a = pd.Series(["s"] * 8 + ["n"] * 7)
    pequena_b = pd.Series(["x"] * 6 + ["y"] * 2 + ["x"] * 1 + ["y"] * 6)
    resultado["categoricas"]["pares"].append(
        {"coluna_a": "a", "coluna_b": "b", "p_valor_ajustado": 0.04}
        | testar_associacao_categorica(pequena_a, pequena_b)
    )
    achados = gerar_achados_bivariada(resultado, configuracao)
    chaves = {achado.chave for achado in achados}
    assert {
        "bivariada.correlacao_alta",
        "bivariada.categoricas.escolha_fisher",
        "bivariada.vif_alto",
    } <= chaves
    for achado in achados:
        assert tradutor.t(achado.chave, **achado.parametros)
