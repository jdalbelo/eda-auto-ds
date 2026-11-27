import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors

from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.idiomas import Tradutor
from eda_auto_ds.univariada import (
    _anderson_darling,
    _recomendar_tratamento_outliers,
    analisar_categorica,
    analisar_numerica,
    descrever_numerica,
    detectar_outliers,
    recomendar_escala,
    recomendar_transformacao,
    testar_normalidade,
)


@pytest.fixture
def configuracao():
    return Configuracao()


@pytest.fixture
def gerador():
    return np.random.default_rng(2024)


def test_descricao_confere_com_scipy(gerador):
    serie = pd.Series(gerador.gamma(2.0, 3.0, size=500))
    descricao = descrever_numerica(serie)
    assert descricao["media"] == pytest.approx(serie.mean())
    assert descricao["mediana"] == pytest.approx(np.median(serie))
    assert descricao["assimetria"] == pytest.approx(stats.skew(serie, bias=False))
    assert descricao["curtose"] == pytest.approx(stats.kurtosis(serie, bias=False))
    assert descricao["iqr"] == pytest.approx(stats.iqr(serie))
    assert descricao["coeficiente_variacao"] == pytest.approx(serie.std() / serie.mean())


def test_descricao_conta_zeros_e_negativos():
    descricao = descrever_numerica(pd.Series([-2, -1, 0, 0, 1, 2, 3, np.nan]))
    assert descricao["n"] == 7
    assert descricao["zeros"] == 2
    assert descricao["negativos"] == 2


def test_normalidade_aceita_amostra_normal_e_confere_com_scipy(gerador):
    amostra = gerador.normal(10, 2, size=300)
    resultado = testar_normalidade(amostra)
    assert resultado["teste_principal"] == "shapiro_wilk"
    assert resultado["normal"]
    assert resultado["testes"]["shapiro_wilk"]["p_valor"] == pytest.approx(
        stats.shapiro(amostra).pvalue
    )
    assert resultado["testes"]["dagostino_pearson"]["p_valor"] == pytest.approx(
        stats.normaltest(amostra).pvalue
    )
    assert resultado["testes"]["lilliefors"]["p_valor"] == pytest.approx(lilliefors(amostra)[1])


def test_normalidade_detecta_distribuicao_assimetrica(gerador):
    resultado = testar_normalidade(gerador.lognormal(0, 1, size=300))
    assert not resultado["normal"]
    assert all(teste["rejeita_normalidade"] for teste in resultado["testes"].values())


def test_normalidade_em_amostra_grande_troca_o_teste_principal(gerador):
    resultado = testar_normalidade(gerador.normal(size=6000))
    assert resultado["teste_principal"] == "dagostino_pearson"
    assert "shapiro_wilk" not in resultado["testes"]
    assert resultado["amostra_grande"]


def test_normalidade_sinaliza_amostra_pequena(gerador):
    resultado = testar_normalidade(gerador.normal(size=12))
    assert resultado["amostra_pequena"]


@pytest.mark.parametrize("valores", [[1.0, 2.0], [5.0] * 20, []])
def test_normalidade_nao_se_aplica_a_amostra_minuscula_ou_constante(valores):
    assert testar_normalidade(valores)["aplicavel"] is False


def test_anderson_darling_proprio_confere_com_a_estatistica_do_scipy(gerador):
    amostra = gerador.normal(size=150)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        esperada = stats.anderson(amostra, dist="norm").statistic
    estatistica, p_valor = _anderson_darling(amostra)
    assert estatistica == pytest.approx(esperada)
    assert p_valor > 0.05


def test_anderson_darling_rejeita_distribuicao_exponencial(gerador):
    _, p_valor = _anderson_darling(gerador.exponential(size=200))
    assert p_valor < 0.001


def test_anderson_darling_com_estatistica_enorme_nao_estoura(gerador):
    estatistica, p_valor = _anderson_darling(gerador.lognormal(size=20000))
    assert estatistica > 100
    assert p_valor == 0.0


def test_anderson_darling_p_valor_cai_quando_a_estatistica_cresce(gerador):
    normal = _anderson_darling(gerador.normal(size=200))
    uniforme = _anderson_darling(gerador.uniform(size=200))
    assert uniforme[0] > normal[0]
    assert uniforme[1] < normal[1]


def test_outliers_confere_limites_do_iqr(gerador, configuracao):
    serie = pd.Series(gerador.normal(size=1000))
    resultado = detectar_outliers(serie, configuracao)
    q1, q3 = np.percentile(serie, [25, 75])
    assert resultado["iqr"]["limite_superior"] == pytest.approx(q3 + 1.5 * (q3 - q1))
    fora = ((serie < q1 - 1.5 * (q3 - q1)) | (serie > q3 + 1.5 * (q3 - q1))).sum()
    assert resultado["iqr"]["quantidade"] == fora


def test_outliers_extremos_simetricos_recomendam_remover(gerador, configuracao):
    valores = np.append(gerador.normal(size=2000), [40.0, -40.0])
    resultado = detectar_outliers(pd.Series(valores), configuracao)
    assert resultado["extremos"] >= 2
    assert resultado["recomendacao"] == "remover"


def test_outliers_em_distribuicao_assimetrica_recomendam_transformar(gerador, configuracao):
    resultado = detectar_outliers(pd.Series(gerador.lognormal(0, 1.2, size=800)), configuracao)
    assert resultado["recomendacao"] == "transformar"


def test_outliers_de_serie_sem_dispersao_marcam_mad_zero(configuracao):
    serie = pd.Series([1.0] * 50 + [2.0])
    assert detectar_outliers(serie, configuracao)["mad"]["mad_zero"]


def test_isolation_forest_so_roda_quando_habilitado(gerador):
    serie = pd.Series(np.append(gerador.normal(size=300), [25.0, 30.0]))
    assert detectar_outliers(serie, Configuracao())["isolation_forest"] is None
    resultado = detectar_outliers(serie, Configuracao(usar_isolation_forest=True))
    assert resultado["isolation_forest"]["quantidade"] >= 2


@pytest.mark.parametrize(
    ("quantidade", "proporcao", "extremos", "assimetria", "esperada"),
    [
        (0, 0.0, 0, 0.1, "nenhum"),
        (5, 0.02, 0, 2.5, "transformar"),
        (3, 0.005, 2, 0.2, "remover"),
        (20, 0.03, 0, 0.3, "winsorizar"),
        (80, 0.12, 5, 0.4, "manter"),
    ],
)
def test_recomendacao_de_outliers_por_tabela_de_casos(
    quantidade, proporcao, extremos, assimetria, esperada
):
    outliers = {"iqr": {"quantidade": quantidade, "proporcao": proporcao}, "extremos": extremos}
    assert _recomendar_tratamento_outliers(outliers, assimetria) == esperada


def test_transformacao_de_lognormal_prefere_o_log_simples(gerador):
    serie = pd.Series(gerador.lognormal(1, 0.8, size=500))
    transformacao = recomendar_transformacao(serie, testar_normalidade(serie))
    assert transformacao["transformacao"] == "log"
    assert abs(transformacao["assimetria_depois"]) < abs(transformacao["assimetria_antes"])


def test_transformacao_de_amostra_normal_e_nenhuma(gerador):
    serie = pd.Series(gerador.normal(50, 5, size=400))
    assert recomendar_transformacao(serie, testar_normalidade(serie))["transformacao"] == "nenhuma"


def test_transformacao_com_zeros_nao_usa_log_puro(gerador):
    serie = pd.Series(np.round(gerador.exponential(3, size=500)))
    assert (serie == 0).any()
    transformacao = recomendar_transformacao(serie, testar_normalidade(serie))
    assert transformacao["transformacao"] in ("log1p", "raiz_quadrada", "yeo_johnson")


def test_transformacao_com_negativos_e_assimetria_usa_yeo_johnson(gerador):
    serie = pd.Series(gerador.lognormal(0, 1, size=500) - 3)
    assert serie.min() < 0
    transformacao = recomendar_transformacao(serie, testar_normalidade(serie))
    assert transformacao["transformacao"] == "yeo_johnson"


def test_escala_depende_de_outliers_assimetria_e_normalidade():
    sem_outliers = {"iqr": {"proporcao": 0.0}}
    com_outliers = {"iqr": {"proporcao": 0.05}}
    simetrica = {"assimetria": 0.1}
    assert (
        recomendar_escala(simetrica, {"normal": True}, sem_outliers)["escala"] == "StandardScaler"
    )
    assert recomendar_escala(simetrica, {"normal": False}, sem_outliers)["escala"] == "MinMaxScaler"
    assert recomendar_escala(simetrica, {"normal": True}, com_outliers)["escala"] == "RobustScaler"
    assert (
        recomendar_escala({"assimetria": 2.0}, {"normal": True}, sem_outliers)["escala"]
        == "RobustScaler"
    )


def test_categorica_uniforme_tem_entropia_maxima(configuracao):
    serie = pd.Series(list("abcd") * 50)
    resultado = analisar_categorica(serie, "letra", configuracao)
    assert resultado["entropia"] == pytest.approx(2.0)
    assert resultado["entropia_normalizada"] == pytest.approx(1.0)
    assert resultado["categorias"] == 4
    assert not resultado["sugerir_agrupamento"]


def test_categorica_identifica_dominante_e_raras(configuracao):
    serie = pd.Series(["A"] * 940 + ["B"] * 50 + ["C"] * 5 + ["D"] * 3 + ["E"] * 2)
    resultado = analisar_categorica(serie, "grupo", configuracao)
    assert resultado["dominante"]["categoria"] == "A"
    assert resultado["dominante"]["proporcao"] == pytest.approx(0.94)
    assert set(resultado["raras"]) == {"C", "D", "E"}
    assert resultado["sugerir_agrupamento"]
    assert resultado["proporcao_linhas_raras"] == pytest.approx(0.01)


def test_categorica_com_uma_unica_rara_nao_sugere_agrupar(configuracao):
    serie = pd.Series(["A"] * 600 + ["B"] * 395 + ["C"] * 5)
    assert not analisar_categorica(serie, "g", configuracao)["sugerir_agrupamento"]


@pytest.mark.parametrize("idioma", ["pt-BR", "en"])
def test_todos_os_achados_univariados_tem_traducao_nos_dois_idiomas(idioma, gerador, configuracao):
    tradutor = Tradutor(idioma)
    series = {
        "normal": gerador.normal(size=40),
        "assimetrica": gerador.lognormal(size=6000),
        "com_zeros": np.round(gerador.exponential(2, size=300)),
        "negativa": gerador.lognormal(size=300) - 3,
        "extremos": np.append(gerador.normal(size=2000), [40.0, -40.0]),
        "pequena": gerador.normal(size=10),
    }
    achados = []
    for nome, valores in series.items():
        achados += analisar_numerica(pd.Series(valores), nome, configuracao)["achados"]
    categorica = pd.Series(["A"] * 940 + ["B"] * 50 + ["C"] * 5 + ["D"] * 3 + ["E"] * 2)
    achados += analisar_categorica(categorica, "grupo", configuracao)["achados"]

    for achado in achados:
        assert tradutor.t(achado.chave, **achado.parametros)
