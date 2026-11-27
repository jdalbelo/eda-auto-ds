import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.stats.contingency import association

from eda_auto_ds.estatistica import (
    correlacao_biserial_ranks,
    corrigir_p_valores,
    cramer_v_corrigido,
)


def test_cramer_v_de_variaveis_independentes_fica_perto_de_zero():
    gerador = np.random.default_rng(1)
    tabela = pd.crosstab(gerador.choice(list("abc"), 2000), gerador.choice(list("xyz"), 2000))
    assert cramer_v_corrigido(tabela) < 0.05


def test_cramer_v_de_associacao_perfeita_fica_perto_de_um():
    tabela = np.array([[200, 0], [0, 200]])
    assert cramer_v_corrigido(tabela) > 0.99


def test_cramer_v_segue_a_formula_de_bergsma():
    observado = np.array([[30, 10, 5], [10, 25, 20]])
    total = observado.sum()
    qui_quadrado = stats.chi2_contingency(observado, correction=False)[0]
    fi2 = max(0, qui_quadrado / total - (1 * 2) / (total - 1))
    linhas = 2 - 1**2 / (total - 1)
    colunas = 3 - 2**2 / (total - 1)
    esperado = np.sqrt(fi2 / min(linhas - 1, colunas - 1))
    assert cramer_v_corrigido(observado) == pytest.approx(esperado)


def test_cramer_v_corrigido_nunca_passa_do_sem_correcao_e_converge_com_n_grande():
    observado = np.array([[30, 10, 5], [10, 25, 20], [8, 9, 30]])
    sem_correcao = association(observado, method="cramer")
    assert cramer_v_corrigido(observado) < sem_correcao
    assert cramer_v_corrigido(observado * 1000) == pytest.approx(sem_correcao, abs=1e-3)


def test_cramer_v_de_tabela_degenerada_e_zero():
    assert cramer_v_corrigido(np.array([[10, 20]])) == 0.0
    assert cramer_v_corrigido(np.array([[10, 0], [20, 0]])) == 0.0


def test_biserial_de_ranks_tem_sinal_e_extremos_corretos():
    maiores = np.arange(10, 20)
    menores = np.arange(0, 10)
    u_maiores = stats.mannwhitneyu(maiores, menores).statistic
    u_menores = stats.mannwhitneyu(menores, maiores).statistic
    assert correlacao_biserial_ranks(u_maiores, 10, 10) == pytest.approx(1.0)
    assert correlacao_biserial_ranks(u_menores, 10, 10) == pytest.approx(-1.0)


def test_biserial_de_ranks_e_zero_para_grupos_iguais():
    grupo = np.arange(10)
    u = stats.mannwhitneyu(grupo, grupo).statistic
    assert correlacao_biserial_ranks(u, 10, 10) == pytest.approx(0.0)


def test_correcao_bonferroni_multiplica_pelo_numero_de_testes():
    ajustados, rejeitados = corrigir_p_valores([0.01, 0.04, 0.2], "bonferroni", 0.05)
    assert list(ajustados) == pytest.approx([0.03, 0.12, 0.6])
    assert list(rejeitados) == [True, False, False]


def test_correcao_benjamini_hochberg_confere_com_calculo_manual():
    p_valores = [0.001, 0.008, 0.039, 0.041, 0.2]
    ajustados, _ = corrigir_p_valores(p_valores, "fdr_bh", 0.05)
    esperado = [0.005, 0.02, 0.0512, 0.0512, 0.2]
    assert list(ajustados) == pytest.approx(esperado, abs=1e-3)


def test_correcao_sem_p_valores_devolve_vazio():
    ajustados, rejeitados = corrigir_p_valores([])
    assert len(ajustados) == 0 and len(rejeitados) == 0
