import ast
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from eda_auto_ds.ausentes import avaliar_mecanismo_ausencia
from eda_auto_ds.codificacao import recomendar_codificacao
from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.imputacao import recomendar_imputacao
from eda_auto_ds.preprocessamento import (
    NOME_ARQUIVO,
    gerar_codigo_preprocessamento,
    salvar_sugestao,
)
from eda_auto_ds.tipos import Tarefa, TipoVariavel, inferir_tipos, obter_ordens
from eda_auto_ds.univariada import analisar_numerica

VOCABULARIO = [f"palavra{i}" for i in range(300)]


@pytest.fixture
def tabela_completa():
    gerador = np.random.default_rng(5)
    linhas = 500
    sinal = gerador.normal(size=linhas)
    tabela = pd.DataFrame(
        {
            "id_cliente": range(linhas),
            "alvo": (sinal + gerador.normal(size=linhas) > 0).astype(int),
            "idade": gerador.normal(40, 10, linhas),
            "renda": gerador.lognormal(8, 1, linhas),
            "sinal": sinal,
            "sexo": gerador.choice(["masculino", "feminino"], linhas),
            "nivel": gerador.choice(["baixo", "medio", "alto"], linhas),
            "cor": gerador.choice(["azul", "verde", "rosa", "preto"], linhas),
            "cidade": gerador.choice([f"cidade_{i}" for i in range(30)], linhas),
            "constante": "x",
            "data": pd.date_range("2023-01-01", periods=linhas),
            "comentario": [" ".join(gerador.choice(VOCABULARIO, 8)) for _ in range(linhas)],
        }
    )
    tabela.loc[tabela.index[:40], "idade"] = np.nan
    tabela.loc[tabela.index[10:70], "cor"] = None
    tabela.loc[tabela.index[:15], "comentario"] = None
    tabela.loc[tabela.index[20:30], "data"] = pd.NaT
    return tabela


def gerar(tabela, tarefa, familia="auto", idioma="pt-BR", coluna_alvo="alvo"):
    configuracao = Configuracao(familia_modelo=familia, idioma=idioma)
    tipos = inferir_tipos(tabela, configuracao)
    analises = {
        coluna: analisar_numerica(tabela[coluna], coluna, configuracao)
        for coluna, tipo in tipos.items()
        if tipo == TipoVariavel.NUMERICA_CONTINUA and coluna != coluna_alvo
    }
    mecanismo = avaliar_mecanismo_ausencia(tabela, tipos, configuracao, coluna_alvo)
    codificacoes = recomendar_codificacao(
        tabela,
        tipos,
        configuracao,
        coluna_alvo,
        tarefa,
        obter_ordens(tabela, tipos, configuracao),
    )
    imputacoes = recomendar_imputacao(tabela, tipos, configuracao, mecanismo, analises, coluna_alvo)
    return gerar_codigo_preprocessamento(
        codificacoes, imputacoes, tipos, configuracao, coluna_alvo, analises
    )


def executar(codigo):
    espaco = {}
    exec(compile(codigo, NOME_ARQUIVO, "exec"), espaco)
    return espaco


def dados_novos(tabela):
    novos = tabela.drop(columns="alvo").head(25).copy()
    novos["cor"] = "cor_nunca_vista"
    novos["cidade"] = "cidade_nunca_vista"
    novos["nivel"] = "nivel_nunca_visto"
    novos.loc[novos.index[:5], "idade"] = np.nan
    return novos


@pytest.mark.parametrize("familia", ["linear", "arvore", "rede_neural", "auto"])
def test_script_gerado_ajusta_e_prediz_com_dados_novos(tabela_completa, familia):
    codigo = gerar(tabela_completa, Tarefa.CLASSIFICACAO_BINARIA, familia)
    codificador_de_cidade = "OrdinalEncoder(" if familia == "arvore" else "TargetEncoder("
    for trecho in ("TfidfVectorizer(", "extrair_componentes_datetime", codificador_de_cidade):
        assert trecho in codigo
    espaco = executar(codigo)
    modelo = LogisticRegression(max_iter=1000)
    if familia == "arvore":
        modelo = RandomForestClassifier(n_estimators=20, random_state=0)
    pipeline = espaco["construir_pipeline"](modelo)
    entradas = tabela_completa.drop(columns="alvo")
    pipeline.fit(entradas, tabela_completa["alvo"])
    assert pipeline.score(entradas, tabela_completa["alvo"]) > 0.7
    assert len(pipeline.predict(dados_novos(tabela_completa))) == 25
    assert espaco["COLUNAS_DESCARTADAS"] == ["id_cliente", "constante"]
    assert espaco["COLUNA_ALVO"] == "alvo"


def test_script_nao_tem_importacao_sobrando_nem_nome_indefinido(tabela_completa, tmp_path):
    ruff = shutil.which("ruff")
    if ruff is None:
        pytest.skip("ruff não está instalado")
    for familia in ("linear", "arvore"):
        codigo = gerar(tabela_completa, Tarefa.CLASSIFICACAO_BINARIA, familia)
        arquivo = salvar_sugestao(codigo, tmp_path / familia)
        resultado = subprocess.run(
            [ruff, "check", "--isolated", "--select", "F,E9,I", "--no-cache", str(arquivo)],
            capture_output=True,
            text=True,
        )
        assert resultado.returncode == 0, resultado.stdout


def test_regressao_com_familia_de_arvore_nao_escala_nem_transforma(tabela_completa):
    tabela = tabela_completa.drop(columns="alvo").assign(alvo=lambda t: t["sinal"] * 2)
    codigo = gerar(tabela, Tarefa.REGRESSAO, "arvore")
    assert "StandardScaler" not in codigo and "np.log" not in codigo
    pipeline = executar(codigo)["construir_pipeline"](
        RandomForestRegressor(n_estimators=10, random_state=0)
    )
    pipeline.fit(tabela.drop(columns="alvo"), tabela["alvo"])
    assert pipeline.predict(dados_novos(tabela)).shape == (25,)


def test_regressao_linear_aplica_transformacao_na_coluna_assimetrica(tabela_completa):
    tabela = tabela_completa.drop(columns="alvo").assign(alvo=lambda t: t["sinal"] * 2)
    codigo = gerar(tabela, Tarefa.REGRESSAO, "linear")
    assert "FunctionTransformer(np.log" in codigo or "PowerTransformer" in codigo
    pipeline = executar(codigo)["construir_pipeline"](Ridge())
    pipeline.fit(tabela.drop(columns="alvo"), tabela["alvo"])
    assert np.isfinite(pipeline.predict(dados_novos(tabela))).all()


def test_multiclasse_com_target_encoder_ajusta_com_o_alvo(tabela_completa):
    gerador = np.random.default_rng(1)
    tabela = tabela_completa.assign(alvo=gerador.choice(["a", "b", "c"], len(tabela_completa)))
    codigo = gerar(tabela, Tarefa.MULTICLASSE, "linear")
    assert "TargetEncoder(" in codigo
    preprocessador = executar(codigo)["construir_preprocessador"]()
    saida = preprocessador.fit_transform(tabela.drop(columns="alvo"), tabela["alvo"])
    assert saida.shape[0] == len(tabela)


def test_sem_alvo_o_preprocessador_funciona_sem_target_encoder(tabela_completa):
    tabela = tabela_completa.drop(columns="alvo")
    codigo = gerar(tabela, Tarefa.SEM_ALVO, "linear", coluna_alvo=None)
    assert "TargetEncoder" not in codigo
    saida = executar(codigo)["construir_preprocessador"]().fit_transform(tabela)
    densa = saida.toarray() if hasattr(saida, "toarray") else np.asarray(saida)
    assert np.isfinite(densa).all()


@pytest.fixture
def tabela_mar():
    gerador = np.random.default_rng(21)
    linhas = 1200
    base = gerador.normal(size=linhas)
    dependente = gerador.normal(size=linhas) + 2 * base
    dependente[base > 0.8] = np.nan
    return pd.DataFrame(
        {
            "alvo": gerador.integers(0, 2, linhas),
            "base": base,
            "dependente": dependente,
            "extra": gerador.normal(size=linhas),
            "categoria": gerador.choice(["x", "y", "z"], linhas),
        }
    )


@pytest.mark.parametrize("familia", ["linear", "arvore"])
def test_imputacao_multivariada_vira_um_bloco_numerico_conjunto(tabela_mar, familia):
    codigo = gerar(tabela_mar, Tarefa.CLASSIFICACAO_BINARIA, familia)
    assert "KNNImputer(" in codigo
    assert codigo.count('"numericas"') == 1
    pipeline = executar(codigo)["construir_pipeline"](
        RandomForestClassifier(n_estimators=10, random_state=0)
    )
    entradas = tabela_mar.drop(columns="alvo")
    pipeline.fit(entradas, tabela_mar["alvo"])
    assert pipeline.predict(entradas.head(10)).shape == (10,)


def test_imputacao_iterativa_traz_a_importacao_experimental(tabela_mar):
    grande = pd.concat([tabela_mar] * 3, ignore_index=True)
    codigo = gerar(grande, Tarefa.CLASSIFICACAO_BINARIA, "linear")
    assert "IterativeImputer(" in codigo
    assert "enable_iterative_imputer" in codigo
    pipeline = executar(codigo)["construir_pipeline"](LogisticRegression(max_iter=500))
    pipeline.fit(grande.drop(columns="alvo"), grande["alvo"])


@pytest.mark.parametrize("idioma", ["pt-BR", "en"])
def test_cabecalho_e_docstrings_seguem_o_idioma(tabela_completa, idioma):
    codigo = gerar(tabela_completa, Tarefa.CLASSIFICACAO_BINARIA, "linear", idioma)
    docstring = ast.get_docstring(ast.parse(codigo))
    esperado = "Pré-processamento sugerido" if idioma == "pt-BR" else "Preprocessing suggested"
    assert docstring.startswith(esperado)


def test_coluna_com_aspas_e_acento_vira_literal_valido():
    gerador = np.random.default_rng(8)
    tabela = pd.DataFrame(
        {
            'preço "médio"': gerador.normal(size=200),
            "alvo": gerador.integers(0, 2, 200),
            "região": gerador.choice(["norte", "sul", "leste"], 200),
        }
    )
    codigo = gerar(tabela, Tarefa.CLASSIFICACAO_BINARIA, "linear")
    pipeline = executar(codigo)["construir_pipeline"](LogisticRegression())
    pipeline.fit(tabela.drop(columns="alvo"), tabela["alvo"])


def test_salvar_sugestao_cria_a_pasta_e_o_arquivo(tabela_completa, tmp_path):
    codigo = gerar(tabela_completa, Tarefa.CLASSIFICACAO_BINARIA)
    caminho = salvar_sugestao(codigo, tmp_path / "saida" / "relatorios")
    assert caminho.name == NOME_ARQUIVO
    assert caminho.read_text(encoding="utf-8") == codigo
