import importlib.util
from pathlib import Path

import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.pipeline import executar_analise

PASTA_EXEMPLOS = Path(__file__).parent.parent / "exemplos"
ORDEM_ESCOLARIDADE = ["fundamental", "medio", "superior", "pos"]
MODELOS = {
    "linear": lambda: LogisticRegression(max_iter=1000),
    "arvore": lambda: RandomForestClassifier(n_estimators=20, random_state=0),
    "rede_neural": lambda: LogisticRegression(max_iter=1000),
}


def _gerar_clientes() -> pd.DataFrame:
    especificacao = importlib.util.spec_from_file_location(
        "gerar_dados_sinteticos", PASTA_EXEMPLOS / "gerar_dados_sinteticos.py"
    )
    modulo = importlib.util.module_from_spec(especificacao)
    especificacao.loader.exec_module(modulo)
    return modulo.gerar_clientes()


def _tabela_iris() -> pd.DataFrame:
    iris = load_iris(as_frame=True)
    tabela = iris.frame.drop(columns="target")
    tabela["especie"] = iris.target_names[iris.target]
    return tabela


def _ajustar_codigo_gerado(tabela: pd.DataFrame, alvo: str, familia: str, **opcoes):
    configuracao = Configuracao(familia_modelo=familia, **opcoes)
    resultado = executar_analise(tabela, alvo, configuracao=configuracao)
    espaco: dict = {}
    exec(compile(resultado.codigo_preprocessamento, "sugestao_preprocessamento.py", "exec"), espaco)
    pipeline = espaco["construir_pipeline"](MODELOS[familia]())
    atributos = tabela.drop(columns=alvo)
    treino_x, teste_x, treino_y, teste_y = train_test_split(
        atributos, tabela[alvo], test_size=0.3, random_state=0, stratify=tabela[alvo]
    )
    pipeline.fit(treino_x, treino_y)
    return pipeline, teste_x, teste_y


@pytest.mark.parametrize("familia", ["linear", "arvore"])
def test_codigo_gerado_roda_no_dataset_iris(familia):
    pipeline, teste_x, teste_y = _ajustar_codigo_gerado(_tabela_iris(), "especie", familia)
    assert pipeline.score(teste_x, teste_y) > 0.8


@pytest.mark.parametrize("familia", ["linear", "arvore", "rede_neural"])
def test_codigo_gerado_roda_no_dataset_sintetico(familia):
    pipeline, teste_x, _ = _ajustar_codigo_gerado(
        _gerar_clientes(),
        "cancelou",
        familia,
        ordens_ordinais={"escolaridade": ORDEM_ESCOLARIDADE},
    )
    assert len(pipeline.predict(teste_x)) == len(teste_x)
