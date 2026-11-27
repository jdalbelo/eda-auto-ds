"""Preprocessing suggested by eda-auto-ds. Review before using: fit the preprocessor on the training set only."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)

COLUNA_ALVO = "cancelou"
COLUNAS_DESCARTADAS = ["id_cliente", "pais"]
FAMILIA_MODELO = "linear"


def _nomes_das_componentes(coluna: str, ciclico: bool) -> list[str]:
    nomes = [f"{coluna}_ano", f"{coluna}_mes", f"{coluna}_dia_semana"]
    if ciclico:
        nomes += [
            f"{coluna}_mes_seno",
            f"{coluna}_mes_cosseno",
            f"{coluna}_dia_semana_seno",
            f"{coluna}_dia_semana_cosseno",
        ]
    return nomes


def extrair_componentes_datetime(tabela: pd.DataFrame, ciclico: bool = False) -> pd.DataFrame:
    """Extracts year, month and day of week from each date column."""
    componentes = {}
    for coluna in tabela.columns:
        datas = pd.to_datetime(tabela[coluna], errors="coerce")
        nomes = _nomes_das_componentes(coluna, ciclico)
        componentes[nomes[0]] = datas.dt.year
        componentes[nomes[1]] = datas.dt.month
        componentes[nomes[2]] = datas.dt.day_of_week
        if ciclico:
            componentes[nomes[3]] = np.sin(2 * np.pi * datas.dt.month / 12)
            componentes[nomes[4]] = np.cos(2 * np.pi * datas.dt.month / 12)
            componentes[nomes[5]] = np.sin(2 * np.pi * datas.dt.day_of_week / 7)
            componentes[nomes[6]] = np.cos(2 * np.pi * datas.dt.day_of_week / 7)
    return pd.DataFrame(componentes, index=tabela.index)


def nomes_componentes_datetime(transformador, nomes_entrada):
    ciclico = transformador.kw_args["ciclico"]
    return np.array([n for c in nomes_entrada for n in _nomes_das_componentes(c, ciclico)])


def construir_preprocessador() -> ColumnTransformer:
    """Imputation and encoding recommended for each column."""
    return ColumnTransformer(
        [
            (
                "numericas",
                Pipeline(
                    [
                        ("imputador", IterativeImputer(random_state=42, max_iter=10, add_indicator=True).set_output(transform='pandas')),
                        ("tratamento", ColumnTransformer([("tratamento_1", MinMaxScaler(), ["idade"]), ("tratamento_2", Pipeline([("transformador", FunctionTransformer(np.log, feature_names_out='one-to-one')), ("escalonador", RobustScaler())]), ["renda", "renda_mensal_dobro"]), ("tratamento_3", PowerTransformer(method='yeo-johnson'), ["tempo_cliente"])], remainder='passthrough')),
                    ]
                ),
                ["idade", "renda", "tempo_cliente", "renda_mensal_dobro"],
            ),
            (
                "categoricas_1",
                Pipeline(
                    [
                        ("imputador", SimpleImputer(strategy="most_frequent")),
                        ("codificador", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)),
                    ]
                ),
                ["plano", "comentario"],
            ),
            (
                "categoricas_2",
                Pipeline(
                    [
                        ("imputador", SimpleImputer(strategy="most_frequent")),
                        ("codificador", OrdinalEncoder(categories=[["fundamental", "medio", "superior", "pos"]], handle_unknown="use_encoded_value", unknown_value=-1)),
                    ]
                ),
                ["escolaridade"],
            ),
            (
                "categoricas_3",
                Pipeline(
                    [
                        ("imputador", SimpleImputer(strategy="most_frequent")),
                        ("codificador", TargetEncoder(target_type="auto", smooth="auto", cv=5, random_state=42)),
                    ]
                ),
                ["cidade"],
            ),
            (
                "categoricas_4",
                Pipeline(
                    [
                        ("imputador", SimpleImputer(strategy="most_frequent")),
                        ("codificador", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                ["cancelamento_confirmado"],
            ),
            (
                "datas_1",
                Pipeline(
                    [
                        ("extrator", FunctionTransformer(extrair_componentes_datetime, kw_args={'ciclico': True}, feature_names_out=nomes_componentes_datetime)),
                        ("imputador", SimpleImputer(strategy="median")),
                        ("escalonador", StandardScaler()),
                    ]
                ),
                ["data_cadastro"],
            ),
        ],
        remainder="drop",
    )


def construir_pipeline(modelo) -> Pipeline:
    """Chains the preprocessor and the given model."""
    return Pipeline([("preprocessamento", construir_preprocessador()), ("modelo", modelo)])
