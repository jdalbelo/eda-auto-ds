"""Preprocessing suggested by eda-auto-ds. Review before using: fit the preprocessor on the training set only."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler

COLUNA_ALVO = "especie"
COLUNAS_DESCARTADAS = []
FAMILIA_MODELO = "linear"


def construir_preprocessador() -> ColumnTransformer:
    """Imputation and encoding recommended for each column."""
    return ColumnTransformer(
        [
            (
                "numericas_1",
                Pipeline(
                    [
                        ("imputador", SimpleImputer(strategy="mean")),
                        ("escalonador", MinMaxScaler()),
                    ]
                ),
                ["sepal_length", "petal_length", "petal_width"],
            ),
            (
                "numericas_2",
                Pipeline(
                    [
                        ("imputador", SimpleImputer(strategy="median")),
                        ("escalonador", RobustScaler()),
                    ]
                ),
                ["sepal_width"],
            ),
        ],
        remainder="drop",
    )


def construir_pipeline(modelo) -> Pipeline:
    """Chains the preprocessor and the given model."""
    return Pipeline([("preprocessamento", construir_preprocessador()), ("modelo", modelo)])
