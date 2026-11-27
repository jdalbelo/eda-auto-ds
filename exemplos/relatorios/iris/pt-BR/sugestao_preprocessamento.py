"""Pré-processamento sugerido pelo eda-auto-ds. Revise antes de usar: ajuste o preprocessador só no treino."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler

COLUNA_ALVO = "especie"
COLUNAS_DESCARTADAS = []
FAMILIA_MODELO = "linear"


def construir_preprocessador() -> ColumnTransformer:
    """Imputação e codificação recomendadas para cada coluna."""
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
    """Encadeia o preprocessador e o modelo informado."""
    return Pipeline([("preprocessamento", construir_preprocessador()), ("modelo", modelo)])
