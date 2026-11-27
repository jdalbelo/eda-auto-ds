# Exploratory Data Analysis Report

_Generated on 2026-11-25 16:07_ — `/home/claude/eda-auto-ds/exemplos/dados/iris.csv`

- [Executive summary](#resumo_executivo)
- [Overview](#visao_geral)
- [Data quality](#qualidade)
- [Univariate analysis](#univariada)
- [Bivariate and multivariate analysis](#bivariada)
- [Target variable](#alvo)
- [Encoding recommendations](#codificacao)
- [Imputation recommendations](#imputacao)
- [Suggested preprocessing code](#codigo)

<a id="resumo_executivo"></a>

## Executive summary

- The dataset has 150 rows and 5 columns.
- Target variable: 'especie' (task inferred: multiclass classification).

0 high-severity, 6 medium-severity and 35 low-severity findings were recorded.

- **medium**: 1 duplicated rows (0.7% of the dataset). Remove them before the train/test split so rows do not leak across partitions.
- **medium**: 'sepal_width': 4 outliers by IQR (2.7%) and 0 by MAD. Recommendation: winsorize, capping values at the IQR limits.
- **medium**: 'petal_length' and 'petal_width' are highly correlated (Pearson = 0.963, Spearman = 0.938). Consider dropping one of them or combining them.
- **medium**: 'petal_length' has VIF = 31.261 (limit 10.000): high multicollinearity.
- **medium**: 'petal_width' has VIF = 16.090 (limit 10.000): high multicollinearity.
- **medium**: Use a split stratified by the target 'especie' to keep the class proportions.

Next steps, in priority order:

1. Remove the 1 duplicated rows before splitting train and test.
2. Reduce collinearity (high VIF) in: petal_length, petal_width.
3. Split the data with the recommended strategy: stratified split.
4. Use the sugestao_preprocessamento.py file and fit the preprocessor on the training set only.


<a id="visao_geral"></a>

## Overview

**Dimensions**

| Indicator | Value |
| --- | --- |
| Rows | 150 |
| Columns | 5 |
| Memory (MB) | 0.007 |

**Detected types**

| Variable | Type | Missing |
| --- | --- | --- |
| sepal_length | continuous numeric | 0.0% |
| sepal_width | continuous numeric | 0.0% |
| petal_length | continuous numeric | 0.0% |
| petal_width | continuous numeric | 0.0% |
| especie | nominal categorical | 0.0% |


<a id="qualidade"></a>

## Data quality

Duplicated rows: 1 (0.7% of the total).

- **medium**: 1 duplicated rows (0.7% of the dataset). Remove them before the train/test split so rows do not leak across partitions.


<a id="univariada"></a>

## Univariate analysis

**Numeric variables**

| Variable | n | Mean | Median | Std. deviation | Skewness | Kurtosis | Normality | Outliers (IQR) | Transformation | Scaler |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sepal_length | 150 | 5.843 | 5.800 | 0.828 | 0.315 | -0.552 | Shapiro-Wilk (p 0.010): no | 0.0% | none | MinMaxScaler |
| sepal_width | 150 | 3.057 | 3.000 | 0.436 | 0.319 | 0.228 | Shapiro-Wilk (p 0.101): yes | 2.7% | none | RobustScaler |
| petal_length | 150 | 3.758 | 4.350 | 1.765 | -0.275 | -1.402 | Shapiro-Wilk (p < 0.001): no | 0.0% | none | MinMaxScaler |
| petal_width | 150 | 1.199 | 1.300 | 0.762 | -0.103 | -1.341 | Shapiro-Wilk (p < 0.001): no | 0.0% | none | MinMaxScaler |

![Distribution of sepal_length](graficos/grafico_01.png)

![Distribution of sepal_width](graficos/grafico_02.png)

![Distribution of petal_length](graficos/grafico_03.png)

![Distribution of petal_width](graficos/grafico_04.png)

**Categorical variables**

| Variable | Categories | Dominant | Normalized entropy | Rare |
| --- | --- | --- | --- | --- |
| especie | 3 | setosa (33.3%) | 1.000 | 0 |

- **medium**: 'sepal_width': 4 outliers by IQR (2.7%) and 0 by MAD. Recommendation: winsorize, capping values at the IQR limits.
- **low**: Shapiro-Wilk: p = 0.010 < α = 0.050: H0 is rejected, the distribution of 'sepal_length' is not normal.
- **low**: With n = 150, the main test is Shapiro-Wilk (valid up to 5000 observations); the other tests serve as confirmation.
- **low**: The distribution of 'sepal_length' is approximately symmetric (skewness = 0.315, excess kurtosis = -0.552).
- **low**: 'sepal_length': no outliers by the IQR rule (0 by MAD).
- **low**: 'sepal_length': no transformation needed (skewness = 0.315).
- **low**: 'sepal_length': MinMaxScaler, because the distribution is not normal and there are almost no outliers.
- **low**: Shapiro-Wilk: p = 0.101 ≥ α = 0.050: H0 is not rejected, there is no evidence against the normality of 'sepal_width'.
- **low**: With n = 150, the main test is Shapiro-Wilk (valid up to 5000 observations); the other tests serve as confirmation.
- **low**: The distribution of 'sepal_width' is approximately symmetric (skewness = 0.319, excess kurtosis = 0.228).
- **low**: 'sepal_width': no transformation needed (skewness = 0.319).
- **low**: 'sepal_width': RobustScaler, because of outliers or strong skewness.
- **low**: Shapiro-Wilk: p < 0.001 < α = 0.050: H0 is rejected, the distribution of 'petal_length' is not normal.
- **low**: With n = 150, the main test is Shapiro-Wilk (valid up to 5000 observations); the other tests serve as confirmation.
- **low**: The distribution of 'petal_length' is approximately symmetric (skewness = -0.275, excess kurtosis = -1.402).
- **low**: 'petal_length': no outliers by the IQR rule (0 by MAD).
- **low**: 'petal_length': no transformation needed (skewness = -0.275).
- **low**: 'petal_length': MinMaxScaler, because the distribution is not normal and there are almost no outliers.
- **low**: Shapiro-Wilk: p < 0.001 < α = 0.050: H0 is rejected, the distribution of 'petal_width' is not normal.
- **low**: With n = 150, the main test is Shapiro-Wilk (valid up to 5000 observations); the other tests serve as confirmation.
- **low**: The distribution of 'petal_width' is approximately symmetric (skewness = -0.103, excess kurtosis = -1.341).
- **low**: 'petal_width': no outliers by the IQR rule (0 by MAD).
- **low**: 'petal_width': no transformation needed (skewness = -0.103).
- **low**: 'petal_width': MinMaxScaler, because the distribution is not normal and there are almost no outliers.
- **low**: The dominant category of 'especie' is 'setosa' (33.3% of rows).
- **low**: Entropy of 'especie': 1.585 bits (1.000 of the maximum possible).


<a id="bivariada"></a>

## Bivariate and multivariate analysis

**Correlations between numeric variables (adjusted p)**

| Variable A | Variable B | n | Pearson | Spearman | Kendall |
| --- | --- | --- | --- | --- | --- |
| petal_length | petal_width | 150 | 0.963 (p < 0.001) | 0.938 (p < 0.001) | 0.807 (p < 0.001) |
| sepal_length | petal_length | 150 | 0.872 (p < 0.001) | 0.882 (p < 0.001) | 0.719 (p < 0.001) |
| sepal_length | petal_width | 150 | 0.818 (p < 0.001) | 0.834 (p < 0.001) | 0.655 (p < 0.001) |
| sepal_width | petal_length | 150 | -0.428 (p < 0.001) | -0.310 (p < 0.001) | -0.186 (p 0.002) |
| sepal_width | petal_width | 150 | -0.366 (p < 0.001) | -0.289 (p < 0.001) | -0.157 (p 0.009) |
| sepal_length | sepal_width | 150 | -0.118 (p 0.152) | -0.167 (p 0.041) | -0.077 (p 0.183) |

![Pearson correlation matrix](graficos/grafico_05.png)

**Group comparisons**

| Numeric | Categorical | Test | Adjusted p | Effect size | Magnitude |
| --- | --- | --- | --- | --- | --- |
| petal_length | especie | Welch's ANOVA | < 0.001 | eta² = 0.941 | large |
| petal_width | especie | Kruskal-Wallis | < 0.001 | eta² (Kruskal-Wallis) = 0.879 | large |
| sepal_length | especie | Welch's ANOVA | < 0.001 | eta² = 0.619 | large |
| sepal_width | especie | ANOVA | < 0.001 | eta² = 0.401 | large |

**Variance inflation factor (VIF)**

| Variable | VIF | Above threshold |
| --- | --- | --- |
| petal_length | 31.261 | yes |
| petal_width | 16.090 | yes |
| sepal_length | 7.073 | no |
| sepal_width | 2.101 | no |

Condition number of the correlation matrix: 11.870.

- **medium**: 'petal_length' and 'petal_width' are highly correlated (Pearson = 0.963, Spearman = 0.938). Consider dropping one of them or combining them.
- **medium**: 'petal_length' has VIF = 31.261 (limit 10.000): high multicollinearity.
- **medium**: 'petal_width' has VIF = 16.090 (limit 10.000): high multicollinearity.
- **low**: 'sepal_length' by 'especie': normality accepted in all groups, but unequal variances (Levene, p < 0.001): Welch-ANOVA.
- **low**: Welch's ANOVA of 'sepal_length' by 'especie': p < 0.001, adjusted p < 0.001 < α = 0.050: H0 is rejected, the groups differ (eta² = 0.619).
- **low**: 'sepal_width' by 'especie': normality accepted in all groups and homogeneous variances (Levene, p = 0.550): ANOVA.
- **low**: ANOVA of 'sepal_width' by 'especie': p < 0.001, adjusted p < 0.001 < α = 0.050: H0 is rejected, the groups differ (eta² = 0.401).
- **low**: 'petal_length' by 'especie': normality accepted in all groups, but unequal variances (Levene, p < 0.001): Welch-ANOVA.
- **low**: Welch's ANOVA of 'petal_length' by 'especie': p < 0.001, adjusted p < 0.001 < α = 0.050: H0 is rejected, the groups differ (eta² = 0.941).
- **low**: 'petal_width' by 'especie': normality rejected in at least one group (Brown-Forsythe, p < 0.001): Kruskal-Wallis, which does not assume normality.
- **low**: Kruskal-Wallis of 'petal_width' by 'especie': p < 0.001, adjusted p < 0.001 < α = 0.050: H0 is rejected, the groups differ (eta² (Kruskal-Wallis) = 0.879).


<a id="alvo"></a>

## Target variable

**Target classes**

| Class | Count | Percentage |
| --- | --- | --- |
| setosa | 50 | 33.3% |
| versicolor | 50 | 33.3% |
| virginica | 50 | 33.3% |

![Target class distribution](graficos/grafico_06.png)

**Variables ranked by association with the target**

| Rank | Variable | Type | Test | Adjusted p | Significant | Effect size | Mutual information |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | petal_length | continuous numeric | Welch's ANOVA | < 0.001 | yes | 0.941 (large) | 0.993 |
| 2 | petal_width | continuous numeric | Kruskal-Wallis | < 0.001 | yes | 0.879 (large) | 0.986 |
| 3 | sepal_length | continuous numeric | Welch's ANOVA | < 0.001 | yes | 0.619 (large) | 0.511 |
| 4 | sepal_width | continuous numeric | ANOVA | < 0.001 | yes | 0.401 (large) | 0.299 |

![Association of variables with the target](graficos/grafico_07.png)

- **medium**: Use a split stratified by the target 'especie' to keep the class proportions.
- **low**: The target 'especie' is balanced (ratio between the largest and smallest class = 1.000; 'setosa' vs 'virginica').
- **low**: Features most associated with the target 'especie', after multiple-comparison correction: petal_length, petal_width, sepal_length.


<a id="codificacao"></a>

## Encoding recommendations

The recommendations consider the model family: linear models.

**Encoding decision per variable**

| Variable | Type | Needs encoder | Recommended encoder | Rationale | Notes |
| --- | --- | --- | --- | --- | --- |
| sepal_length | continuous numeric | no | none (already numeric) | 'sepal_length' is already numeric; only scaling and missing values need handling. | Standardize 'sepal_length': linear models and neural networks are sensitive to scale. |
| sepal_width | continuous numeric | no | none (already numeric) | 'sepal_width' is already numeric; only scaling and missing values need handling. | Standardize 'sepal_width': linear models and neural networks are sensitive to scale. |
| petal_length | continuous numeric | no | none (already numeric) | 'petal_length' is already numeric; only scaling and missing values need handling. | Standardize 'petal_length': linear models and neural networks are sensitive to scale. |
| petal_width | continuous numeric | no | none (already numeric) | 'petal_width' is already numeric; only scaling and missing values need handling. | Standardize 'petal_width': linear models and neural networks are sensitive to scale. |


<a id="imputacao"></a>

## Imputation recommendations

No column has missing values; the pipeline keeps only preventive imputers.


<a id="codigo"></a>

## Suggested preprocessing code

The file sugestao_preprocessamento.py contains the code below. Fit the preprocessor on the training data only.

```python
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
```
