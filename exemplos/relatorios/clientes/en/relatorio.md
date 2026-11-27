# Exploratory Data Analysis Report

_Generated on 2026-11-25 16:07_ — `/home/claude/eda-auto-ds/exemplos/dados/clientes_sinteticos.csv`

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

- The dataset has 2015 rows and 13 columns.
- Target variable: 'cancelou' (task inferred: binary classification).

4 high-severity, 20 medium-severity and 100 low-severity findings were recorded.

- **high**: Column 'pais' is constant or empty and carries no information. Drop it.
- **high**: Column 'comentario' alone predicts the target almost perfectly (score 1.000). Possible data leakage.
- **high**: Column 'cancelamento_confirmado' alone predicts the target almost perfectly (score 1.000). Possible data leakage.
- **high**: The target 'cancelou' has severe imbalance (ratio = 19.150; '0' vs '1').
- **medium**: 15 duplicated rows (0.7% of the dataset). Remove them before the train/test split so rows do not leak across partitions.
- **medium**: Column 'cidade' has 60 distinct categories; a plain One-Hot would create too many columns.
- **medium**: Column 'id_cliente' looks like an identifier. Do not use it as a feature.
- **medium**: Column 'renda' has 6.3% missing values.

Next steps, in priority order:

1. Investigate and remove possible target leakage: comentario, cancelamento_confirmado.
2. Remove the 15 duplicated rows before splitting train and test.
3. Drop columns with no predictive value (identifiers, constants or too many missing values): id_cliente, pais.
4. Handle missing values as described in the imputation section: renda, escolaridade.
5. The target has severe imbalance: adjust weights, metrics and the validation strategy.
6. Reduce collinearity (high VIF) in: renda, renda_mensal_dobro.
7. Split the data with the recommended strategy: temporal split.
8. Use the sugestao_preprocessamento.py file and fit the preprocessor on the training set only.


<a id="visao_geral"></a>

## Overview

**Dimensions**

| Indicator | Value |
| --- | --- |
| Rows | 2015 |
| Columns | 13 |
| Memory (MB) | 0.334 |

**Detected types**

| Variable | Type | Missing |
| --- | --- | --- |
| id_cliente | identifier | 0.0% |
| idade | continuous numeric | 0.0% |
| renda | continuous numeric | 6.3% |
| tempo_cliente | continuous numeric | 0.0% |
| plano | nominal categorical | 0.0% |
| escolaridade | ordinal categorical | 4.1% |
| cidade | nominal categorical | 0.0% |
| pais | constant | 0.0% |
| data_cadastro | datetime | 0.0% |
| comentario | nominal categorical | 0.0% |
| renda_mensal_dobro | continuous numeric | 0.0% |
| cancelamento_confirmado | binary | 0.0% |
| cancelou | binary | 0.0% |


<a id="qualidade"></a>

## Data quality

Duplicated rows: 15 (0.7% of the total).

**Missing values**

| Variable | Count | Percentage | Mechanism |
| --- | --- | --- | --- |
| renda | 127 | 6.3% | likely MAR |
| escolaridade | 82 | 4.1% | consistent with MCAR |

Little's MCAR test: chi-square = 403.129, df = 3, p < 0.001.

![Missing values per column](graficos/grafico_01.png)

- **high**: Column 'pais' is constant or empty and carries no information. Drop it.
- **high**: Column 'comentario' alone predicts the target almost perfectly (score 1.000). Possible data leakage.
- **high**: Column 'cancelamento_confirmado' alone predicts the target almost perfectly (score 1.000). Possible data leakage.
- **medium**: 15 duplicated rows (0.7% of the dataset). Remove them before the train/test split so rows do not leak across partitions.
- **medium**: Column 'cidade' has 60 distinct categories; a plain One-Hot would create too many columns.
- **medium**: Column 'id_cliente' looks like an identifier. Do not use it as a feature.
- **medium**: Column 'renda' has 6.3% missing values.
- **medium**: Little's test rejects MCAR (p < 0.001): missingness does not look completely random.


<a id="univariada"></a>

## Univariate analysis

**Numeric variables**

| Variable | n | Mean | Median | Std. deviation | Skewness | Kurtosis | Normality | Outliers (IQR) | Transformation | Scaler |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| idade | 2015 | 41.914 | 42.000 | 11.841 | 0.164 | -0.192 | Shapiro-Wilk (p < 0.001): no | 0.3% | none | MinMaxScaler |
| renda | 1888 | 4957.274 | 4301.165 | 2731.131 | 1.847 | 5.657 | Shapiro-Wilk (p < 0.001): no | 4.6% | log | RobustScaler |
| tempo_cliente | 2015 | 23.176 | 16.000 | 23.188 | 2.073 | 6.734 | Shapiro-Wilk (p < 0.001): no | 5.9% | Yeo-Johnson | RobustScaler |
| renda_mensal_dobro | 2015 | 9937.280 | 8606.980 | 5459.805 | 1.842 | 5.589 | Shapiro-Wilk (p < 0.001): no | 4.4% | log | RobustScaler |

![Distribution of idade](graficos/grafico_02.png)

![Distribution of renda](graficos/grafico_03.png)

![Distribution of tempo_cliente](graficos/grafico_04.png)

![Distribution of renda_mensal_dobro](graficos/grafico_05.png)

**Categorical variables**

| Variable | Categories | Dominant | Normalized entropy | Rare |
| --- | --- | --- | --- | --- |
| plano | 3 | basico (49.3%) | 0.909 | 0 |
| escolaridade | 4 | fundamental (27.0%) | 0.998 | 0 |
| cidade | 60 | cidade_44 (2.1%) | 0.997 | 1 |
| comentario | 6 | tudo certo (33.4%) | 0.723 | 0 |
| cancelamento_confirmado | 2 | nao (95.0%) | 0.285 | 0 |
| cancelou | 2 | 0 (95.0%) | 0.285 | 0 |

**Datetime variables**

| Variable | Start | End | Frequency | Gaps |
| --- | --- | --- | --- | --- |
| data_cadastro | 2019-01-01 | 2020-10-28 | 8h | 0 |

**Stationarity (ADF)**

| Variable | Statistic | p | Stationary |
| --- | --- | --- | --- |
| idade | -33.530 | < 0.001 | yes |
| renda | -44.444 | < 0.001 | yes |
| tempo_cliente | -43.397 | < 0.001 | yes |
| renda_mensal_dobro | -45.862 | < 0.001 | yes |

- **medium**: 'idade': 7 outliers by IQR (0.3%) and 0 by MAD. Recommendation: winsorize, capping values at the IQR limits.
- **medium**: 'renda': 87 outliers by IQR (4.6%) and 55 by MAD. Skewness explains much of them; transform the variable before handling them.
- **medium**: 'tempo_cliente': 118 outliers by IQR (5.9%) and 84 by MAD. Skewness explains much of them; transform the variable before handling them.
- **medium**: 'renda_mensal_dobro': 89 outliers by IQR (4.4%) and 59 by MAD. Skewness explains much of them; transform the variable before handling them.
- **medium**: The dominant category of 'cancelamento_confirmado' is 'nao' (95.0% of rows).
- **medium**: The dominant category of 'cancelou' is '0' (95.0% of rows).
- **low**: Shapiro-Wilk: p < 0.001 < α = 0.050: H0 is rejected, the distribution of 'idade' is not normal.
- **low**: With n = 2015, the main test is Shapiro-Wilk (valid up to 5000 observations); the other tests serve as confirmation.
- **low**: The distribution of 'idade' is approximately symmetric (skewness = 0.164, excess kurtosis = -0.192).
- **low**: 'idade': no transformation needed (skewness = 0.164).
- **low**: 'idade': MinMaxScaler, because the distribution is not normal and there are almost no outliers.
- **low**: Shapiro-Wilk: p < 0.001 < α = 0.050: H0 is rejected, the distribution of 'renda' is not normal.
- **low**: With n = 1888, the main test is Shapiro-Wilk (valid up to 5000 observations); the other tests serve as confirmation.
- **low**: The distribution of 'renda' is right-skewed (skewness = 1.847, excess kurtosis = 5.657).
- **low**: 'renda': apply log (skewness from 1.847 to 0.183).
- **low**: 'renda': RobustScaler, because of outliers or strong skewness.
- **low**: Shapiro-Wilk: p < 0.001 < α = 0.050: H0 is rejected, the distribution of 'tempo_cliente' is not normal.
- **low**: With n = 2015, the main test is Shapiro-Wilk (valid up to 5000 observations); the other tests serve as confirmation.
- **low**: The distribution of 'tempo_cliente' is right-skewed (skewness = 2.073, excess kurtosis = 6.734).
- **low**: 'tempo_cliente': apply Yeo-Johnson, which accepts zero and negative values (skewness from 2.073 to -0.029).
- **low**: 'tempo_cliente': RobustScaler, because of outliers or strong skewness.
- **low**: The dominant category of 'plano' is 'basico' (49.3% of rows).
- **low**: Entropy of 'plano': 1.441 bits (0.909 of the maximum possible).
- **low**: The dominant category of 'escolaridade' is 'fundamental' (27.0% of rows).
- **low**: Entropy of 'escolaridade': 1.996 bits (0.998 of the maximum possible).
- **low**: The dominant category of 'cidade' is 'cidade_44' (2.1% of rows).
- **low**: Entropy of 'cidade': 5.889 bits (0.997 of the maximum possible).
- **low**: 'data_cadastro' spans from 2019-01-01 to 2020-10-28 (666 days).
- **low**: Suggested derived features for 'data_cadastro': ano, mes, dia_do_mes, dia_da_semana, hora, fim_de_semana, dias_desde_inicio.
- **low**: The distribution by month in 'data_cadastro' is not uniform (p < 0.001, effect size = 0.061).
- **low**: The dominant category of 'comentario' is 'tudo certo' (33.4% of rows).
- **low**: Entropy of 'comentario': 1.868 bits (0.723 of the maximum possible).
- **low**: Shapiro-Wilk: p < 0.001 < α = 0.050: H0 is rejected, the distribution of 'renda_mensal_dobro' is not normal.
- **low**: With n = 2015, the main test is Shapiro-Wilk (valid up to 5000 observations); the other tests serve as confirmation.
- **low**: The distribution of 'renda_mensal_dobro' is right-skewed (skewness = 1.842, excess kurtosis = 5.589).
- **low**: 'renda_mensal_dobro': apply log (skewness from 1.842 to 0.185).
- **low**: 'renda_mensal_dobro': RobustScaler, because of outliers or strong skewness.
- **low**: Entropy of 'cancelamento_confirmado': 0.285 bits (0.285 of the maximum possible).
- **low**: Entropy of 'cancelou': 0.285 bits (0.285 of the maximum possible).
- **low**: ADF on 'idade': p < 0.001 < α = 0.050: H0 is rejected, the series is stationary.
- **low**: ADF on 'renda': p < 0.001 < α = 0.050: H0 is rejected, the series is stationary.
- **low**: ADF on 'tempo_cliente': p < 0.001 < α = 0.050: H0 is rejected, the series is stationary.
- **low**: ADF on 'renda_mensal_dobro': p < 0.001 < α = 0.050: H0 is rejected, the series is stationary.


<a id="bivariada"></a>

## Bivariate and multivariate analysis

**Correlations between numeric variables (adjusted p)**

| Variable A | Variable B | n | Pearson | Spearman | Kendall |
| --- | --- | --- | --- | --- | --- |
| renda | renda_mensal_dobro | 1888 | 1.000 (p < 0.001) | 1.000 (p < 0.001) | 1.000 (p < 0.001) |
| idade | renda | 1888 | 0.050 (p 0.058) | 0.089 (p < 0.001) | 0.062 (p < 0.001) |
| idade | renda_mensal_dobro | 2015 | 0.050 (p 0.058) | 0.089 (p < 0.001) | 0.061 (p < 0.001) |
| renda | tempo_cliente | 1888 | -0.041 (p 0.114) | -0.028 (p 0.342) | -0.018 (p 0.356) |
| tempo_cliente | renda_mensal_dobro | 2015 | -0.033 (p 0.167) | -0.019 (p 0.474) | -0.012 (p 0.492) |
| idade | tempo_cliente | 2015 | -0.009 (p 0.698) | 0.009 (p 0.702) | 0.006 (p 0.708) |

![Pearson correlation matrix](graficos/grafico_06.png)

**Associations between categorical variables**

| Variable A | Variable B | Test | Effect size | Magnitude | Adjusted p |
| --- | --- | --- | --- | --- | --- |
| cancelamento_confirmado | cancelou | Fisher's exact | 1.000 | large | < 0.001 |
| comentario | cancelamento_confirmado | chi-square | 0.999 | large | < 0.001 |
| comentario | cancelou | chi-square | 0.999 | large | < 0.001 |
| plano | cancelamento_confirmado | chi-square | 0.099 | negligible | < 0.001 |
| plano | cancelou | chi-square | 0.099 | negligible | < 0.001 |
| plano | comentario | chi-square | 0.076 | negligible | < 0.001 |
| escolaridade | comentario | chi-square | 0.018 | negligible | 0.435 |
| escolaridade | cancelamento_confirmado | chi-square | 8.01e-04 | negligible | 0.435 |
| escolaridade | cancelou | chi-square | 8.01e-04 | negligible | 0.435 |
| plano | escolaridade | chi-square | 0.000 | negligible | 0.726 |

**Group comparisons**

| Numeric | Categorical | Test | Adjusted p | Effect size | Magnitude |
| --- | --- | --- | --- | --- | --- |
| tempo_cliente | cancelamento_confirmado | Mann-Whitney | < 0.001 | rank-biserial correlation = 0.243 | small |
| tempo_cliente | cancelou | Mann-Whitney | < 0.001 | rank-biserial correlation = 0.243 | small |
| tempo_cliente | comentario | Kruskal-Wallis | 0.016 | eta² (Kruskal-Wallis) = 0.007 | negligible |
| idade | cancelamento_confirmado | Mann-Whitney | 0.061 | rank-biserial correlation = 0.144 | small |
| idade | cancelou | Mann-Whitney | 0.061 | rank-biserial correlation = 0.144 | small |
| idade | comentario | Kruskal-Wallis | 0.244 | eta² (Kruskal-Wallis) = 0.003 | negligible |
| tempo_cliente | plano | Kruskal-Wallis | 0.340 | eta² (Kruskal-Wallis) = 0.001 | negligible |
| idade | plano | Kruskal-Wallis | 0.757 | eta² (Kruskal-Wallis) = 0.000 | negligible |
| renda | comentario | Kruskal-Wallis | 0.757 | eta² (Kruskal-Wallis) = 0.000 | negligible |
| renda | cancelamento_confirmado | Mann-Whitney | 0.757 | rank-biserial correlation = 0.039 | negligible |
| renda | cancelou | Mann-Whitney | 0.757 | rank-biserial correlation = 0.039 | negligible |
| renda_mensal_dobro | comentario | Kruskal-Wallis | 0.757 | eta² (Kruskal-Wallis) = 0.000 | negligible |
| renda_mensal_dobro | cancelamento_confirmado | Mann-Whitney | 0.757 | rank-biserial correlation = 0.040 | negligible |
| renda_mensal_dobro | cancelou | Mann-Whitney | 0.757 | rank-biserial correlation = 0.040 | negligible |
| tempo_cliente | escolaridade | Kruskal-Wallis | 0.806 | eta² (Kruskal-Wallis) = 0.000 | negligible |
| idade | escolaridade | Kruskal-Wallis | 0.979 | eta² (Kruskal-Wallis) = 0.000 | negligible |
| renda | plano | Kruskal-Wallis | 0.979 | eta² (Kruskal-Wallis) = 0.000 | negligible |
| renda | escolaridade | Kruskal-Wallis | 0.979 | eta² (Kruskal-Wallis) = 0.000 | negligible |
| renda_mensal_dobro | plano | Kruskal-Wallis | 0.979 | eta² (Kruskal-Wallis) = 0.000 | negligible |
| renda_mensal_dobro | escolaridade | Kruskal-Wallis | 0.979 | eta² (Kruskal-Wallis) = 0.000 | negligible |

**Variance inflation factor (VIF)**

| Variable | VIF | Above threshold |
| --- | --- | --- |
| renda | 1000000.000 | yes |
| renda_mensal_dobro | 1000000.000 | yes |
| idade | 1.003 | no |
| tempo_cliente | 1.002 | no |

Condition number of the correlation matrix: 1537932.131.

- **medium**: 'renda' and 'renda_mensal_dobro' are highly correlated (Pearson = 1.000, Spearman = 1.000). Consider dropping one of them or combining them.
- **medium**: The table of 'plano' and 'comentario' has expected frequencies < 5, so chi-square is only approximate. Consider grouping rare categories.
- **medium**: The table of 'comentario' and 'cancelamento_confirmado' has expected frequencies < 5, so chi-square is only approximate. Consider grouping rare categories.
- **medium**: The table of 'comentario' and 'cancelou' has expected frequencies < 5, so chi-square is only approximate. Consider grouping rare categories.
- **medium**: 'renda' has VIF = 1000000.000 (limit 10.000): high multicollinearity.
- **medium**: 'renda_mensal_dobro' has VIF = 1000000.000 (limit 10.000): high multicollinearity.
- **medium**: The condition number is 1537932.131 (> 30): there is multicollinearity among the numeric variables.
- **low**: chi-square: p = 0.726, adjusted p = 0.726 ≥ α = 0.050: H0 is not rejected, no evidence of association between 'plano' and 'escolaridade' (Cramér's V = 0.000).
- **low**: chi-square: p < 0.001, adjusted p < 0.001 < α = 0.050: H0 is rejected, 'plano' and 'comentario' are not independent (Cramér's V = 0.076).
- **low**: chi-square: p < 0.001, adjusted p < 0.001 < α = 0.050: H0 is rejected, 'plano' and 'cancelamento_confirmado' are not independent (Cramér's V = 0.099).
- **low**: chi-square: p < 0.001, adjusted p < 0.001 < α = 0.050: H0 is rejected, 'plano' and 'cancelou' are not independent (Cramér's V = 0.099).
- **low**: chi-square: p = 0.327, adjusted p = 0.435 ≥ α = 0.050: H0 is not rejected, no evidence of association between 'escolaridade' and 'comentario' (Cramér's V = 0.018).
- **low**: chi-square: p = 0.391, adjusted p = 0.435 ≥ α = 0.050: H0 is not rejected, no evidence of association between 'escolaridade' and 'cancelamento_confirmado' (Cramér's V = 8.01e-04).
- **low**: chi-square: p = 0.391, adjusted p = 0.435 ≥ α = 0.050: H0 is not rejected, no evidence of association between 'escolaridade' and 'cancelou' (Cramér's V = 8.01e-04).
- **low**: chi-square: p < 0.001, adjusted p < 0.001 < α = 0.050: H0 is rejected, 'comentario' and 'cancelamento_confirmado' are not independent (Cramér's V = 0.999).
- **low**: chi-square: p < 0.001, adjusted p < 0.001 < α = 0.050: H0 is rejected, 'comentario' and 'cancelou' are not independent (Cramér's V = 0.999).
- **low**: Fisher's exact: p < 0.001, adjusted p < 0.001 < α = 0.050: H0 is rejected, 'cancelamento_confirmado' and 'cancelou' are not independent (Cramér's V = 1.000).
- **low**: The 2×2 table of 'cancelamento_confirmado' and 'cancelou' has expected frequencies < 5: Fisher's exact test was used instead of chi-square.
- **low**: 'idade' by 'plano': normality rejected in at least one group (Brown-Forsythe, p = 0.183): Kruskal-Wallis, which does not assume normality.
- **low**: Kruskal-Wallis of 'idade' by 'plano': p = 0.467, adjusted p = 0.757 ≥ α = 0.050: H0 is not rejected, no evidence that the groups differ (eta² (Kruskal-Wallis) = 0.000).
- **low**: 'idade' by 'escolaridade': normality rejected in at least one group (Brown-Forsythe, p = 0.736): Kruskal-Wallis, which does not assume normality.
- **low**: Kruskal-Wallis of 'idade' by 'escolaridade': p = 0.960, adjusted p = 0.979 ≥ α = 0.050: H0 is not rejected, no evidence that the groups differ (eta² (Kruskal-Wallis) = 0.000).
- **low**: 'idade' by 'comentario': normality rejected in at least one group (Brown-Forsythe, p = 0.566): Kruskal-Wallis, which does not assume normality.
- **low**: Kruskal-Wallis of 'idade' by 'comentario': p = 0.073, adjusted p = 0.244 ≥ α = 0.050: H0 is not rejected, no evidence that the groups differ (eta² (Kruskal-Wallis) = 0.003).
- **low**: 'idade' by 'cancelamento_confirmado': normality rejected in at least one group (Brown-Forsythe, p = 0.198): Mann-Whitney, which does not assume normality.
- **low**: Mann-Whitney of 'idade' by 'cancelamento_confirmado': p = 0.015, adjusted p = 0.061 ≥ α = 0.050: H0 is not rejected, no evidence that the groups differ (rank-biserial correlation = 0.144).
- **low**: 'idade' by 'cancelou': normality rejected in at least one group (Brown-Forsythe, p = 0.198): Mann-Whitney, which does not assume normality.
- **low**: Mann-Whitney of 'idade' by 'cancelou': p = 0.015, adjusted p = 0.061 ≥ α = 0.050: H0 is not rejected, no evidence that the groups differ (rank-biserial correlation = 0.144).
- **low**: 'renda' by 'plano': normality rejected in at least one group (Brown-Forsythe, p = 0.510): Kruskal-Wallis, which does not assume normality.
- **low**: Kruskal-Wallis of 'renda' by 'plano': p = 0.979, adjusted p = 0.979 ≥ α = 0.050: H0 is not rejected, no evidence that the groups differ (eta² (Kruskal-Wallis) = 0.000).
- **low**: 'renda' by 'escolaridade': normality rejected in at least one group (Brown-Forsythe, p = 0.992): Kruskal-Wallis, which does not assume normality.
- **low**: Kruskal-Wallis of 'renda' by 'escolaridade': p = 0.819, adjusted p = 0.979 ≥ α = 0.050: H0 is not rejected, no evidence that the groups differ (eta² (Kruskal-Wallis) = 0.000).
- **low**: 'renda' by 'comentario': normality rejected in at least one group (Brown-Forsythe, p = 0.389): Kruskal-Wallis, which does not assume normality.
- **low**: Kruskal-Wallis of 'renda' by 'comentario': p = 0.530, adjusted p = 0.757 ≥ α = 0.050: H0 is not rejected, no evidence that the groups differ (eta² (Kruskal-Wallis) = 0.000).
- **low**: 'renda' by 'cancelamento_confirmado': normality rejected in at least one group (Brown-Forsythe, p = 0.432): Mann-Whitney, which does not assume normality.
- **low**: Mann-Whitney of 'renda' by 'cancelamento_confirmado': p = 0.523, adjusted p = 0.757 ≥ α = 0.050: H0 is not rejected, no evidence that the groups differ (rank-biserial correlation = 0.039).
- **low**: 'renda' by 'cancelou': normality rejected in at least one group (Brown-Forsythe, p = 0.432): Mann-Whitney, which does not assume normality.
- **low**: Mann-Whitney of 'renda' by 'cancelou': p = 0.523, adjusted p = 0.757 ≥ α = 0.050: H0 is not rejected, no evidence that the groups differ (rank-biserial correlation = 0.039).
- **low**: 'tempo_cliente' by 'plano': normality rejected in at least one group (Brown-Forsythe, p = 0.996): Kruskal-Wallis, which does not assume normality.
- **low**: Kruskal-Wallis of 'tempo_cliente' by 'plano': p = 0.119, adjusted p = 0.340 ≥ α = 0.050: H0 is not rejected, no evidence that the groups differ (eta² (Kruskal-Wallis) = 0.001).
- **low**: 'tempo_cliente' by 'escolaridade': normality rejected in at least one group (Brown-Forsythe, p = 0.975): Kruskal-Wallis, which does not assume normality.
- **low**: Kruskal-Wallis of 'tempo_cliente' by 'escolaridade': p = 0.604, adjusted p = 0.806 ≥ α = 0.050: H0 is not rejected, no evidence that the groups differ (eta² (Kruskal-Wallis) = 0.000).
- **low**: 'tempo_cliente' by 'comentario': normality rejected in at least one group (Brown-Forsythe, p = 0.087): Kruskal-Wallis, which does not assume normality.
- **low**: Kruskal-Wallis of 'tempo_cliente' by 'comentario': p = 0.002, adjusted p = 0.016 < α = 0.050: H0 is rejected, the groups differ (eta² (Kruskal-Wallis) = 0.007).
- **low**: 'tempo_cliente' by 'cancelamento_confirmado': normality rejected in at least one group (Brown-Forsythe, p = 0.021): Mann-Whitney, which does not assume normality.
- **low**: Mann-Whitney of 'tempo_cliente' by 'cancelamento_confirmado': p < 0.001, adjusted p < 0.001 < α = 0.050: H0 is rejected, the groups differ (rank-biserial correlation = 0.243).
- **low**: 'tempo_cliente' by 'cancelou': normality rejected in at least one group (Brown-Forsythe, p = 0.021): Mann-Whitney, which does not assume normality.
- **low**: Mann-Whitney of 'tempo_cliente' by 'cancelou': p < 0.001, adjusted p < 0.001 < α = 0.050: H0 is rejected, the groups differ (rank-biserial correlation = 0.243).
- **low**: 'renda_mensal_dobro' by 'plano': normality rejected in at least one group (Brown-Forsythe, p = 0.304): Kruskal-Wallis, which does not assume normality.
- **low**: Kruskal-Wallis of 'renda_mensal_dobro' by 'plano': p = 0.886, adjusted p = 0.979 ≥ α = 0.050: H0 is not rejected, no evidence that the groups differ (eta² (Kruskal-Wallis) = 0.000).
- **low**: 'renda_mensal_dobro' by 'escolaridade': normality rejected in at least one group (Brown-Forsythe, p = 0.954): Kruskal-Wallis, which does not assume normality.
- **low**: Kruskal-Wallis of 'renda_mensal_dobro' by 'escolaridade': p = 0.854, adjusted p = 0.979 ≥ α = 0.050: H0 is not rejected, no evidence that the groups differ (eta² (Kruskal-Wallis) = 0.000).
- **low**: 'renda_mensal_dobro' by 'comentario': normality rejected in at least one group (Brown-Forsythe, p = 0.388): Kruskal-Wallis, which does not assume normality.
- **low**: Kruskal-Wallis of 'renda_mensal_dobro' by 'comentario': p = 0.514, adjusted p = 0.757 ≥ α = 0.050: H0 is not rejected, no evidence that the groups differ (eta² (Kruskal-Wallis) = 0.000).
- **low**: 'renda_mensal_dobro' by 'cancelamento_confirmado': normality rejected in at least one group (Brown-Forsythe, p = 0.550): Mann-Whitney, which does not assume normality.
- **low**: Mann-Whitney of 'renda_mensal_dobro' by 'cancelamento_confirmado': p = 0.498, adjusted p = 0.757 ≥ α = 0.050: H0 is not rejected, no evidence that the groups differ (rank-biserial correlation = 0.040).
- **low**: 'renda_mensal_dobro' by 'cancelou': normality rejected in at least one group (Brown-Forsythe, p = 0.550): Mann-Whitney, which does not assume normality.
- **low**: Mann-Whitney of 'renda_mensal_dobro' by 'cancelou': p = 0.498, adjusted p = 0.757 ≥ α = 0.050: H0 is not rejected, no evidence that the groups differ (rank-biserial correlation = 0.040).
- **low**: Fisher's exact: p < 0.001, adjusted p < 0.001 < α = 0.050: H0 is rejected, 'cancelamento_confirmado' and 'cancelou' are not independent (Cramér's V = 1.000).
- **low**: chi-square: p < 0.001, adjusted p < 0.001 < α = 0.050: H0 is rejected, 'plano' and 'cancelou' are not independent (Cramér's V = 0.099).
- **low**: chi-square: p = 0.391, adjusted p = 0.522 ≥ α = 0.050: H0 is not rejected, no evidence of association between 'escolaridade' and 'cancelou' (Cramér's V = 8.01e-04).
- **low**: Mann-Whitney of 'tempo_cliente' by 'cancelou': p < 0.001, adjusted p < 0.001 < α = 0.050: H0 is rejected, the groups differ (rank-biserial correlation = 0.243).
- **low**: Mann-Whitney of 'idade' by 'cancelou': p = 0.015, adjusted p = 0.024 < α = 0.050: H0 is rejected, the groups differ (rank-biserial correlation = 0.144).
- **low**: Mann-Whitney of 'renda_mensal_dobro' by 'cancelou': p = 0.498, adjusted p = 0.523 ≥ α = 0.050: H0 is not rejected, no evidence that the groups differ (rank-biserial correlation = 0.040).
- **low**: Mann-Whitney of 'renda' by 'cancelou': p = 0.523, adjusted p = 0.523 ≥ α = 0.050: H0 is not rejected, no evidence that the groups differ (rank-biserial correlation = 0.039).


<a id="alvo"></a>

## Target variable

**Target classes**

| Class | Count | Percentage |
| --- | --- | --- |
| 0 | 1915 | 95.0% |
| 1 | 100 | 5.0% |

![Target class distribution](graficos/grafico_07.png)

**Variables ranked by association with the target**

| Rank | Variable | Type | Test | Adjusted p | Significant | Effect size | Mutual information |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | cancelamento_confirmado | binary | Fisher's exact | < 0.001 | yes | 1.000 (large) | 0.197 |
| 2 | comentario | nominal categorical | chi-square | < 0.001 | yes | 0.999 (large) | 0.197 |
| 3 | tempo_cliente | continuous numeric | Mann-Whitney | < 0.001 | yes | 0.243 (small) | 0.008 |
| 4 | idade | continuous numeric | Mann-Whitney | 0.024 | yes | 0.144 (small) | 0.003 |
| 5 | plano | nominal categorical | chi-square | < 0.001 | yes | 0.099 (negligible) | 0.006 |
| 6 | renda_mensal_dobro | continuous numeric | Mann-Whitney | 0.523 | no | 0.040 (negligible) | 0.000 |
| 7 | renda | continuous numeric | Mann-Whitney | 0.523 | no | 0.039 (negligible) | 0.000 |
| 8 | escolaridade | ordinal categorical | chi-square | 0.522 | no | 8.01e-04 (negligible) | 9.63e-04 |

![Association of variables with the target](graficos/grafico_08.png)

- **high**: The target 'cancelou' has severe imbalance (ratio = 19.150; '0' vs '1').
- **medium**: Consider SMOTE, applied to the training data only and inside cross-validation, for the minority class of 'cancelou'.
- **medium**: Use a temporal split by 'data_cadastro': train on the past and test on the future, without shuffling.
- **low**: Use class_weight='balanced' (or sample weights) when training with the target 'cancelou'.
- **low**: Consider undersampling the majority class of 'cancelou', if the data volume allows it.
- **low**: Stratify the train/test split and cross-validation by the target 'cancelou'.
- **low**: Prefer F1, PR-AUC or minority-class recall over accuracy.
- **low**: Features most associated with the target 'cancelou', after multiple-comparison correction: cancelamento_confirmado, comentario, tempo_cliente.


<a id="codificacao"></a>

## Encoding recommendations

The recommendations consider the model family: linear models.

**Encoding decision per variable**

| Variable | Type | Needs encoder | Recommended encoder | Rationale | Notes |
| --- | --- | --- | --- | --- | --- |
| id_cliente | identifier | no | drop the column | 'id_cliente' identifies records and does not generalize; it stays out of the model. | — |
| idade | continuous numeric | no | none (already numeric) | 'idade' is already numeric; only scaling and missing values need handling. | Standardize 'idade': linear models and neural networks are sensitive to scale. |
| renda | continuous numeric | no | none (already numeric) | 'renda' is already numeric; only scaling and missing values need handling. | Standardize 'renda': linear models and neural networks are sensitive to scale. |
| tempo_cliente | continuous numeric | no | none (already numeric) | 'tempo_cliente' is already numeric; only scaling and missing values need handling. | Standardize 'tempo_cliente': linear models and neural networks are sensitive to scale. |
| plano | nominal categorical | yes | OneHotEncoder | 'plano' is nominal with 3 categories (up to 10); one-hot is safe and imposes no order. | The first category of 'plano' is dropped to avoid perfect multicollinearity. New categories in 'plano' become a zero vector (or fall into infrequent) instead of raising an error. |
| escolaridade | ordinal categorical | yes | OrdinalEncoder (defined order) | 'escolaridade' has a natural order; ordinal encoding preserves it. | Values outside the order in 'escolaridade' get code -1. The ordinal coding of 'escolaridade' assumes equal distances between levels; check that this makes sense. 'escolaridade' has 4.1% missing values; impute before encoding. |
| cidade | nominal categorical | yes | TargetEncoder | 'cidade' is nominal with 60 categories (more than 50); target encoding avoids thousands of sparse columns. | New categories in 'cidade' get the global target mean. The TargetEncoder for 'cidade' is fitted with internal cross-fitting, which reduces target leakage in training. |
| pais | constant | no | drop the column | 'pais' has a single value and carries no information. | — |
| data_cadastro | datetime | yes | date component extraction | 'data_cadastro' is a date; its components (year, month, day of week) are the useful variables. | Month and day of week of 'data_cadastro' also enter as sine and cosine, so seasonality stays continuous. |
| comentario | nominal categorical | yes | OneHotEncoder | 'comentario' is nominal with 6 categories (up to 10); one-hot is safe and imposes no order. | The first category of 'comentario' is dropped to avoid perfect multicollinearity. New categories in 'comentario' become a zero vector (or fall into infrequent) instead of raising an error. |
| renda_mensal_dobro | continuous numeric | no | none (already numeric) | 'renda_mensal_dobro' is already numeric; only scaling and missing values need handling. | Standardize 'renda_mensal_dobro': linear models and neural networks are sensitive to scale. |
| cancelamento_confirmado | binary | yes | OneHotEncoder (binary, single column) | 'cancelamento_confirmado' has two categories; a single 0/1 column represents it without redundancy. | A new value in 'cancelamento_confirmado' is treated as the reference category (zero). |


<a id="imputacao"></a>

## Imputation recommendations

**Imputation strategy per variable**

| Variable | Missing | Strategy | Indicator | Rationale | Notes |
| --- | --- | --- | --- | --- | --- |
| renda | 6.3% | iterative imputation (IterativeImputer) | yes | 'renda' has 6.3% missing values tied to other numeric columns (likely MAR); iterative imputation models the column from the others. | Add the missingness indicator for 'renda': it keeps the fact that the value was absent. Fit the imputation of 'renda' on the training set only; the generated pipeline already does so. |
| escolaridade | 4.1% | most frequent (SimpleImputer) | no | 'escolaridade' has 4.1% missing values; the mode keeps the category within valid values. | — |


<a id="codigo"></a>

## Suggested preprocessing code

The file sugestao_preprocessamento.py contains the code below. Fit the preprocessor on the training data only.

```python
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
```
