# Relatório de Análise Exploratória

_Gerado em 2026-11-25 16:07_ — `/home/claude/eda-auto-ds/exemplos/dados/iris.csv`

- [Resumo executivo](#resumo_executivo)
- [Visão geral](#visao_geral)
- [Qualidade dos dados](#qualidade)
- [Análise univariada](#univariada)
- [Análise bivariada e multivariada](#bivariada)
- [Variável alvo](#alvo)
- [Recomendações de codificação](#codificacao)
- [Recomendações de imputação](#imputacao)
- [Código de pré-processamento sugerido](#codigo)

<a id="resumo_executivo"></a>

## Resumo executivo

- O dataset tem 150 linhas e 5 colunas.
- Variável alvo: 'especie' (tarefa inferida: classificação multiclasse).

Foram registrados 0 achados de severidade alta, 6 de severidade média e 35 de severidade baixa.

- **média**: 1 linhas duplicadas (0,7% do dataset). Remova antes de dividir treino e teste para não vazar linhas entre as partições.
- **média**: 'sepal_width': 4 outliers pelo IQR (2,7%) e 0 pelo MAD. Recomendação: winsorizar, limitando os valores aos limites do IQR.
- **média**: 'petal_length' e 'petal_width' são muito correlacionadas (Pearson = 0,963, Spearman = 0,938). Considere remover uma delas ou combiná-las.
- **média**: 'petal_length' tem VIF = 31,261 (limite 10,000): multicolinearidade alta.
- **média**: 'petal_width' tem VIF = 16,090 (limite 10,000): multicolinearidade alta.
- **média**: Use divisão estratificada pelo alvo 'especie' para manter a proporção das classes.

Próximos passos, em ordem de prioridade:

1. Remova as 1 linhas duplicadas antes de dividir treino e teste.
2. Reduza a colinearidade (VIF alto) em: petal_length, petal_width.
3. Divida os dados com a estratégia recomendada: divisão estratificada.
4. Use o arquivo sugestao_preprocessamento.py e ajuste o preprocessador somente no treino.


<a id="visao_geral"></a>

## Visão geral

**Dimensões**

| Indicador | Valor |
| --- | --- |
| Linhas | 150 |
| Colunas | 5 |
| Memória (MB) | 0,007 |

**Tipos detectados**

| Variável | Tipo | Ausentes |
| --- | --- | --- |
| sepal_length | numérica contínua | 0,0% |
| sepal_width | numérica contínua | 0,0% |
| petal_length | numérica contínua | 0,0% |
| petal_width | numérica contínua | 0,0% |
| especie | categórica nominal | 0,0% |


<a id="qualidade"></a>

## Qualidade dos dados

Linhas duplicadas: 1 (0,7% do total).

- **média**: 1 linhas duplicadas (0,7% do dataset). Remova antes de dividir treino e teste para não vazar linhas entre as partições.


<a id="univariada"></a>

## Análise univariada

**Variáveis numéricas**

| Variável | n | Média | Mediana | Desvio padrão | Assimetria | Curtose | Normalidade | Outliers (IQR) | Transformação | Escala |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sepal_length | 150 | 5,843 | 5,800 | 0,828 | 0,315 | -0,552 | Shapiro-Wilk (p 0,010): não | 0,0% | nenhuma | MinMaxScaler |
| sepal_width | 150 | 3,057 | 3,000 | 0,436 | 0,319 | 0,228 | Shapiro-Wilk (p 0,101): sim | 2,7% | nenhuma | RobustScaler |
| petal_length | 150 | 3,758 | 4,350 | 1,765 | -0,275 | -1,402 | Shapiro-Wilk (p < 0,001): não | 0,0% | nenhuma | MinMaxScaler |
| petal_width | 150 | 1,199 | 1,300 | 0,762 | -0,103 | -1,341 | Shapiro-Wilk (p < 0,001): não | 0,0% | nenhuma | MinMaxScaler |

![Distribuição de sepal_length](graficos/grafico_01.png)

![Distribuição de sepal_width](graficos/grafico_02.png)

![Distribuição de petal_length](graficos/grafico_03.png)

![Distribuição de petal_width](graficos/grafico_04.png)

**Variáveis categóricas**

| Variável | Categorias | Dominante | Entropia normalizada | Raras |
| --- | --- | --- | --- | --- |
| especie | 3 | setosa (33,3%) | 1,000 | 0 |

- **média**: 'sepal_width': 4 outliers pelo IQR (2,7%) e 0 pelo MAD. Recomendação: winsorizar, limitando os valores aos limites do IQR.
- **baixa**: Shapiro-Wilk: p = 0,010 < α = 0,050: rejeita-se H0, a distribuição de 'sepal_length' não é normal.
- **baixa**: Com n = 150, o teste principal é o Shapiro-Wilk (válido até 5000 observações); os demais testes servem de confirmação.
- **baixa**: A distribuição de 'sepal_length' é aproximadamente simétrica (assimetria = 0,315, curtose em excesso = -0,552).
- **baixa**: 'sepal_length': nenhum outlier pelo critério do IQR (0 pelo MAD).
- **baixa**: 'sepal_length': nenhuma transformação necessária (assimetria = 0,315).
- **baixa**: 'sepal_length': MinMaxScaler, pois a distribuição não é normal e quase não há outliers.
- **baixa**: Shapiro-Wilk: p = 0,101 ≥ α = 0,050: não se rejeita H0, não há evidência contra a normalidade de 'sepal_width'.
- **baixa**: Com n = 150, o teste principal é o Shapiro-Wilk (válido até 5000 observações); os demais testes servem de confirmação.
- **baixa**: A distribuição de 'sepal_width' é aproximadamente simétrica (assimetria = 0,319, curtose em excesso = 0,228).
- **baixa**: 'sepal_width': nenhuma transformação necessária (assimetria = 0,319).
- **baixa**: 'sepal_width': RobustScaler, pois há outliers ou forte assimetria.
- **baixa**: Shapiro-Wilk: p < 0,001 < α = 0,050: rejeita-se H0, a distribuição de 'petal_length' não é normal.
- **baixa**: Com n = 150, o teste principal é o Shapiro-Wilk (válido até 5000 observações); os demais testes servem de confirmação.
- **baixa**: A distribuição de 'petal_length' é aproximadamente simétrica (assimetria = -0,275, curtose em excesso = -1,402).
- **baixa**: 'petal_length': nenhum outlier pelo critério do IQR (0 pelo MAD).
- **baixa**: 'petal_length': nenhuma transformação necessária (assimetria = -0,275).
- **baixa**: 'petal_length': MinMaxScaler, pois a distribuição não é normal e quase não há outliers.
- **baixa**: Shapiro-Wilk: p < 0,001 < α = 0,050: rejeita-se H0, a distribuição de 'petal_width' não é normal.
- **baixa**: Com n = 150, o teste principal é o Shapiro-Wilk (válido até 5000 observações); os demais testes servem de confirmação.
- **baixa**: A distribuição de 'petal_width' é aproximadamente simétrica (assimetria = -0,103, curtose em excesso = -1,341).
- **baixa**: 'petal_width': nenhum outlier pelo critério do IQR (0 pelo MAD).
- **baixa**: 'petal_width': nenhuma transformação necessária (assimetria = -0,103).
- **baixa**: 'petal_width': MinMaxScaler, pois a distribuição não é normal e quase não há outliers.
- **baixa**: A categoria dominante de 'especie' é 'setosa' (33,3% das linhas).
- **baixa**: Entropia de 'especie': 1,585 bits (1,000 da máxima possível).


<a id="bivariada"></a>

## Análise bivariada e multivariada

**Correlações entre variáveis numéricas (p ajustado)**

| Variável A | Variável B | n | Pearson | Spearman | Kendall |
| --- | --- | --- | --- | --- | --- |
| petal_length | petal_width | 150 | 0,963 (p < 0,001) | 0,938 (p < 0,001) | 0,807 (p < 0,001) |
| sepal_length | petal_length | 150 | 0,872 (p < 0,001) | 0,882 (p < 0,001) | 0,719 (p < 0,001) |
| sepal_length | petal_width | 150 | 0,818 (p < 0,001) | 0,834 (p < 0,001) | 0,655 (p < 0,001) |
| sepal_width | petal_length | 150 | -0,428 (p < 0,001) | -0,310 (p < 0,001) | -0,186 (p 0,002) |
| sepal_width | petal_width | 150 | -0,366 (p < 0,001) | -0,289 (p < 0,001) | -0,157 (p 0,009) |
| sepal_length | sepal_width | 150 | -0,118 (p 0,152) | -0,167 (p 0,041) | -0,077 (p 0,183) |

![Matriz de correlação de Pearson](graficos/grafico_05.png)

**Comparação de grupos**

| Numérica | Categórica | Teste | p ajustado | Tamanho do efeito | Magnitude |
| --- | --- | --- | --- | --- | --- |
| petal_length | especie | Welch-ANOVA | < 0,001 | eta² = 0,941 | grande |
| petal_width | especie | Kruskal-Wallis | < 0,001 | eta² (Kruskal-Wallis) = 0,879 | grande |
| sepal_length | especie | Welch-ANOVA | < 0,001 | eta² = 0,619 | grande |
| sepal_width | especie | ANOVA | < 0,001 | eta² = 0,401 | grande |

**Fator de inflação da variância (VIF)**

| Variável | VIF | Acima do limite |
| --- | --- | --- |
| petal_length | 31,261 | sim |
| petal_width | 16,090 | sim |
| sepal_length | 7,073 | não |
| sepal_width | 2,101 | não |

Número de condição da matriz de correlação: 11,870.

- **média**: 'petal_length' e 'petal_width' são muito correlacionadas (Pearson = 0,963, Spearman = 0,938). Considere remover uma delas ou combiná-las.
- **média**: 'petal_length' tem VIF = 31,261 (limite 10,000): multicolinearidade alta.
- **média**: 'petal_width' tem VIF = 16,090 (limite 10,000): multicolinearidade alta.
- **baixa**: 'sepal_length' por 'especie': normalidade aceita em todos os grupos, mas variâncias diferentes (Levene, p < 0,001): Welch-ANOVA.
- **baixa**: Welch-ANOVA de 'sepal_length' por 'especie': p < 0,001, p ajustado < 0,001 < α = 0,050: rejeita-se H0, há diferença entre os grupos (eta² = 0,619).
- **baixa**: 'sepal_width' por 'especie': normalidade aceita em todos os grupos e variâncias homogêneas (Levene, p = 0,550): ANOVA.
- **baixa**: ANOVA de 'sepal_width' por 'especie': p < 0,001, p ajustado < 0,001 < α = 0,050: rejeita-se H0, há diferença entre os grupos (eta² = 0,401).
- **baixa**: 'petal_length' por 'especie': normalidade aceita em todos os grupos, mas variâncias diferentes (Levene, p < 0,001): Welch-ANOVA.
- **baixa**: Welch-ANOVA de 'petal_length' por 'especie': p < 0,001, p ajustado < 0,001 < α = 0,050: rejeita-se H0, há diferença entre os grupos (eta² = 0,941).
- **baixa**: 'petal_width' por 'especie': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p < 0,001): Kruskal-Wallis, que não assume normalidade.
- **baixa**: Kruskal-Wallis de 'petal_width' por 'especie': p < 0,001, p ajustado < 0,001 < α = 0,050: rejeita-se H0, há diferença entre os grupos (eta² (Kruskal-Wallis) = 0,879).


<a id="alvo"></a>

## Variável alvo

**Classes do alvo**

| Classe | Quantidade | Percentual |
| --- | --- | --- |
| setosa | 50 | 33,3% |
| versicolor | 50 | 33,3% |
| virginica | 50 | 33,3% |

![Distribuição das classes do alvo](graficos/grafico_06.png)

**Ranking das variáveis por associação com o alvo**

| Posição | Variável | Tipo | Teste | p ajustado | Significativo | Tamanho do efeito | Informação mútua |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | petal_length | numérica contínua | Welch-ANOVA | < 0,001 | sim | 0,941 (grande) | 0,993 |
| 2 | petal_width | numérica contínua | Kruskal-Wallis | < 0,001 | sim | 0,879 (grande) | 0,986 |
| 3 | sepal_length | numérica contínua | Welch-ANOVA | < 0,001 | sim | 0,619 (grande) | 0,511 |
| 4 | sepal_width | numérica contínua | ANOVA | < 0,001 | sim | 0,401 (grande) | 0,299 |

![Associação das variáveis com o alvo](graficos/grafico_07.png)

- **média**: Use divisão estratificada pelo alvo 'especie' para manter a proporção das classes.
- **baixa**: O alvo 'especie' é balanceado (razão entre a maior e a menor classe = 1,000; 'setosa' contra 'virginica').
- **baixa**: Features mais associadas ao alvo 'especie', após a correção de múltiplas comparações: petal_length, petal_width, sepal_length.


<a id="codificacao"></a>

## Recomendações de codificação

As recomendações consideram a família de modelos: modelos lineares.

**Decisão de codificação por variável**

| Variável | Tipo | Precisa de codificador | Codificador recomendado | Justificativa | Observações |
| --- | --- | --- | --- | --- | --- |
| sepal_length | numérica contínua | não | nenhum (já é numérica) | 'sepal_length' já é numérica; basta tratar escala e valores ausentes. | Padronize 'sepal_length': modelos lineares e redes neurais são sensíveis à escala. |
| sepal_width | numérica contínua | não | nenhum (já é numérica) | 'sepal_width' já é numérica; basta tratar escala e valores ausentes. | Padronize 'sepal_width': modelos lineares e redes neurais são sensíveis à escala. |
| petal_length | numérica contínua | não | nenhum (já é numérica) | 'petal_length' já é numérica; basta tratar escala e valores ausentes. | Padronize 'petal_length': modelos lineares e redes neurais são sensíveis à escala. |
| petal_width | numérica contínua | não | nenhum (já é numérica) | 'petal_width' já é numérica; basta tratar escala e valores ausentes. | Padronize 'petal_width': modelos lineares e redes neurais são sensíveis à escala. |


<a id="imputacao"></a>

## Recomendações de imputação

Nenhuma coluna tem valores ausentes; o pipeline mantém apenas imputadores preventivos.


<a id="codigo"></a>

## Código de pré-processamento sugerido

O arquivo sugestao_preprocessamento.py contém o código abaixo. Ajuste o preprocessador somente com os dados de treino.

```python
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
```
