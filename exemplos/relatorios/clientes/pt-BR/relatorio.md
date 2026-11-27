# Relatório de Análise Exploratória

_Gerado em 2026-11-25 16:07_ — `/home/claude/eda-auto-ds/exemplos/dados/clientes_sinteticos.csv`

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

- O dataset tem 2015 linhas e 13 colunas.
- Variável alvo: 'cancelou' (tarefa inferida: classificação binária).

Foram registrados 4 achados de severidade alta, 20 de severidade média e 100 de severidade baixa.

- **alta**: A coluna 'pais' é constante ou vazia e não traz informação. Descarte.
- **alta**: A coluna 'comentario' sozinha prevê o alvo quase perfeitamente (pontuação 1,000). Possível vazamento de dados.
- **alta**: A coluna 'cancelamento_confirmado' sozinha prevê o alvo quase perfeitamente (pontuação 1,000). Possível vazamento de dados.
- **alta**: O alvo 'cancelou' tem desbalanceamento severo (razão = 19,150; '0' contra '1').
- **média**: 15 linhas duplicadas (0,7% do dataset). Remova antes de dividir treino e teste para não vazar linhas entre as partições.
- **média**: A coluna 'cidade' tem 60 categorias distintas; um One-Hot comum geraria colunas demais.
- **média**: A coluna 'id_cliente' parece um identificador. Não use como feature.
- **média**: A coluna 'renda' tem 6,3% de valores ausentes.

Próximos passos, em ordem de prioridade:

1. Investigue e remova possível vazamento de informação do alvo: comentario, cancelamento_confirmado.
2. Remova as 15 linhas duplicadas antes de dividir treino e teste.
3. Descarte as colunas sem valor preditivo (identificadores, constantes ou excesso de ausentes): id_cliente, pais.
4. Trate os valores ausentes conforme a seção de imputação: renda, escolaridade.
5. O alvo tem desbalanceamento severo: ajuste pesos, métricas e a estratégia de validação.
6. Reduza a colinearidade (VIF alto) em: renda, renda_mensal_dobro.
7. Divida os dados com a estratégia recomendada: divisão temporal.
8. Use o arquivo sugestao_preprocessamento.py e ajuste o preprocessador somente no treino.


<a id="visao_geral"></a>

## Visão geral

**Dimensões**

| Indicador | Valor |
| --- | --- |
| Linhas | 2015 |
| Colunas | 13 |
| Memória (MB) | 0,334 |

**Tipos detectados**

| Variável | Tipo | Ausentes |
| --- | --- | --- |
| id_cliente | identificador | 0,0% |
| idade | numérica contínua | 0,0% |
| renda | numérica contínua | 6,3% |
| tempo_cliente | numérica contínua | 0,0% |
| plano | categórica nominal | 0,0% |
| escolaridade | categórica ordinal | 4,1% |
| cidade | categórica nominal | 0,0% |
| pais | constante | 0,0% |
| data_cadastro | data/hora | 0,0% |
| comentario | categórica nominal | 0,0% |
| renda_mensal_dobro | numérica contínua | 0,0% |
| cancelamento_confirmado | binária | 0,0% |
| cancelou | binária | 0,0% |


<a id="qualidade"></a>

## Qualidade dos dados

Linhas duplicadas: 15 (0,7% do total).

**Valores ausentes**

| Variável | Quantidade | Percentual | Mecanismo |
| --- | --- | --- | --- |
| renda | 127 | 6,3% | provável MAR |
| escolaridade | 82 | 4,1% | compatível com MCAR |

Teste MCAR de Little: qui-quadrado = 403,129, gl = 3, p < 0,001.

![Valores ausentes por coluna](graficos/grafico_01.png)

- **alta**: A coluna 'pais' é constante ou vazia e não traz informação. Descarte.
- **alta**: A coluna 'comentario' sozinha prevê o alvo quase perfeitamente (pontuação 1,000). Possível vazamento de dados.
- **alta**: A coluna 'cancelamento_confirmado' sozinha prevê o alvo quase perfeitamente (pontuação 1,000). Possível vazamento de dados.
- **média**: 15 linhas duplicadas (0,7% do dataset). Remova antes de dividir treino e teste para não vazar linhas entre as partições.
- **média**: A coluna 'cidade' tem 60 categorias distintas; um One-Hot comum geraria colunas demais.
- **média**: A coluna 'id_cliente' parece um identificador. Não use como feature.
- **média**: A coluna 'renda' tem 6,3% de valores ausentes.
- **média**: O teste de Little rejeita MCAR (p < 0,001): a ausência não parece totalmente aleatória.


<a id="univariada"></a>

## Análise univariada

**Variáveis numéricas**

| Variável | n | Média | Mediana | Desvio padrão | Assimetria | Curtose | Normalidade | Outliers (IQR) | Transformação | Escala |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| idade | 2015 | 41,914 | 42,000 | 11,841 | 0,164 | -0,192 | Shapiro-Wilk (p < 0,001): não | 0,3% | nenhuma | MinMaxScaler |
| renda | 1888 | 4957,274 | 4301,165 | 2731,131 | 1,847 | 5,657 | Shapiro-Wilk (p < 0,001): não | 4,6% | log | RobustScaler |
| tempo_cliente | 2015 | 23,176 | 16,000 | 23,188 | 2,073 | 6,734 | Shapiro-Wilk (p < 0,001): não | 5,9% | Yeo-Johnson | RobustScaler |
| renda_mensal_dobro | 2015 | 9937,280 | 8606,980 | 5459,805 | 1,842 | 5,589 | Shapiro-Wilk (p < 0,001): não | 4,4% | log | RobustScaler |

![Distribuição de idade](graficos/grafico_02.png)

![Distribuição de renda](graficos/grafico_03.png)

![Distribuição de tempo_cliente](graficos/grafico_04.png)

![Distribuição de renda_mensal_dobro](graficos/grafico_05.png)

**Variáveis categóricas**

| Variável | Categorias | Dominante | Entropia normalizada | Raras |
| --- | --- | --- | --- | --- |
| plano | 3 | basico (49,3%) | 0,909 | 0 |
| escolaridade | 4 | fundamental (27,0%) | 0,998 | 0 |
| cidade | 60 | cidade_44 (2,1%) | 0,997 | 1 |
| comentario | 6 | tudo certo (33,4%) | 0,723 | 0 |
| cancelamento_confirmado | 2 | nao (95,0%) | 0,285 | 0 |
| cancelou | 2 | 0 (95,0%) | 0,285 | 0 |

**Variáveis de data/hora**

| Variável | Início | Fim | Frequência | Lacunas |
| --- | --- | --- | --- | --- |
| data_cadastro | 2019-01-01 | 2020-10-28 | 8h | 0 |

**Estacionariedade (ADF)**

| Variável | Estatística | p | Estacionária |
| --- | --- | --- | --- |
| idade | -33,530 | < 0,001 | sim |
| renda | -44,444 | < 0,001 | sim |
| tempo_cliente | -43,397 | < 0,001 | sim |
| renda_mensal_dobro | -45,862 | < 0,001 | sim |

- **média**: 'idade': 7 outliers pelo IQR (0,3%) e 0 pelo MAD. Recomendação: winsorizar, limitando os valores aos limites do IQR.
- **média**: 'renda': 87 outliers pelo IQR (4,6%) e 55 pelo MAD. A assimetria explica boa parte deles; transforme a variável antes de tratá-los.
- **média**: 'tempo_cliente': 118 outliers pelo IQR (5,9%) e 84 pelo MAD. A assimetria explica boa parte deles; transforme a variável antes de tratá-los.
- **média**: 'renda_mensal_dobro': 89 outliers pelo IQR (4,4%) e 59 pelo MAD. A assimetria explica boa parte deles; transforme a variável antes de tratá-los.
- **média**: A categoria dominante de 'cancelamento_confirmado' é 'nao' (95,0% das linhas).
- **média**: A categoria dominante de 'cancelou' é '0' (95,0% das linhas).
- **baixa**: Shapiro-Wilk: p < 0,001 < α = 0,050: rejeita-se H0, a distribuição de 'idade' não é normal.
- **baixa**: Com n = 2015, o teste principal é o Shapiro-Wilk (válido até 5000 observações); os demais testes servem de confirmação.
- **baixa**: A distribuição de 'idade' é aproximadamente simétrica (assimetria = 0,164, curtose em excesso = -0,192).
- **baixa**: 'idade': nenhuma transformação necessária (assimetria = 0,164).
- **baixa**: 'idade': MinMaxScaler, pois a distribuição não é normal e quase não há outliers.
- **baixa**: Shapiro-Wilk: p < 0,001 < α = 0,050: rejeita-se H0, a distribuição de 'renda' não é normal.
- **baixa**: Com n = 1888, o teste principal é o Shapiro-Wilk (válido até 5000 observações); os demais testes servem de confirmação.
- **baixa**: A distribuição de 'renda' é assimétrica à direita (assimetria = 1,847, curtose em excesso = 5,657).
- **baixa**: 'renda': aplicar log (assimetria de 1,847 para 0,183).
- **baixa**: 'renda': RobustScaler, pois há outliers ou forte assimetria.
- **baixa**: Shapiro-Wilk: p < 0,001 < α = 0,050: rejeita-se H0, a distribuição de 'tempo_cliente' não é normal.
- **baixa**: Com n = 2015, o teste principal é o Shapiro-Wilk (válido até 5000 observações); os demais testes servem de confirmação.
- **baixa**: A distribuição de 'tempo_cliente' é assimétrica à direita (assimetria = 2,073, curtose em excesso = 6,734).
- **baixa**: 'tempo_cliente': aplicar Yeo-Johnson, que aceita valores zero e negativos (assimetria de 2,073 para -0,029).
- **baixa**: 'tempo_cliente': RobustScaler, pois há outliers ou forte assimetria.
- **baixa**: A categoria dominante de 'plano' é 'basico' (49,3% das linhas).
- **baixa**: Entropia de 'plano': 1,441 bits (0,909 da máxima possível).
- **baixa**: A categoria dominante de 'escolaridade' é 'fundamental' (27,0% das linhas).
- **baixa**: Entropia de 'escolaridade': 1,996 bits (0,998 da máxima possível).
- **baixa**: A categoria dominante de 'cidade' é 'cidade_44' (2,1% das linhas).
- **baixa**: Entropia de 'cidade': 5,889 bits (0,997 da máxima possível).
- **baixa**: 'data_cadastro' vai de 2019-01-01 a 2020-10-28 (666 dias).
- **baixa**: Features derivadas sugeridas para 'data_cadastro': ano, mes, dia_do_mes, dia_da_semana, hora, fim_de_semana, dias_desde_inicio.
- **baixa**: A distribuição por mês em 'data_cadastro' não é uniforme (p < 0,001, tamanho de efeito = 0,061).
- **baixa**: A categoria dominante de 'comentario' é 'tudo certo' (33,4% das linhas).
- **baixa**: Entropia de 'comentario': 1,868 bits (0,723 da máxima possível).
- **baixa**: Shapiro-Wilk: p < 0,001 < α = 0,050: rejeita-se H0, a distribuição de 'renda_mensal_dobro' não é normal.
- **baixa**: Com n = 2015, o teste principal é o Shapiro-Wilk (válido até 5000 observações); os demais testes servem de confirmação.
- **baixa**: A distribuição de 'renda_mensal_dobro' é assimétrica à direita (assimetria = 1,842, curtose em excesso = 5,589).
- **baixa**: 'renda_mensal_dobro': aplicar log (assimetria de 1,842 para 0,185).
- **baixa**: 'renda_mensal_dobro': RobustScaler, pois há outliers ou forte assimetria.
- **baixa**: Entropia de 'cancelamento_confirmado': 0,285 bits (0,285 da máxima possível).
- **baixa**: Entropia de 'cancelou': 0,285 bits (0,285 da máxima possível).
- **baixa**: ADF em 'idade': p < 0,001 < α = 0,050: rejeita-se H0, a série é estacionária.
- **baixa**: ADF em 'renda': p < 0,001 < α = 0,050: rejeita-se H0, a série é estacionária.
- **baixa**: ADF em 'tempo_cliente': p < 0,001 < α = 0,050: rejeita-se H0, a série é estacionária.
- **baixa**: ADF em 'renda_mensal_dobro': p < 0,001 < α = 0,050: rejeita-se H0, a série é estacionária.


<a id="bivariada"></a>

## Análise bivariada e multivariada

**Correlações entre variáveis numéricas (p ajustado)**

| Variável A | Variável B | n | Pearson | Spearman | Kendall |
| --- | --- | --- | --- | --- | --- |
| renda | renda_mensal_dobro | 1888 | 1,000 (p < 0,001) | 1,000 (p < 0,001) | 1,000 (p < 0,001) |
| idade | renda | 1888 | 0,050 (p 0,058) | 0,089 (p < 0,001) | 0,062 (p < 0,001) |
| idade | renda_mensal_dobro | 2015 | 0,050 (p 0,058) | 0,089 (p < 0,001) | 0,061 (p < 0,001) |
| renda | tempo_cliente | 1888 | -0,041 (p 0,114) | -0,028 (p 0,342) | -0,018 (p 0,356) |
| tempo_cliente | renda_mensal_dobro | 2015 | -0,033 (p 0,167) | -0,019 (p 0,474) | -0,012 (p 0,492) |
| idade | tempo_cliente | 2015 | -0,009 (p 0,698) | 0,009 (p 0,702) | 0,006 (p 0,708) |

![Matriz de correlação de Pearson](graficos/grafico_06.png)

**Associações entre variáveis categóricas**

| Variável A | Variável B | Teste | Tamanho do efeito | Magnitude | p ajustado |
| --- | --- | --- | --- | --- | --- |
| cancelamento_confirmado | cancelou | Fisher exato | 1,000 | grande | < 0,001 |
| comentario | cancelamento_confirmado | qui-quadrado | 0,999 | grande | < 0,001 |
| comentario | cancelou | qui-quadrado | 0,999 | grande | < 0,001 |
| plano | cancelamento_confirmado | qui-quadrado | 0,099 | desprezível | < 0,001 |
| plano | cancelou | qui-quadrado | 0,099 | desprezível | < 0,001 |
| plano | comentario | qui-quadrado | 0,076 | desprezível | < 0,001 |
| escolaridade | comentario | qui-quadrado | 0,018 | desprezível | 0,435 |
| escolaridade | cancelamento_confirmado | qui-quadrado | 8,01e-04 | desprezível | 0,435 |
| escolaridade | cancelou | qui-quadrado | 8,01e-04 | desprezível | 0,435 |
| plano | escolaridade | qui-quadrado | 0,000 | desprezível | 0,726 |

**Comparação de grupos**

| Numérica | Categórica | Teste | p ajustado | Tamanho do efeito | Magnitude |
| --- | --- | --- | --- | --- | --- |
| tempo_cliente | cancelamento_confirmado | Mann-Whitney | < 0,001 | correlação rank-biserial = 0,243 | pequeno |
| tempo_cliente | cancelou | Mann-Whitney | < 0,001 | correlação rank-biserial = 0,243 | pequeno |
| tempo_cliente | comentario | Kruskal-Wallis | 0,016 | eta² (Kruskal-Wallis) = 0,007 | desprezível |
| idade | cancelamento_confirmado | Mann-Whitney | 0,061 | correlação rank-biserial = 0,144 | pequeno |
| idade | cancelou | Mann-Whitney | 0,061 | correlação rank-biserial = 0,144 | pequeno |
| idade | comentario | Kruskal-Wallis | 0,244 | eta² (Kruskal-Wallis) = 0,003 | desprezível |
| tempo_cliente | plano | Kruskal-Wallis | 0,340 | eta² (Kruskal-Wallis) = 0,001 | desprezível |
| idade | plano | Kruskal-Wallis | 0,757 | eta² (Kruskal-Wallis) = 0,000 | desprezível |
| renda | comentario | Kruskal-Wallis | 0,757 | eta² (Kruskal-Wallis) = 0,000 | desprezível |
| renda | cancelamento_confirmado | Mann-Whitney | 0,757 | correlação rank-biserial = 0,039 | desprezível |
| renda | cancelou | Mann-Whitney | 0,757 | correlação rank-biserial = 0,039 | desprezível |
| renda_mensal_dobro | comentario | Kruskal-Wallis | 0,757 | eta² (Kruskal-Wallis) = 0,000 | desprezível |
| renda_mensal_dobro | cancelamento_confirmado | Mann-Whitney | 0,757 | correlação rank-biserial = 0,040 | desprezível |
| renda_mensal_dobro | cancelou | Mann-Whitney | 0,757 | correlação rank-biserial = 0,040 | desprezível |
| tempo_cliente | escolaridade | Kruskal-Wallis | 0,806 | eta² (Kruskal-Wallis) = 0,000 | desprezível |
| idade | escolaridade | Kruskal-Wallis | 0,979 | eta² (Kruskal-Wallis) = 0,000 | desprezível |
| renda | plano | Kruskal-Wallis | 0,979 | eta² (Kruskal-Wallis) = 0,000 | desprezível |
| renda | escolaridade | Kruskal-Wallis | 0,979 | eta² (Kruskal-Wallis) = 0,000 | desprezível |
| renda_mensal_dobro | plano | Kruskal-Wallis | 0,979 | eta² (Kruskal-Wallis) = 0,000 | desprezível |
| renda_mensal_dobro | escolaridade | Kruskal-Wallis | 0,979 | eta² (Kruskal-Wallis) = 0,000 | desprezível |

**Fator de inflação da variância (VIF)**

| Variável | VIF | Acima do limite |
| --- | --- | --- |
| renda | 1000000,000 | sim |
| renda_mensal_dobro | 1000000,000 | sim |
| idade | 1,003 | não |
| tempo_cliente | 1,002 | não |

Número de condição da matriz de correlação: 1537932,131.

- **média**: 'renda' e 'renda_mensal_dobro' são muito correlacionadas (Pearson = 1,000, Spearman = 1,000). Considere remover uma delas ou combiná-las.
- **média**: A tabela de 'plano' e 'comentario' tem frequências esperadas < 5, então o qui-quadrado é apenas aproximado. Considere agrupar categorias raras.
- **média**: A tabela de 'comentario' e 'cancelamento_confirmado' tem frequências esperadas < 5, então o qui-quadrado é apenas aproximado. Considere agrupar categorias raras.
- **média**: A tabela de 'comentario' e 'cancelou' tem frequências esperadas < 5, então o qui-quadrado é apenas aproximado. Considere agrupar categorias raras.
- **média**: 'renda' tem VIF = 1000000,000 (limite 10,000): multicolinearidade alta.
- **média**: 'renda_mensal_dobro' tem VIF = 1000000,000 (limite 10,000): multicolinearidade alta.
- **média**: O número de condição é 1537932,131 (> 30): há multicolinearidade entre as variáveis numéricas.
- **baixa**: qui-quadrado: p = 0,726, p ajustado = 0,726 ≥ α = 0,050: não se rejeita H0, não há evidência de associação entre 'plano' e 'escolaridade' (V de Cramér = 0,000).
- **baixa**: qui-quadrado: p < 0,001, p ajustado < 0,001 < α = 0,050: rejeita-se H0, 'plano' e 'comentario' não são independentes (V de Cramér = 0,076).
- **baixa**: qui-quadrado: p < 0,001, p ajustado < 0,001 < α = 0,050: rejeita-se H0, 'plano' e 'cancelamento_confirmado' não são independentes (V de Cramér = 0,099).
- **baixa**: qui-quadrado: p < 0,001, p ajustado < 0,001 < α = 0,050: rejeita-se H0, 'plano' e 'cancelou' não são independentes (V de Cramér = 0,099).
- **baixa**: qui-quadrado: p = 0,327, p ajustado = 0,435 ≥ α = 0,050: não se rejeita H0, não há evidência de associação entre 'escolaridade' e 'comentario' (V de Cramér = 0,018).
- **baixa**: qui-quadrado: p = 0,391, p ajustado = 0,435 ≥ α = 0,050: não se rejeita H0, não há evidência de associação entre 'escolaridade' e 'cancelamento_confirmado' (V de Cramér = 8,01e-04).
- **baixa**: qui-quadrado: p = 0,391, p ajustado = 0,435 ≥ α = 0,050: não se rejeita H0, não há evidência de associação entre 'escolaridade' e 'cancelou' (V de Cramér = 8,01e-04).
- **baixa**: qui-quadrado: p < 0,001, p ajustado < 0,001 < α = 0,050: rejeita-se H0, 'comentario' e 'cancelamento_confirmado' não são independentes (V de Cramér = 0,999).
- **baixa**: qui-quadrado: p < 0,001, p ajustado < 0,001 < α = 0,050: rejeita-se H0, 'comentario' e 'cancelou' não são independentes (V de Cramér = 0,999).
- **baixa**: Fisher exato: p < 0,001, p ajustado < 0,001 < α = 0,050: rejeita-se H0, 'cancelamento_confirmado' e 'cancelou' não são independentes (V de Cramér = 1,000).
- **baixa**: A tabela 2×2 de 'cancelamento_confirmado' e 'cancelou' tem frequências esperadas < 5: foi usado o teste exato de Fisher no lugar do qui-quadrado.
- **baixa**: 'idade' por 'plano': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,183): Kruskal-Wallis, que não assume normalidade.
- **baixa**: Kruskal-Wallis de 'idade' por 'plano': p = 0,467, p ajustado = 0,757 ≥ α = 0,050: não se rejeita H0, sem evidência de diferença entre os grupos (eta² (Kruskal-Wallis) = 0,000).
- **baixa**: 'idade' por 'escolaridade': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,736): Kruskal-Wallis, que não assume normalidade.
- **baixa**: Kruskal-Wallis de 'idade' por 'escolaridade': p = 0,960, p ajustado = 0,979 ≥ α = 0,050: não se rejeita H0, sem evidência de diferença entre os grupos (eta² (Kruskal-Wallis) = 0,000).
- **baixa**: 'idade' por 'comentario': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,566): Kruskal-Wallis, que não assume normalidade.
- **baixa**: Kruskal-Wallis de 'idade' por 'comentario': p = 0,073, p ajustado = 0,244 ≥ α = 0,050: não se rejeita H0, sem evidência de diferença entre os grupos (eta² (Kruskal-Wallis) = 0,003).
- **baixa**: 'idade' por 'cancelamento_confirmado': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,198): Mann-Whitney, que não assume normalidade.
- **baixa**: Mann-Whitney de 'idade' por 'cancelamento_confirmado': p = 0,015, p ajustado = 0,061 ≥ α = 0,050: não se rejeita H0, sem evidência de diferença entre os grupos (correlação rank-biserial = 0,144).
- **baixa**: 'idade' por 'cancelou': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,198): Mann-Whitney, que não assume normalidade.
- **baixa**: Mann-Whitney de 'idade' por 'cancelou': p = 0,015, p ajustado = 0,061 ≥ α = 0,050: não se rejeita H0, sem evidência de diferença entre os grupos (correlação rank-biserial = 0,144).
- **baixa**: 'renda' por 'plano': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,510): Kruskal-Wallis, que não assume normalidade.
- **baixa**: Kruskal-Wallis de 'renda' por 'plano': p = 0,979, p ajustado = 0,979 ≥ α = 0,050: não se rejeita H0, sem evidência de diferença entre os grupos (eta² (Kruskal-Wallis) = 0,000).
- **baixa**: 'renda' por 'escolaridade': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,992): Kruskal-Wallis, que não assume normalidade.
- **baixa**: Kruskal-Wallis de 'renda' por 'escolaridade': p = 0,819, p ajustado = 0,979 ≥ α = 0,050: não se rejeita H0, sem evidência de diferença entre os grupos (eta² (Kruskal-Wallis) = 0,000).
- **baixa**: 'renda' por 'comentario': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,389): Kruskal-Wallis, que não assume normalidade.
- **baixa**: Kruskal-Wallis de 'renda' por 'comentario': p = 0,530, p ajustado = 0,757 ≥ α = 0,050: não se rejeita H0, sem evidência de diferença entre os grupos (eta² (Kruskal-Wallis) = 0,000).
- **baixa**: 'renda' por 'cancelamento_confirmado': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,432): Mann-Whitney, que não assume normalidade.
- **baixa**: Mann-Whitney de 'renda' por 'cancelamento_confirmado': p = 0,523, p ajustado = 0,757 ≥ α = 0,050: não se rejeita H0, sem evidência de diferença entre os grupos (correlação rank-biserial = 0,039).
- **baixa**: 'renda' por 'cancelou': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,432): Mann-Whitney, que não assume normalidade.
- **baixa**: Mann-Whitney de 'renda' por 'cancelou': p = 0,523, p ajustado = 0,757 ≥ α = 0,050: não se rejeita H0, sem evidência de diferença entre os grupos (correlação rank-biserial = 0,039).
- **baixa**: 'tempo_cliente' por 'plano': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,996): Kruskal-Wallis, que não assume normalidade.
- **baixa**: Kruskal-Wallis de 'tempo_cliente' por 'plano': p = 0,119, p ajustado = 0,340 ≥ α = 0,050: não se rejeita H0, sem evidência de diferença entre os grupos (eta² (Kruskal-Wallis) = 0,001).
- **baixa**: 'tempo_cliente' por 'escolaridade': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,975): Kruskal-Wallis, que não assume normalidade.
- **baixa**: Kruskal-Wallis de 'tempo_cliente' por 'escolaridade': p = 0,604, p ajustado = 0,806 ≥ α = 0,050: não se rejeita H0, sem evidência de diferença entre os grupos (eta² (Kruskal-Wallis) = 0,000).
- **baixa**: 'tempo_cliente' por 'comentario': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,087): Kruskal-Wallis, que não assume normalidade.
- **baixa**: Kruskal-Wallis de 'tempo_cliente' por 'comentario': p = 0,002, p ajustado = 0,016 < α = 0,050: rejeita-se H0, há diferença entre os grupos (eta² (Kruskal-Wallis) = 0,007).
- **baixa**: 'tempo_cliente' por 'cancelamento_confirmado': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,021): Mann-Whitney, que não assume normalidade.
- **baixa**: Mann-Whitney de 'tempo_cliente' por 'cancelamento_confirmado': p < 0,001, p ajustado < 0,001 < α = 0,050: rejeita-se H0, há diferença entre os grupos (correlação rank-biserial = 0,243).
- **baixa**: 'tempo_cliente' por 'cancelou': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,021): Mann-Whitney, que não assume normalidade.
- **baixa**: Mann-Whitney de 'tempo_cliente' por 'cancelou': p < 0,001, p ajustado < 0,001 < α = 0,050: rejeita-se H0, há diferença entre os grupos (correlação rank-biserial = 0,243).
- **baixa**: 'renda_mensal_dobro' por 'plano': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,304): Kruskal-Wallis, que não assume normalidade.
- **baixa**: Kruskal-Wallis de 'renda_mensal_dobro' por 'plano': p = 0,886, p ajustado = 0,979 ≥ α = 0,050: não se rejeita H0, sem evidência de diferença entre os grupos (eta² (Kruskal-Wallis) = 0,000).
- **baixa**: 'renda_mensal_dobro' por 'escolaridade': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,954): Kruskal-Wallis, que não assume normalidade.
- **baixa**: Kruskal-Wallis de 'renda_mensal_dobro' por 'escolaridade': p = 0,854, p ajustado = 0,979 ≥ α = 0,050: não se rejeita H0, sem evidência de diferença entre os grupos (eta² (Kruskal-Wallis) = 0,000).
- **baixa**: 'renda_mensal_dobro' por 'comentario': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,388): Kruskal-Wallis, que não assume normalidade.
- **baixa**: Kruskal-Wallis de 'renda_mensal_dobro' por 'comentario': p = 0,514, p ajustado = 0,757 ≥ α = 0,050: não se rejeita H0, sem evidência de diferença entre os grupos (eta² (Kruskal-Wallis) = 0,000).
- **baixa**: 'renda_mensal_dobro' por 'cancelamento_confirmado': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,550): Mann-Whitney, que não assume normalidade.
- **baixa**: Mann-Whitney de 'renda_mensal_dobro' por 'cancelamento_confirmado': p = 0,498, p ajustado = 0,757 ≥ α = 0,050: não se rejeita H0, sem evidência de diferença entre os grupos (correlação rank-biserial = 0,040).
- **baixa**: 'renda_mensal_dobro' por 'cancelou': normalidade rejeitada em ao menos um grupo (Brown-Forsythe, p = 0,550): Mann-Whitney, que não assume normalidade.
- **baixa**: Mann-Whitney de 'renda_mensal_dobro' por 'cancelou': p = 0,498, p ajustado = 0,757 ≥ α = 0,050: não se rejeita H0, sem evidência de diferença entre os grupos (correlação rank-biserial = 0,040).
- **baixa**: Fisher exato: p < 0,001, p ajustado < 0,001 < α = 0,050: rejeita-se H0, 'cancelamento_confirmado' e 'cancelou' não são independentes (V de Cramér = 1,000).
- **baixa**: qui-quadrado: p < 0,001, p ajustado < 0,001 < α = 0,050: rejeita-se H0, 'plano' e 'cancelou' não são independentes (V de Cramér = 0,099).
- **baixa**: qui-quadrado: p = 0,391, p ajustado = 0,522 ≥ α = 0,050: não se rejeita H0, não há evidência de associação entre 'escolaridade' e 'cancelou' (V de Cramér = 8,01e-04).
- **baixa**: Mann-Whitney de 'tempo_cliente' por 'cancelou': p < 0,001, p ajustado < 0,001 < α = 0,050: rejeita-se H0, há diferença entre os grupos (correlação rank-biserial = 0,243).
- **baixa**: Mann-Whitney de 'idade' por 'cancelou': p = 0,015, p ajustado = 0,024 < α = 0,050: rejeita-se H0, há diferença entre os grupos (correlação rank-biserial = 0,144).
- **baixa**: Mann-Whitney de 'renda_mensal_dobro' por 'cancelou': p = 0,498, p ajustado = 0,523 ≥ α = 0,050: não se rejeita H0, sem evidência de diferença entre os grupos (correlação rank-biserial = 0,040).
- **baixa**: Mann-Whitney de 'renda' por 'cancelou': p = 0,523, p ajustado = 0,523 ≥ α = 0,050: não se rejeita H0, sem evidência de diferença entre os grupos (correlação rank-biserial = 0,039).


<a id="alvo"></a>

## Variável alvo

**Classes do alvo**

| Classe | Quantidade | Percentual |
| --- | --- | --- |
| 0 | 1915 | 95,0% |
| 1 | 100 | 5,0% |

![Distribuição das classes do alvo](graficos/grafico_07.png)

**Ranking das variáveis por associação com o alvo**

| Posição | Variável | Tipo | Teste | p ajustado | Significativo | Tamanho do efeito | Informação mútua |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | cancelamento_confirmado | binária | Fisher exato | < 0,001 | sim | 1,000 (grande) | 0,197 |
| 2 | comentario | categórica nominal | qui-quadrado | < 0,001 | sim | 0,999 (grande) | 0,197 |
| 3 | tempo_cliente | numérica contínua | Mann-Whitney | < 0,001 | sim | 0,243 (pequeno) | 0,008 |
| 4 | idade | numérica contínua | Mann-Whitney | 0,024 | sim | 0,144 (pequeno) | 0,003 |
| 5 | plano | categórica nominal | qui-quadrado | < 0,001 | sim | 0,099 (desprezível) | 0,006 |
| 6 | renda_mensal_dobro | numérica contínua | Mann-Whitney | 0,523 | não | 0,040 (desprezível) | 0,000 |
| 7 | renda | numérica contínua | Mann-Whitney | 0,523 | não | 0,039 (desprezível) | 0,000 |
| 8 | escolaridade | categórica ordinal | qui-quadrado | 0,522 | não | 8,01e-04 (desprezível) | 9,63e-04 |

![Associação das variáveis com o alvo](graficos/grafico_08.png)

- **alta**: O alvo 'cancelou' tem desbalanceamento severo (razão = 19,150; '0' contra '1').
- **média**: Avalie SMOTE, aplicado só no treino e dentro da validação cruzada, para a classe minoritária de 'cancelou'.
- **média**: Use divisão temporal por 'data_cadastro': treino no passado e teste no futuro, sem embaralhar.
- **baixa**: Use class_weight='balanced' (ou pesos por amostra) no treino com o alvo 'cancelou'.
- **baixa**: Avalie undersampling da classe majoritária de 'cancelou', se o volume de dados permitir.
- **baixa**: Estratifique a divisão treino/teste e a validação cruzada pelo alvo 'cancelou'.
- **baixa**: Prefira F1, PR-AUC ou o recall da classe minoritária no lugar da acurácia.
- **baixa**: Features mais associadas ao alvo 'cancelou', após a correção de múltiplas comparações: cancelamento_confirmado, comentario, tempo_cliente.


<a id="codificacao"></a>

## Recomendações de codificação

As recomendações consideram a família de modelos: modelos lineares.

**Decisão de codificação por variável**

| Variável | Tipo | Precisa de codificador | Codificador recomendado | Justificativa | Observações |
| --- | --- | --- | --- | --- | --- |
| id_cliente | identificador | não | descartar a coluna | 'id_cliente' identifica registros e não generaliza; não entra no modelo. | — |
| idade | numérica contínua | não | nenhum (já é numérica) | 'idade' já é numérica; basta tratar escala e valores ausentes. | Padronize 'idade': modelos lineares e redes neurais são sensíveis à escala. |
| renda | numérica contínua | não | nenhum (já é numérica) | 'renda' já é numérica; basta tratar escala e valores ausentes. | Padronize 'renda': modelos lineares e redes neurais são sensíveis à escala. |
| tempo_cliente | numérica contínua | não | nenhum (já é numérica) | 'tempo_cliente' já é numérica; basta tratar escala e valores ausentes. | Padronize 'tempo_cliente': modelos lineares e redes neurais são sensíveis à escala. |
| plano | categórica nominal | sim | OneHotEncoder | 'plano' é nominal com 3 categorias (até 10); one-hot é seguro e não impõe ordem. | A primeira categoria de 'plano' é descartada para evitar multicolinearidade perfeita. Categorias novas em 'plano' viram um vetor de zeros (ou caem em infrequentes) em vez de gerar erro. |
| escolaridade | categórica ordinal | sim | OrdinalEncoder (ordem definida) | 'escolaridade' tem ordem natural; a codificação ordinal preserva essa ordem. | Valores fora da ordem em 'escolaridade' recebem o código -1. A codificação ordinal de 'escolaridade' supõe distâncias iguais entre os níveis; confira se isso faz sentido. 'escolaridade' tem 4,1% de ausentes; imputar antes de codificar. |
| cidade | categórica nominal | sim | TargetEncoder | 'cidade' é nominal com 60 categorias (mais de 50); a codificação pelo alvo evita milhares de colunas esparsas. | Categorias novas em 'cidade' recebem a média global do alvo. O TargetEncoder de 'cidade' é ajustado com validação cruzada interna, o que reduz o vazamento do alvo no treino. |
| pais | constante | não | descartar a coluna | 'pais' tem um único valor e não carrega informação. | — |
| data_cadastro | data/hora | sim | extração de componentes de data | 'data_cadastro' é uma data; seus componentes (ano, mês, dia da semana) são as variáveis úteis. | Mês e dia da semana de 'data_cadastro' entram também como seno e cosseno, para a sazonalidade ser contínua. |
| comentario | categórica nominal | sim | OneHotEncoder | 'comentario' é nominal com 6 categorias (até 10); one-hot é seguro e não impõe ordem. | A primeira categoria de 'comentario' é descartada para evitar multicolinearidade perfeita. Categorias novas em 'comentario' viram um vetor de zeros (ou caem em infrequentes) em vez de gerar erro. |
| renda_mensal_dobro | numérica contínua | não | nenhum (já é numérica) | 'renda_mensal_dobro' já é numérica; basta tratar escala e valores ausentes. | Padronize 'renda_mensal_dobro': modelos lineares e redes neurais são sensíveis à escala. |
| cancelamento_confirmado | binária | sim | OneHotEncoder (binário, uma coluna) | 'cancelamento_confirmado' tem duas categorias; uma única coluna 0/1 representa tudo sem redundância. | Um valor novo em 'cancelamento_confirmado' é tratado como a categoria de referência (zero). |


<a id="imputacao"></a>

## Recomendações de imputação

**Estratégia de imputação por variável**

| Variável | Ausentes | Estratégia | Indicador | Justificativa | Observações |
| --- | --- | --- | --- | --- | --- |
| renda | 6,3% | imputação iterativa (IterativeImputer) | sim | 'renda' tem 6,3% de ausentes ligados a outras colunas numéricas (provável MAR); a imputação iterativa modela a coluna a partir das demais. | Adicione o indicador de ausência de 'renda': ele guarda a informação de que o valor faltava. Ajuste a imputação de 'renda' só no treino; o pipeline gerado já faz isso. |
| escolaridade | 4,1% | moda (SimpleImputer) | não | 'escolaridade' tem 4,1% de ausentes; a moda mantém a categoria dentro dos valores válidos. | — |


<a id="codigo"></a>

## Código de pré-processamento sugerido

O arquivo sugestao_preprocessamento.py contém o código abaixo. Ajuste o preprocessador somente com os dados de treino.

```python
"""Pré-processamento sugerido pelo eda-auto-ds. Revise antes de usar: ajuste o preprocessador só no treino."""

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
    """Extrai ano, mês e dia da semana de cada coluna de data."""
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
    """Imputação e codificação recomendadas para cada coluna."""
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
    """Encadeia o preprocessador e o modelo informado."""
    return Pipeline([("preprocessamento", construir_preprocessador()), ("modelo", modelo)])
```
