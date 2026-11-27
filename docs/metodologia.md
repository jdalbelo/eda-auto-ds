# Metodologia

Este documento descreve o que o `eda-auto-ds` calcula, com qual teste e com quais limites. Os limites ficam em constantes dos módulos indicados e, quando fazem sentido para o usuário, também em `Configuracao` (veja o README). Nada aqui substitui o julgamento de quem conhece o problema: o relatório aponta, você decide.

## 1. Tipos de variável (`tipos.py`)

A detecção usa o tipo do pandas, o formato dos valores e o nome da coluna, nesta ordem de precedência:

1. `tipos_manuais` e `ordens_ordinais` da configuração vencem qualquer inferência.
2. Coluna com um único valor (ou vazia) é **constante**.
3. Datas, booleanos e texto que converte para número ou data são convertidos antes de classificar.
4. Numéricas com dois valores são **binárias**; inteiras com até `limite_discreta` valores distintos são **discretas**; as demais são **contínuas**.
5. Inteiros quase únicos (95% ou mais de valores distintos) com nome de identificador (`id`, `codigo` etc.), ou sequências inteiras totalmente únicas, são **identificadores**.
6. Texto: valores quase únicos e curtos viram identificador; longos, com muitas palavras e muitos valores distintos, viram **texto livre**; vocabulário ordinal conhecido (baixo, médio, alto etc.) vira **ordinal**; o resto é **nominal**.

**Ordem de dia e mês** (`datas.py`). Em texto como `05/03/2024` ou `05-03-24`, a ordem é decidida uma vez para a coluna inteira: algum valor acima de 12 numa das posições indica qual é o dia. Se nenhum valor decide, assume-se dia primeiro e o relatório avisa. `datas_dia_primeiro` fixa a ordem. Valores que contradizem a ordem da coluna, ou datas inexistentes, viram ausentes e são contados num achado. O script gerado lê as datas com a mesma regra.

A tarefa (`classificacao_binaria`, `multiclasse` ou `regressao`) é inferida pelo tipo e pela cardinalidade do alvo, a menos que o usuário a informe. Informar apenas `classificacao` resolve para binária ou multiclasse pela contagem de classes.

## 2. Qualidade dos dados (`qualidade.py`, `ausentes.py`)

- **Duplicatas**: linhas inteiras repetidas. O achado recomenda remover antes da divisão treino/teste, para que a mesma linha não apareça nas duas partes.
- **Inconsistências**: marcadores de ausência escritos como texto (`N/A`, `-`, `?`), espaços sobrando e o mesmo valor escrito com caixas diferentes. Colunas quase constantes (acima de `limite_quase_constante`) e colunas duplicadas também são sinalizadas.
- **Vazamento (leakage)**: cada coluna é avaliada isoladamente contra o alvo por uma árvore de decisão rasa (profundidade 6) com validação cruzada de 3 dobras. Pontuação a partir de 0,98 vira alerta de severidade alta: uma única coluna que "prevê" o alvo quase perfeitamente costuma ser derivada dele ou registrada depois do evento. Essas colunas ficam fora do script de pré-processamento; para mantê-las, liste-as em `manter_colunas_com_vazamento`. A suspeita baseada só no nome não descarta a coluna.
- **Ausentes**: contagem e percentual por coluna. O mecanismo é classificado em três níveis:
  - **MCAR**: teste de Little (qui-quadrado sobre as médias por padrão de ausência), aplicável a até 30 colunas numéricas e com ao menos dois padrões. Quando não se aplica, o relatório diz por quê (poucas colunas, matriz singular etc.).
  - **MAR provável**: a ausência de uma coluna se associa a outras colunas observadas (comparação entre linhas com e sem ausência, com tamanho de efeito mínimo de 0,1 e grupos de pelo menos 5 linhas).
  - **Ausência informativa**: a ausência se associa ao alvo. Nesse caso a imputação recomenda um indicador de ausência.

  Dados observados só permitem rejeitar MCAR; MNAR não é testável a partir deles, então o relatório trata essas classificações como indício, não como prova.

## 3. Análise univariada (`univariada.py`, `temporal.py`)

**Normalidade.** A escolha do teste depende de `n`:

| n | Testes calculados | Teste principal |
| --- | --- | --- |
| < 3 | nenhum | n/a |
| 5 a 7 | Shapiro-Wilk, Lilliefors | Shapiro-Wilk |
| 8 a 5000 | Shapiro-Wilk, D'Agostino-Pearson, Anderson-Darling, Lilliefors | Shapiro-Wilk |
| > 5000 | D'Agostino-Pearson, Anderson-Darling, Lilliefors | D'Agostino-Pearson |

Acima de 5000 observações os testes rejeitam desvios minúsculos, e o relatório marca a amostra como grande para que o Q-Q plot e a assimetria pesem mais que o p-valor. Abaixo de 30, marca a amostra como pequena (poder baixo).

**Outliers.** Regra de Tukey (1,5 × IQR) e z-score modificado com MAD (limite 3,5). O Isolation Forest é opcional (`usar_isolation_forest`). O relatório mostra a proporção, mas não remove nada.

**Transformação.** Variáveis já aproximadamente simétricas e normais não recebem transformação. Para as demais, são candidatas apenas as transformações válidas para o domínio dos dados: log, raiz quadrada e Box-Cox exigem valores positivos; log(1 + x) e raiz quadrada servem quando há zeros; Yeo-Johnson vale para qualquer sinal. Escolhe-se a mais simples (nesta ordem: log, log(1 + x), raiz quadrada, Box-Cox, Yeo-Johnson) cuja distância à normal fique perto da melhor candidata; se nenhuma reduz a distância de forma relevante, recomenda-se não transformar.

**Escala.** `RobustScaler` quando há mais de 1% de outliers ou assimetria absoluta acima de 1; `StandardScaler` quando é normal; `MinMaxScaler` nos demais casos.

**Categóricas.** Frequências, categoria dominante, entropia normalizada e categorias raras (abaixo de `limite_categoria_rara`).

**Datas.** Início, fim, frequência inferida e lacunas (intervalos maiores que 3 vezes a frequência típica). Em séries com ao menos 20 pontos, aplica-se o teste ADF (hipótese nula: raiz unitária) às colunas numéricas, em até 10 colunas.

## 4. Análise bivariada e multivariada (`bivariada.py`)

**Numérica × numérica.** Pearson (linear), Spearman e Kendall (monotônicas, robustas a outliers), todos reportados com p-valor ajustado. Contra o alvo, a correlação escolhida é Pearson quando a variável e o alvo são compatíveis com a normalidade, e Spearman caso contrário; o relatório explica a escolha.

**Categórica × categórica.** Qui-quadrado de independência; em tabela 2×2 com frequência esperada abaixo de 5, usa-se o teste exato de Fisher. A força da associação vem do **V de Cramér corrigido pelo viés**, que não infla em tabelas grandes com amostras pequenas.

**Numérica × categórica (grupos).**

| Situação | Teste |
| --- | --- |
| 2 grupos, normais, variâncias homogêneas | t de Student |
| 2 grupos, normais, variâncias diferentes | t de Welch |
| 2 grupos, sem normalidade | Mann-Whitney |
| 3+ grupos, normais, variâncias homogêneas | ANOVA |
| 3+ grupos, normais, variâncias diferentes | Welch-ANOVA |
| 3+ grupos, sem normalidade | Kruskal-Wallis |

A homogeneidade vem do teste de Levene (ou Brown-Forsythe, se algum grupo não for normal). Os grupos precisam ter ao menos 3 observações; abaixo de 10, o relatório alerta que o resultado é frágil.

**Tamanho de efeito e magnitude.** Cada teste vem com seu efeito, classificado em desprezível, pequeno, médio ou grande pelos limiares de Cohen:

| Efeito | Pequeno | Médio | Grande |
| --- | --- | --- | --- |
| d de Cohen | 0,2 | 0,5 | 0,8 |
| correlação (Pearson, Spearman, Kendall), V de Cramér, rank-biserial | 0,1 | 0,3 | 0,5 |
| eta² (e eta² de Kruskal-Wallis) | 0,01 | 0,06 | 0,14 |

**Múltiplas comparações.** Os p-valores de cada família de testes são ajustados por Benjamini-Hochberg (`fdr_bh`, o padrão: controla a taxa de falsas descobertas) ou por Bonferroni (controla a probabilidade de qualquer falso positivo; mais conservador). As conclusões usam o p ajustado.

**Tamanho da amostra.** Com `n` acima de 5000, quase tudo é "significativo": o relatório pede que se leia o tamanho de efeito. Com `n` abaixo de 30, avisa que o poder é baixo e que um p grande não prova ausência de efeito.

**Multicolinearidade.** VIF por coluna numérica (limite padrão 10) e número de condição da matriz (aviso acima de 30). Pares com correlação absoluta acima de `limite_correlacao_alta` aparecem à parte.

**Informação mútua.** Complementa a correlação ao capturar relações não lineares entre cada variável e o alvo.

## 5. Variável alvo (`analise_alvo.py`)

- **Classificação**: proporção de cada classe e razão entre a maior e a menor, em quatro níveis (balanceado, leve, moderado, severo). As recomendações incluem `class_weight`, SMOTE (só no treino e dentro da validação cruzada), undersampling, divisão estratificada e métricas como F1, PR-AUC e recall da classe minoritária. Com menos de 6 exemplos na menor classe, o SMOTE é desaconselhado.
- **Regressão**: assimetria e curtose do alvo; se for assimétrico, sugere a transformação (log, raiz, Box-Cox, Yeo-Johnson) e a inversão da previsão depois.
- **Ranking de variáveis**: para cada feature, o teste adequado ao seu tipo contra o alvo, p ajustado, tamanho de efeito e informação mútua, ordenados pela força da associação.
- **Divisão treino/teste**: temporal se há coluna de data em série; por grupo (GroupKFold) se há entidades repetidas; estratificada em classificação; estratificada em faixas (quantis) para alvo assimétrico em regressão; aleatória nos demais casos.

## 6. Codificação (`codificacao.py`)

A tabela de regras e os limites de cardinalidade estão no README. Pontos de método:

- **Família do modelo.** `linear` e `rede_neural` exigem escala, e o one-hot descarta a primeira categoria em modelos lineares (evita colinearidade perfeita com o intercepto). `arvore` dispensa escala e transformação e tolera códigos ordinais arbitrários. No modo `auto`, vale a regra dos modelos lineares.
- **Categorias desconhecidas.** One-hot: vetor de zeros (ou grupo de infrequentes). Ordinal: código -1. `TargetEncoder`: média global do alvo. Binária: categoria de referência.
- **Categorias raras.** Quando duas ou mais categorias ficam abaixo do limite, o one-hot as agrupa como infrequentes.
- **`TargetEncoder`.** Ajustado com validação cruzada interna (5 dobras, com a semente configurada), o que reduz o vazamento do alvo para dentro do treino. Em multiclasse, gera uma coluna por classe.
- **Ausentes.** A codificação supõe imputação antes; a observação de cada decisão lembra disso quando há ausentes.
- **Datas.** Ano, mês e dia da semana; fora de árvores, mês e dia da semana também entram como seno e cosseno.

## 7. Imputação (`imputacao.py`)

Regras ordenadas, a primeira que combina vence. Em resumo:

- Colunas **sem ausentes** recebem um imputador preventivo (para dados novos que cheguem com ausentes).
- Mais de 60% de ausentes: mediana (numérica) ou a categoria constante `"ausente"` (categórica), sempre com indicador de ausência. Vale reavaliar se a coluna merece ficar.
- Numérica com mecanismo **MAR provável** associado a outra coluna numérica e até 30% de ausentes: `KNNImputer` (até 2000 linhas) ou `IterativeImputer` (até `limite_linhas_testes_caros`). O bloco numérico é imputado em conjunto.
- Demais numéricas: mediana se há assimetria ou outliers, média caso contrário.
- Datas: mediana. Texto: string vazia.
- Ordinal e binária: moda. Nominal: moda se até 5% faltam e a ausência não é informativa; senão, a categoria constante `"ausente"`.
- **Indicador de ausência** (`add_indicator`): quando a ausência é informativa ou MAR provável, quando passa de 5% e nas colunas com mais de 60% faltando.

O código gerado ajusta todos os imputadores **apenas no treino**, quando você chama `fit` no pipeline.

## 8. Código de pré-processamento (`preprocessamento.py`)

O `sugestao_preprocessamento.py` é um arquivo Python comum, sem dependência do `eda-auto-ds`: um `ColumnTransformer` com um bloco por grupo de colunas (agrupadas por imputador, transformação e escalonador) e `construir_pipeline(modelo)`, que o encadeia ao seu estimador. Colunas descartadas ficam de fora (`remainder="drop"`). Os testes do repositório executam esse código nos datasets de exemplo e com dados novos contendo categorias desconhecidas e ausentes.

Limitações conhecidas:

- Transformações como log e Box-Cox são escolhidas só quando os dados de treino são positivos, mas dados novos com valores não positivos produzem `NaN` ou erro. Se isso pode acontecer na sua produção, prefira Yeo-Johnson.
- A imputação multivariada junta o bloco numérico inteiro; isso é intencional, mas pode surpreender quem customiza o pipeline.
- O dataset é analisado em amostra quando excede `limite_linhas_amostragem`; as recomendações valem para a amostra.

## 9. Robustez e reprodutibilidade (`pipeline.py`)

- Cada etapa roda isolada: uma falha vira um aviso em português no log e um achado `avisos.etapa_falhou`, e o restante do relatório segue.
- Acima de `limite_linhas_amostragem` linhas, as análises usam uma **amostra aleatória reprodutível** (`semente_aleatoria`), e o relatório informa isso no resumo.
- Testes caros respeitam `limite_linhas_testes_caros`.
- A mesma semente produz os mesmos resultados.

## 10. Textos e idiomas

Cada achado é uma chave de tradução com parâmetros; o texto só é montado ao gerar o relatório, no idioma escolhido, com o separador decimal do idioma (vírgula em pt-BR). Os textos ficam em `eda_auto_ds/idiomas/pt_BR.yaml` e `en.yaml`. Um teste garante que os dois têm as mesmas chaves e que toda chave usada no código existe. Nomes de colunas do dataset nunca são traduzidos.
