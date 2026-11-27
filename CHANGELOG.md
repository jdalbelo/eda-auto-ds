# Changelog

Formato baseado em [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/), com versionamento semântico.

## [Não lançado]

### Alterado

- Colunas com associação quase perfeita com o alvo ficam fora do script gerado (opção `manter_colunas_com_vazamento`).
- Datas ambíguas como `05/03/2024` agora são lidas como dia/mês, com aviso no relatório (opção `datas_dia_primeiro`).

### Corrigido

- O script gerado imputa `None` e `pd.NA` em colunas de texto e categóricas (quebrava com pandas anterior à 3).
- Datas `dd/mm/aaaa` deixaram de ter dia e mês trocados, na análise e no script gerado.
- `TargetEncoder` em regressão com alvo inteiro gera uma única coluna.

## [0.1.0] - 2026-11-25

Primeira versão.

### Adicionado

- Leitura de CSV, Parquet, Excel, JSON e `DataFrame`.
- Detecção de tipos: numérica contínua e discreta, binária, nominal, ordinal, data/hora, texto livre, identificador e constante.
- Qualidade: duplicatas, ausentes (MCAR de Little, MAR provável, ausência informativa), inconsistências e vazamento do alvo.
- Análise univariada: normalidade por tamanho de amostra, outliers (IQR, MAD, Isolation Forest opcional), transformação e escala recomendadas, categóricas e ADF.
- Análise bivariada: Pearson, Spearman, Kendall, qui-quadrado e Fisher com V de Cramér corrigido, comparação de grupos paramétrica e não paramétrica, VIF, número de condição, informação mútua, correção BH ou Bonferroni e tamanho de efeito.
- Análise do alvo: desbalanceamento, ranking de variáveis e estratégia de divisão treino/teste.
- Tabelas de regras de codificação e de imputação, testáveis e extensíveis, com suporte às famílias de modelo `linear`, `arvore` e `rede_neural`.
- Geração de `sugestao_preprocessamento.py` com `ColumnTransformer` e `Pipeline`.
- Relatórios em HTML autocontido, Markdown e JSON, em português e inglês, com resumo executivo e checklist priorizado.
- CLI `eda-auto-ds analisar` e API `eda_auto_ds.analisar`.
- Exemplos com o Iris e um dataset sintético de clientes, com relatórios nos dois idiomas.
- CI no GitHub Actions (Python 3.10 a 3.12): lint, tipos, testes com cobertura mínima de 85% e build.
