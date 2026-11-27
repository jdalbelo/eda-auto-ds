# eda-auto-ds

[Português](#português) · [English](#english)

---

## Português

Você tem um CSV novo, um alvo e pouca paciência para repetir o mesmo roteiro de EDA em todo projeto. O `eda-auto-ds` roda esse roteiro por você: detecta o tipo de cada coluna, checa a qualidade dos dados, escolhe os testes estatísticos adequados, explica o porquê de cada escolha e diz, coluna por coluna, **se ela precisa de codificador e qual usar**. No fim, entrega um `sugestao_preprocessamento.py` com um `ColumnTransformer` + `Pipeline` pronto para rodar.

### O que ele faz

- **Tipos de variável**: numérica contínua e discreta, binária, nominal, ordinal, data/hora, texto livre, identificador e constante.
- **Qualidade**: duplicatas, ausentes (teste de Little para MCAR, indício de MAR e de ausência informativa), inconsistências e possível vazamento do alvo.
- **Univariada**: normalidade com o teste certo para o tamanho da amostra, outliers (IQR, MAD e, se quiser, Isolation Forest), transformação e escala recomendadas, estatísticas de categóricas e estacionariedade (ADF) em séries temporais.
- **Bivariada**: Pearson, Spearman e Kendall; qui-quadrado ou Fisher com V de Cramér corrigido; escolha automática entre teste paramétrico e não paramétrico (com a justificativa); VIF e número de condição; informação mútua; correção para múltiplas comparações (BH por padrão, ou Bonferroni); tamanho de efeito; avisos para amostras muito grandes ou muito pequenas.
- **Alvo**: desbalanceamento, relação de cada variável com o alvo e estratégia de divisão treino/teste.
- **Codificação e imputação** por coluna, com regras que você pode testar e estender (veja abaixo).
- **Relatórios** em HTML (autocontido, com índice, gráficos e tabelas ordenáveis), Markdown e JSON, em português ou inglês.

### Instalação

```bash
pip install eda-auto-ds
```

Para desenvolver:

```bash
git clone https://github.com/jdalbelo/eda-auto-ds.git
cd eda-auto-ds
uv sync --extra dev        # ou: pip install -e ".[dev]"
```

Requer Python 3.10 ou superior.

### Uso rápido

Pela linha de comando:

```bash
eda-auto-ds analisar dados.csv --alvo y --tarefa classificacao --idioma pt-BR --saida relatorios/
```

Pela API:

```python
from eda_auto_ds import analisar

resultado = analisar(
    "dados.csv", alvo="y", tarefa="classificacao", idioma="pt-BR", saida="relatorios/"
)
```

`analisar` também aceita um `DataFrame`. Arquivos aceitos: CSV, Parquet, Excel e JSON.

Opções da CLI:

| Opção | Para que serve |
| --- | --- |
| `--alvo`, `-a` | coluna alvo (sem ela, as análises supervisionadas são puladas) |
| `--tarefa`, `-t` | `classificacao`, `classificacao_binaria`, `multiclasse` ou `regressao` (padrão: inferida) |
| `--idioma`, `-i` | `pt-BR` ou `en` |
| `--familia-modelo` | `linear`, `arvore`, `rede_neural` ou `auto` (ajusta as recomendações de codificação e escala) |
| `--saida`, `-s` | pasta de saída (padrão `relatorios/`) |
| `--formatos`, `-f` | `html,md,json` (padrão: os três) |
| `--configuracao`, `-c` | YAML com limites e opções (veja Configuração) |
| `--semente` | semente aleatória, para resultados reprodutíveis |

### O que sai

```text
relatorios/
├── relatorio.html                 # relatório completo, abre em qualquer navegador
├── relatorio.md
├── relatorio.json                 # resultados brutos + textos
├── graficos/                      # PNGs usados no Markdown
└── sugestao_preprocessamento.py   # ColumnTransformer + Pipeline
```

O relatório abre com um resumo executivo: contagem de achados por severidade, os pontos de atenção e um checklist priorizado. Exemplo (dataset sintético de clientes, `exemplos/relatorios/clientes/pt-BR/relatorio.md`):

```text
Próximos passos, em ordem de prioridade:

1. Investigue e remova possível vazamento de informação do alvo: comentario, cancelamento_confirmado.
2. Remova as 15 linhas duplicadas antes de dividir treino e teste.
3. Descarte as colunas sem valor preditivo (identificadores, constantes ou excesso de ausentes): id_cliente, pais.
4. Trate os valores ausentes conforme a seção de imputação: renda, escolaridade.
5. O alvo tem desbalanceamento severo: ajuste pesos, métricas e a estratégia de validação.
...
```

Os relatórios completos do Iris e do dataset sintético, nos dois idiomas, estão em [`exemplos/relatorios/`](exemplos/relatorios). Um notebook curto está em [`exemplos/demonstracao.ipynb`](exemplos/demonstracao.ipynb).

### Regras de codificação

A decisão de codificação vem de uma tabela de regras ordenada (`REGRAS` em `eda_auto_ds/codificacao.py`): a primeira regra que combina com a coluna vence. Cada decisão traz `precisa_codificador`, `codificador_recomendado`, `justificativa` e `observacoes` (tratamento de categorias desconhecidas e de ausentes, necessidade de escala etc.).

| Regra | Quando se aplica | Codificador |
| --- | --- | --- |
| `vazamento` | prevê o alvo quase perfeitamente sozinha | descartar (veja `manter_colunas_com_vazamento`) |
| `identificador` | identifica registros | descartar |
| `constante` | um único valor | descartar |
| `numerica` | já é número | nenhum (só escala e imputação) |
| `binaria_numerica` / `binaria` | duas categorias | já em 0/1 / `OneHotEncoder(drop="if_binary")` |
| `ordinal` | ordem natural conhecida | `OrdinalEncoder` com a ordem explícita |
| `nominal_baixa` | até 10 categorias | `OneHotEncoder` (remove a primeira categoria em modelos lineares; agrupa categorias raras) |
| `nominal_media_alvo` | 11 a 50 categorias, modelo linear ou rede neural, com alvo | `TargetEncoder` (validação cruzada interna) |
| `nominal_media_arvore` | 11 a 50 categorias, modelo de árvore | `OrdinalEncoder` de ordem arbitrária |
| `nominal_media_sem_alvo` | 11 a 50 categorias, sem alvo | `OneHotEncoder` |
| `nominal_alta` | mais de 50 categorias, com alvo | `TargetEncoder` |
| `nominal_alta_sem_alvo` | mais de 50 categorias, sem alvo | `OrdinalEncoder` de ordem arbitrária |
| `datetime` | data/hora | ano, mês, dia da semana (e seno/cosseno fora de árvores) |
| `texto` | texto livre | `TfidfVectorizer` |

Para acrescentar uma regra, registre-a antes de outra:

```python
from eda_auto_ds.codificacao import Regra, registrar_regra

registrar_regra(minha_regra, antes_de="nominal_baixa")
```

A recomendação de imputação por coluna segue o mesmo desenho (`REGRAS_IMPUTACAO` em `eda_auto_ds/imputacao.py`): mediana, média, moda, constante, KNN ou iterativa, com indicador de ausência quando a ausência é informativa.

### Configuração

Um arquivo YAML (passado em `--configuracao` ou em `analisar(configuracao=...)`) sobrescreve os padrões. Argumentos explícitos (`--idioma`, `--semente`, `--familia-modelo`) valem mais do que o arquivo.

```yaml
idioma: pt-BR
nivel_significancia: 0.05
metodo_correcao: fdr_bh          # ou bonferroni
semente_aleatoria: 42
familia_modelo: auto
limite_cardinalidade_baixa: 10   # até aqui, one-hot
limite_cardinalidade_media: 50   # acima disso, codificação pelo alvo
limite_categoria_rara: 0.01
limite_correlacao_alta: 0.9
limite_vif: 10
limite_linhas_amostragem: 100000 # acima disso, a análise usa uma amostra reprodutível
usar_isolation_forest: false
ordens_ordinais:
  escolaridade: [fundamental, medio, superior, pos]
tipos_manuais:
  codigo_postal: categorica_nominal
manter_colunas_com_vazamento: []  # colunas suspeitas que você confirmou existirem na previsão
datas_dia_primeiro: null          # true = dd/mm, false = mm/dd, null = detecta por coluna
```

### Testes

```bash
pytest --cov=eda_auto_ds
```

| Arquivo | O que cobre |
| --- | --- |
| `test_tipos.py`, `test_carregamento.py` | detecção de tipos e tarefa, leitura de CSV, Parquet, Excel e JSON |
| `test_qualidade.py`, `test_ausentes.py` | duplicatas, inconsistências, vazamento, MCAR, MAR e ausência informativa |
| `test_univariada.py`, `test_temporal.py`, `test_estatistica.py` | normalidade, outliers, transformações, ADF, tamanho de efeito |
| `test_bivariada.py`, `test_analise_alvo.py` | correlações, associações, grupos, VIF, correção de p, alvo e divisão |
| `test_codificacao.py`, `test_imputacao.py` | tabelas de regras de codificação e imputação |
| `test_preprocessamento.py`, `test_exemplos.py` | o `sugestao_preprocessamento.py` gerado ajusta e prediz, inclusive nos exemplos |
| `test_pipeline.py`, `test_achados.py` | orquestração, falha isolada por etapa e achados sem duplicatas |
| `test_montagem.py`, `test_relatorio.py`, `test_cli.py` | documento do relatório, HTML/Markdown/JSON, CLI e API |
| `test_idiomas.py`, `test_configuracao.py` | paridade de chaves pt-BR e en, validação da configuração |

A cobertura exigida pelo CI é de 85% (hoje, acima de 95%). Lint e formatação com `ruff`, tipos com `mypy`.

### Roadmap

- Relatório em PDF.
- Mais regras de codificação (hashing para cardinalidade muito alta, embeddings).
- Séries temporais: sazonalidade e decomposição.
- Análise de imagens e de texto além do TF-IDF.
- Idiomas adicionais (basta um novo YAML em `eda_auto_ds/idiomas/`).

Contribuições são bem-vindas: veja [CONTRIBUTING.md](CONTRIBUTING.md). A metodologia, com os testes e os limites usados, está em [docs/metodologia.md](docs/metodologia.md).

---

## English

You have a new CSV, a target column and little patience for rerunning the same EDA routine on every project. `eda-auto-ds` runs it for you: it detects each column's type, checks data quality, picks the right statistical tests, explains why, and tells you, column by column, **whether it needs an encoder and which one to use**. In the end it hands you a `sugestao_preprocessamento.py` with a ready-to-run `ColumnTransformer` + `Pipeline`.

The code base is written in Brazilian Portuguese (identifiers, logs, docstrings); reports can be generated in Portuguese or English with `--idioma en`.

### What it does

- **Variable types**: continuous and discrete numeric, binary, nominal, ordinal, datetime, free text, identifier and constant.
- **Quality**: duplicates, missing values (Little's MCAR test, MAR hints, informative missingness), inconsistencies and possible target leakage.
- **Univariate**: normality tests chosen by sample size, outliers (IQR, MAD and optional Isolation Forest), recommended transformation and scaler, categorical statistics and stationarity (ADF) for time series.
- **Bivariate**: Pearson, Spearman and Kendall; chi-square or Fisher with bias-corrected Cramér's V; automatic parametric vs non-parametric choice (with the rationale); VIF and condition number; mutual information; multiple-comparison correction (BH by default, or Bonferroni); effect sizes; warnings for very large or very small samples.
- **Target**: class imbalance, feature-to-target relations and a train/test split strategy.
- **Encoding and imputation** per column, using rule tables you can test and extend.
- **Reports** as HTML (self-contained, with index, charts and sortable tables), Markdown and JSON.

### Installation

```bash
pip install eda-auto-ds
```

For development:

```bash
git clone https://github.com/jdalbelo/eda-auto-ds.git
cd eda-auto-ds
uv sync --extra dev        # or: pip install -e ".[dev]"
```

Requires Python 3.10 or newer.

### Quick start

Command line:

```bash
eda-auto-ds analisar data.csv --alvo y --tarefa classificacao --idioma en --saida reports/
```

Python API:

```python
from eda_auto_ds import analisar

result = analisar("data.csv", alvo="y", tarefa="classificacao", idioma="en", saida="reports/")
```

`analisar` also accepts a `DataFrame`. Supported files: CSV, Parquet, Excel and JSON. Command and parameter names are in Portuguese on purpose (`analisar` = analyze, `alvo` = target, `tarefa` = task, `idioma` = language, `saida` = output); the dataset's own column names are never translated.

| Option | Purpose |
| --- | --- |
| `--alvo`, `-a` | target column (without it, supervised analyses are skipped) |
| `--tarefa`, `-t` | `classificacao`, `classificacao_binaria`, `multiclasse` or `regressao` (default: inferred) |
| `--idioma`, `-i` | `pt-BR` or `en` |
| `--familia-modelo` | `linear`, `arvore` (tree), `rede_neural` (neural network) or `auto` |
| `--saida`, `-s` | output folder (default `relatorios/`) |
| `--formatos`, `-f` | `html,md,json` (default: all three) |
| `--configuracao`, `-c` | YAML file with limits and options |
| `--semente` | random seed for reproducible results |

### Output

```text
reports/
├── relatorio.html                 # full report, opens in any browser
├── relatorio.md
├── relatorio.json                 # raw results + texts
├── graficos/                      # PNGs used by the Markdown report
└── sugestao_preprocessamento.py   # ColumnTransformer + Pipeline
```

The report opens with an executive summary: finding counts by severity, the points that need attention and a prioritized checklist. Full reports for Iris and for a synthetic customer dataset, in both languages, live in [`exemplos/relatorios/`](exemplos/relatorios), and a short notebook is in [`exemplos/demonstracao.ipynb`](exemplos/demonstracao.ipynb).

### Encoding rules

Encoding decisions come from an ordered rule table (`REGRAS` in `eda_auto_ds/codificacao.py`); the first matching rule wins. Each decision carries `precisa_codificador` (needs encoder), `codificador_recomendado` (recommended encoder), `justificativa` (rationale) and `observacoes` (notes on unknown categories, missing values, scaling and so on).

| Rule | Applies when | Encoder |
| --- | --- | --- |
| `vazamento` | almost perfectly predicts the target on its own | drop (see `manter_colunas_com_vazamento`) |
| `identificador` | identifies records | drop |
| `constante` | single value | drop |
| `numerica` | already numeric | none (scaling and imputation only) |
| `binaria_numerica` / `binaria` | two categories | already 0/1 / `OneHotEncoder(drop="if_binary")` |
| `ordinal` | known natural order | `OrdinalEncoder` with explicit order |
| `nominal_baixa` | up to 10 categories | `OneHotEncoder` (drops first category for linear models; groups rare categories) |
| `nominal_media_alvo` | 11 to 50 categories, linear or neural model, with target | `TargetEncoder` (internal cross-fitting) |
| `nominal_media_arvore` | 11 to 50 categories, tree model | arbitrary-order `OrdinalEncoder` |
| `nominal_media_sem_alvo` | 11 to 50 categories, no target | `OneHotEncoder` |
| `nominal_alta` | more than 50 categories, with target | `TargetEncoder` |
| `nominal_alta_sem_alvo` | more than 50 categories, no target | arbitrary-order `OrdinalEncoder` |
| `datetime` | datetime | year, month, weekday (plus sine/cosine outside trees) |
| `texto` | free text | `TfidfVectorizer` |

To add a rule, register it before an existing one:

```python
from eda_auto_ds.codificacao import Regra, registrar_regra

registrar_regra(my_rule, antes_de="nominal_baixa")
```

Per-column imputation recommendations work the same way (`REGRAS_IMPUTACAO` in `eda_auto_ds/imputacao.py`): median, mean, mode, constant, KNN or iterative, with a missingness indicator when the absence is informative.

### Configuration

A YAML file (`--configuracao` or `analisar(configuracao=...)`) overrides the defaults; explicit arguments (`--idioma`, `--semente`, `--familia-modelo`) take precedence over the file. See the Portuguese section above for a full example; the keys are the same.

### Tests

```bash
pytest --cov=eda_auto_ds
```

The suite covers type detection, quality checks, univariate and bivariate analyses, the encoding and imputation rule tables, the generated preprocessing script (fitted and used for prediction on both example datasets), the three report formats, the CLI and translation key parity between pt-BR and en. CI requires 85% coverage (currently above 95%) and runs `ruff` and `mypy`.

### Roadmap

- PDF report.
- More encoding rules (hashing for very high cardinality, embeddings).
- Time series: seasonality and decomposition.
- Image analysis and text analysis beyond TF-IDF.
- More languages (just add a YAML file to `eda_auto_ds/idiomas/`).

Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). The methodology, with the tests and thresholds in use, is in [docs/metodologia.md](docs/metodologia.md) (Portuguese).

## Licença / License

MIT, see [LICENSE](LICENSE).
