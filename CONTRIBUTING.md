# Como contribuir

Obrigado por querer ajudar. Este guia é curto de propósito. (English summary at the end.)

## Preparando o ambiente

```bash
git clone https://github.com/jdalbelo/eda-auto-ds.git
cd eda-auto-ds
uv sync --extra dev        # ou: python -m venv .venv && pip install -e ".[dev]"
```

Antes de abrir um PR, rode:

```bash
ruff check . && ruff format --check .
mypy eda_auto_ds
pytest --cov=eda_auto_ds
```

O CI repete esses passos em Python 3.10, 3.11 e 3.12 e exige 85% de cobertura.

## Convenções do código

- **Nomes em português do Brasil, sem acento nem cedilha**: variáveis, parâmetros, funções, métodos, classes, módulos, pastas, constantes e chaves de configuração (`ler_arquivo`, `limite_vif`, `ContextoColuna`). Nomes de APIs de terceiros ficam como são (`ColumnTransformer`, `fit_transform`). Os valores vêm das nossas variáveis em português.
- **Nomes de colunas do dataset nunca são traduzidos** nem alterados.
- Logs, mensagens de erro, docstrings e comentários em português. Docstring de 1 a 3 linhas; comentário só quando explica um porquê que o código não mostra.
- Nada de emoji, código morto ou `try/except Exception` espalhado. Trate exceções específicas, perto de onde elas acontecem.
- Type hints nas assinaturas públicas.
- Textos que o usuário lê (achados, títulos, rótulos) **não ficam no código**: vão para `eda_auto_ds/idiomas/pt_BR.yaml` e `en.yaml`, com as mesmas chaves nos dois. O teste `test_idiomas.py` confere a paridade e `test_montagem.py` confere que toda chave usada no código existe.

## Testes

- Nomes de testes, fixtures e variáveis de teste em português (`test_identificador_numerico_com_poucas_repeticoes`, `tabela_mista`).
- Cada correção de bug começa por um teste que falha.
- Fixtures compartilhadas ficam em `tests/conftest.py`.

## Adicionando uma regra de codificação ou imputação

1. Crie a `Regra` (ou `RegraImputacao`) com uma função `aplica` e uma `decidir`.
2. Acrescente as chaves `codificacao.justificativa.<nome>` (ou `imputacao.justificativa.<nome>`) nos dois YAMLs.
3. Registre com `registrar_regra(regra, antes_de="...")` (ou `registrar_regra_imputacao`) no ponto certo da ordem: a primeira regra que combina vence.
4. Cubra com um teste em `tests/test_codificacao.py` ou `tests/test_imputacao.py` e confira que o `sugestao_preprocessamento.py` continua rodando (`tests/test_exemplos.py`).

## Adicionando um idioma

Copie `eda_auto_ds/idiomas/pt_BR.yaml` para um novo arquivo, traduza os valores (nunca as chaves) e inclua o código do idioma em `IDIOMAS_SUPORTADOS` (`configuracao.py`). O teste de paridade aponta qualquer chave faltando.

## Commits e pull requests

Mensagens em português, no imperativo, seguindo Conventional Commits: `feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `ci:`. Exemplo: `fix: reconhece identificador numérico com poucas repetições`.

Prefira PRs pequenos, com uma mudança por vez. Descreva o que mudou, por quê e como você testou.

## English summary

Code identifiers (variables, functions, classes, modules, config keys) are in Brazilian Portuguese without accents; third-party API names stay in English; dataset column names are never translated. User-facing texts live in the two YAML files with identical keys. Run `ruff`, `mypy` and `pytest --cov` before opening a PR; commits follow Conventional Commits (in Portuguese). Issues and PRs in English are welcome.
