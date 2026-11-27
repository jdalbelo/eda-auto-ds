"""Leitura de arquivos, amostragem e limpeza de marcadores de ausência."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

EXTENSOES_SUPORTADAS = (".csv", ".tsv", ".txt", ".parquet", ".xlsx", ".xls", ".json")

# Textos que aparecem no lugar de NaN em dados reais.
TOKENS_AUSENTES = frozenset(
    {"", "n/a", "na", "n.a.", "nan", "?", "-", "--", "nulo", "null", "none", "ausente", "missing"}
)


def carregar_tabela(origem: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Lê um arquivo (CSV, Parquet, Excel ou JSON) ou devolve uma cópia do DataFrame."""
    if isinstance(origem, pd.DataFrame):
        return origem.copy()

    caminho = Path(origem)
    if not caminho.exists():
        raise FileNotFoundError(f"arquivo não encontrado: {caminho}")

    extensao = caminho.suffix.lower()
    if extensao in (".csv", ".tsv", ".txt"):
        return pd.read_csv(caminho, sep=_detectar_separador(caminho), encoding_errors="replace")
    if extensao == ".parquet":
        return pd.read_parquet(caminho)
    if extensao in (".xlsx", ".xls"):
        return pd.read_excel(caminho)
    if extensao == ".json":
        return pd.read_json(caminho)
    raise ValueError(
        f"formato '{extensao}' não suportado; use um de {', '.join(EXTENSOES_SUPORTADAS)}"
    )


def _detectar_separador(caminho: Path) -> str:
    with open(caminho, encoding="utf-8", errors="replace") as arquivo:
        primeira_linha = arquivo.readline()
    candidatos = [",", ";", "\t", "|"]
    return max(candidatos, key=primeira_linha.count)


def amostrar(
    tabela: pd.DataFrame, limite_linhas: int, semente_aleatoria: int
) -> tuple[pd.DataFrame, bool]:
    """Devolve a tabela (ou uma amostra dela) e se houve amostragem."""
    if len(tabela) <= limite_linhas:
        return tabela, False
    return tabela.sample(n=limite_linhas, random_state=semente_aleatoria), True


def substituir_tokens_ausentes(tabela: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Troca marcadores como "N/A" e "?" por NaN e conta quantos foram trocados por coluna."""
    tabela_limpa = tabela.copy()
    contagem_por_coluna: dict[str, int] = {}
    for coluna in tabela_limpa.select_dtypes(include=["object", "string"]).columns:
        eh_token = tabela_limpa[coluna].map(
            lambda valor: isinstance(valor, str) and valor.strip().lower() in TOKENS_AUSENTES
        )
        if eh_token.any():
            contagem_por_coluna[coluna] = int(eh_token.sum())
            tabela_limpa.loc[eh_token, coluna] = pd.NA
    return tabela_limpa, contagem_por_coluna
