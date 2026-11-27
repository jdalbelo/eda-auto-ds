"""Inferência do tipo semântico de cada coluna e da tarefa de ML."""

from __future__ import annotations

import re
from enum import Enum

import pandas as pd
from pandas.api import types as tipos_pandas

from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.datas import FormatoDiaMes, converter_datas


class TipoVariavel(str, Enum):
    NUMERICA_CONTINUA = "numerica_continua"
    NUMERICA_DISCRETA = "numerica_discreta"
    BINARIA = "binaria"
    CATEGORICA_NOMINAL = "categorica_nominal"
    CATEGORICA_ORDINAL = "categorica_ordinal"
    DATETIME = "datetime"
    TEXTO_LIVRE = "texto_livre"
    IDENTIFICADOR = "identificador"
    CONSTANTE = "constante"


class Tarefa(str, Enum):
    CLASSIFICACAO_BINARIA = "classificacao_binaria"
    MULTICLASSE = "multiclasse"
    REGRESSAO = "regressao"
    SEM_ALVO = "sem_alvo"


TIPOS_NUMERICOS = (TipoVariavel.NUMERICA_CONTINUA, TipoVariavel.NUMERICA_DISCRETA)
TIPOS_CATEGORICOS = (
    TipoVariavel.BINARIA,
    TipoVariavel.CATEGORICA_NOMINAL,
    TipoVariavel.CATEGORICA_ORDINAL,
)

# Escalas ordinais comuns, da menor para a maior. Comparadas em minúsculas e sem acento.
ORDENS_CONHECIDAS = [
    ["baixo", "medio", "alto"],
    ["baixa", "media", "alta"],
    ["muito baixo", "baixo", "medio", "alto", "muito alto"],
    ["pequeno", "medio", "grande"],
    ["ruim", "regular", "bom", "otimo"],
    ["pessimo", "ruim", "regular", "bom", "otimo"],
    ["p", "m", "g"],
    ["p", "m", "g", "gg"],
    ["pp", "p", "m", "g", "gg"],
    ["xs", "s", "m", "l", "xl"],
    ["s", "m", "l", "xl"],
    ["low", "medium", "high"],
    ["low", "mid", "high"],
    ["poor", "fair", "good", "excellent"],
    ["bad", "average", "good"],
    ["never", "sometimes", "often", "always"],
    ["nunca", "as vezes", "frequentemente", "sempre"],
]

LIMITE_RAZAO_IDENTIFICADOR = 0.95
PADRAO_NOME_ID = re.compile(r"(^id$|_id$|^id_|^cod|_cod$|codigo|uuid|chave|^key$|_key$)", re.I)


def _sem_acento(texto: str) -> str:
    tabela = str.maketrans("áàâãäéèêëíìîïóòôõöúùûüç", "aaaaaeeeeiiiiooooouuuuc")
    return texto.lower().strip().translate(tabela)


def _tentar_converter_numerico(serie: pd.Series) -> pd.Series | None:
    """Converte texto numérico ("1,5", "42") em número, se quase tudo converter."""
    if not (serie.dtype == object or tipos_pandas.is_string_dtype(serie)):
        return None
    texto = serie.dropna().astype(str).str.strip()
    # vírgula decimal só é trocada quando não há ponto na mesma célula
    com_ponto = texto.str.contains(".", regex=False)
    texto = texto.where(com_ponto, texto.str.replace(",", ".", regex=False))
    convertida = pd.to_numeric(texto, errors="coerce")
    if len(convertida) and convertida.notna().mean() >= 0.98:
        return convertida
    return None


def _parece_datetime(serie: pd.Series) -> bool:
    amostra = serie.dropna().astype(str).head(1000)
    if amostra.empty or amostra.str.contains(r"[-/:]", regex=True).mean() <= 0.9:
        return False
    return converter_datas(amostra).notna().mean() >= 0.9


def _eh_sequencia_inteira(valores: pd.Series) -> bool:
    ordenados = valores.sort_values()
    return bool((ordenados.diff().dropna() == 1).all())


def inferir_tipo_coluna(serie: pd.Series, nome: str, configuracao: Configuracao) -> TipoVariavel:
    if nome in configuracao.tipos_manuais:
        return TipoVariavel(configuracao.tipos_manuais[nome])
    if nome in configuracao.ordens_ordinais:
        return TipoVariavel.CATEGORICA_ORDINAL

    valores = serie.dropna()
    if valores.empty or valores.nunique() <= 1:
        return TipoVariavel.CONSTANTE

    if tipos_pandas.is_datetime64_any_dtype(serie):
        return TipoVariavel.DATETIME
    if tipos_pandas.is_bool_dtype(serie):
        return TipoVariavel.BINARIA

    numerica = serie if tipos_pandas.is_numeric_dtype(serie) else _tentar_converter_numerico(serie)
    if numerica is not None:
        return _tipo_numerico(numerica.dropna(), nome, configuracao)

    if _parece_datetime(serie):
        return TipoVariavel.DATETIME
    return _tipo_textual(valores.astype(str), nome)


def _tipo_numerico(valores: pd.Series, nome: str, configuracao: Configuracao) -> TipoVariavel:
    quantidade_unicos = valores.nunique()
    if quantidade_unicos == 2:
        return TipoVariavel.BINARIA

    todos_inteiros = bool((valores % 1 == 0).all())
    if todos_inteiros:
        quase_unico = quantidade_unicos >= LIMITE_RAZAO_IDENTIFICADOR * len(valores)
        if quase_unico and PADRAO_NOME_ID.search(nome):
            return TipoVariavel.IDENTIFICADOR
        if quantidade_unicos == len(valores) and _eh_sequencia_inteira(valores):
            return TipoVariavel.IDENTIFICADOR
    if todos_inteiros and quantidade_unicos <= configuracao.limite_discreta:
        return TipoVariavel.NUMERICA_DISCRETA
    return TipoVariavel.NUMERICA_CONTINUA


def _tipo_textual(valores: pd.Series, nome: str) -> TipoVariavel:
    quantidade_unicos = valores.nunique()
    if quantidade_unicos == 2:
        return TipoVariavel.BINARIA

    razao_unicos = quantidade_unicos / len(valores)
    tamanho_medio = valores.str.len().mean()
    palavras_medias = valores.str.split().str.len().mean()

    if _ordem_conhecida(valores) is not None:
        return TipoVariavel.CATEGORICA_ORDINAL
    if razao_unicos >= 0.95:
        if PADRAO_NOME_ID.search(nome) or palavras_medias <= 1.5:
            return TipoVariavel.IDENTIFICADOR
        return TipoVariavel.TEXTO_LIVRE
    if tamanho_medio > 50 or (palavras_medias > 5 and razao_unicos > 0.5):
        return TipoVariavel.TEXTO_LIVRE
    return TipoVariavel.CATEGORICA_NOMINAL


def _ordem_conhecida(valores: pd.Series) -> list[str] | None:
    categorias = {_sem_acento(valor) for valor in valores.unique()}
    if len(categorias) < 3:
        return None
    for ordem in ORDENS_CONHECIDAS:
        if categorias <= set(ordem):
            return [item for item in ordem if item in categorias]
    return None


def converter_colunas(
    tabela: pd.DataFrame,
    tipos: dict[str, TipoVariavel],
    formatos_data: dict[str, FormatoDiaMes] | None = None,
) -> pd.DataFrame:
    """Converte para número ou data as colunas que chegaram como texto mas foram inferidas assim."""
    convertida = tabela.copy()
    for coluna, tipo in tipos.items():
        serie = convertida[coluna]
        if tipo in TIPOS_NUMERICOS and not tipos_pandas.is_numeric_dtype(serie):
            numerica = _tentar_converter_numerico(serie)
            if numerica is not None:
                convertida[coluna] = numerica.reindex(serie.index)
        elif tipo == TipoVariavel.DATETIME and not tipos_pandas.is_datetime64_any_dtype(serie):
            convertida[coluna] = converter_datas(serie, (formatos_data or {}).get(coluna))
    return convertida


def inferir_tipos(tabela: pd.DataFrame, configuracao: Configuracao) -> dict[str, TipoVariavel]:
    return {
        coluna: inferir_tipo_coluna(tabela[coluna], coluna, configuracao)
        for coluna in tabela.columns
    }


def obter_ordens(
    tabela: pd.DataFrame, tipos: dict[str, TipoVariavel], configuracao: Configuracao
) -> dict[str, list]:
    """Ordem das categorias ordinais: a informada pelo usuário ou a inferida por vocabulário."""
    ordens: dict[str, list] = {}
    for coluna, tipo in tipos.items():
        if tipo != TipoVariavel.CATEGORICA_ORDINAL:
            continue
        if coluna in configuracao.ordens_ordinais:
            ordens[coluna] = list(configuracao.ordens_ordinais[coluna])
            continue
        valores = tabela[coluna].dropna().astype(str)
        ordem_normalizada = _ordem_conhecida(valores)
        if ordem_normalizada is None:
            ordens[coluna] = sorted(valores.unique())
            continue
        por_normalizado = {_sem_acento(valor): valor for valor in valores.unique()}
        ordens[coluna] = [por_normalizado[item] for item in ordem_normalizada]
    return ordens


def inferir_tarefa(
    serie_alvo: pd.Series, tipo_alvo: TipoVariavel, tarefa_informada: str | None = None
) -> tuple[Tarefa, bool]:
    """Devolve a tarefa e se ela foi inferida (True) ou informada pelo usuário (False)."""
    if tarefa_informada is not None:
        return Tarefa(tarefa_informada), False

    if tipo_alvo == TipoVariavel.BINARIA:
        return Tarefa.CLASSIFICACAO_BINARIA, True
    if tipo_alvo in (TipoVariavel.CATEGORICA_NOMINAL, TipoVariavel.CATEGORICA_ORDINAL):
        return Tarefa.MULTICLASSE, True
    if tipo_alvo == TipoVariavel.NUMERICA_DISCRETA and serie_alvo.nunique() <= 10:
        return Tarefa.MULTICLASSE, True
    return Tarefa.REGRESSAO, True
