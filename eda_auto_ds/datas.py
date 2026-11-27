"""Leitura de datas em texto sem trocar dia e mês.

O `format="mixed"` do pandas decide a ordem valor por valor, o que mistura dd/mm e mm/dd
dentro da mesma coluna. Aqui a ordem é decidida uma vez, olhando a coluna inteira.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

import pandas as pd

from eda_auto_ds.achados import Achado

PADRAO_DIA_MES = (
    r"^(?P<a>\d{1,2})(?P<sep>[/-])(?P<b>\d{1,2})(?P=sep)(?P<ano>\d{4}|\d{2})(?P<resto>[ T].*)?$"
)
PROPORCAO_MINIMA_NO_PADRAO = 0.9


@dataclass(frozen=True)
class FormatoDiaMes:
    dia_primeiro: bool
    ambiguo: bool
    invalidas: int


def converter_dia_mes(serie: pd.Series, dia_primeiro: bool) -> pd.Series:
    # Esta função é copiada para o script gerado: use nela apenas `re`, `pd` e PADRAO_DIA_MES.
    texto = serie.astype("string").str.strip()
    partes = texto.str.extract(re.compile(PADRAO_DIA_MES))
    casou = partes["a"].notna()
    dia, mes = ("a", "b") if dia_primeiro else ("b", "a")
    ano = pd.to_numeric(partes["ano"], errors="coerce").astype("Int64")
    # ano com dois dígitos: 00 a 69 é 20xx, 70 a 99 é 19xx
    seculo = (ano < 70).map({True: 2000, False: 1900}, na_action="ignore")
    curto = (partes["ano"].str.len() == 2).fillna(False).astype(bool)
    ano = ano.mask(curto, ano + seculo.astype("Int64"))
    mes_valido = pd.to_numeric(partes[mes], errors="coerce").between(1, 12).fillna(False)
    iso = (
        ano.astype("string")
        + "-"
        + partes[mes].str.zfill(2)
        + "-"
        + partes[dia].str.zfill(2)
        + partes["resto"].fillna("")
    )
    # o que não segue o padrão (por exemplo, ISO) continua como veio
    iso = iso.where(mes_valido.astype(bool)).where(casou, texto)
    entrada = pd.Series(iso.to_numpy(dtype=object, na_value=None), index=serie.index)
    return pd.to_datetime(entrada, errors="coerce", format="mixed")


def detectar_formato_dia_mes(
    serie: pd.Series, preferencia: bool | None = None
) -> FormatoDiaMes | None:
    """Ordem de dia e mês de uma coluna de texto; None se ela não estiver nesse padrão."""
    if pd.api.types.is_datetime64_any_dtype(serie):
        return None
    texto = serie.dropna().astype(str).str.strip()
    if texto.empty:
        return None
    partes = texto.str.extract(re.compile(PADRAO_DIA_MES))
    if partes["a"].notna().mean() < PROPORCAO_MINIMA_NO_PADRAO:
        return None

    primeiro_acima_de_12 = int((pd.to_numeric(partes["a"], errors="coerce") > 12).sum())
    segundo_acima_de_12 = int((pd.to_numeric(partes["b"], errors="coerce") > 12).sum())
    ambiguo = False
    if preferencia is not None:
        dia_primeiro = preferencia
    elif primeiro_acima_de_12 or segundo_acima_de_12:
        dia_primeiro = primeiro_acima_de_12 >= segundo_acima_de_12
    else:
        dia_primeiro, ambiguo = True, True

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        invalidas = int(converter_dia_mes(texto, dia_primeiro).isna().sum())
    return FormatoDiaMes(dia_primeiro, ambiguo, invalidas)


def converter_datas(serie: pd.Series, formato: FormatoDiaMes | None = None) -> pd.Series:
    """Converte a coluna em datetime; detecta a ordem de dia e mês se ela não for informada."""
    if pd.api.types.is_datetime64_any_dtype(serie):
        return serie
    formato = formato or detectar_formato_dia_mes(serie)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if formato is None:
            return pd.to_datetime(serie, errors="coerce", format="mixed")
        return converter_dia_mes(serie, formato.dia_primeiro)


def gerar_achados_datas(formatos: dict[str, FormatoDiaMes]) -> list[Achado]:
    achados = []
    for coluna, formato in formatos.items():
        if formato.ambiguo:
            achados.append(Achado("achados.data_ambigua", {"coluna": coluna}, "media", coluna))
        if formato.invalidas:
            achados.append(
                Achado(
                    "achados.datas_invalidas",
                    {"coluna": coluna, "quantidade": formato.invalidas},
                    "media",
                    coluna,
                )
            )
    return achados
