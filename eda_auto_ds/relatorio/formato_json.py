"""Serializa o resultado da análise e os textos do relatório em JSON."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eda_auto_ds.idiomas import Tradutor
from eda_auto_ds.resultado import ResultadoAnalise

NOME_ARQUIVO = "relatorio.json"
CAMPOS_BRUTOS = (
    "dimensoes",
    "amostragem",
    "tipos",
    "qualidade",
    "univariada",
    "bivariada",
    "analise_alvo",
)


def tornar_serializavel(valor: Any) -> Any:
    """Converte tipos de numpy, pandas, enums e dataclasses em estruturas JSON puras."""
    if isinstance(valor, dict):
        return {str(chave): tornar_serializavel(item) for chave, item in valor.items()}
    if isinstance(valor, (list, tuple, set)):
        return [tornar_serializavel(item) for item in valor]
    if isinstance(valor, Enum):
        return valor.value
    if is_dataclass(valor) and not isinstance(valor, type):
        return tornar_serializavel(asdict(valor))
    if isinstance(valor, np.ndarray):
        return tornar_serializavel(valor.tolist())
    if isinstance(valor, np.generic):
        return tornar_serializavel(valor.item())
    if valor is pd.NaT or valor is pd.NA:
        return None
    if isinstance(valor, (pd.Timestamp, pd.Timedelta, pd.Period)):
        return str(valor)
    if isinstance(valor, float) and not math.isfinite(valor):
        return None
    if valor is None or isinstance(valor, (bool, int, float, str)):
        return valor
    return str(valor)


def montar_json(resultado: ResultadoAnalise, documento: dict) -> dict:
    tradutor = Tradutor(resultado.configuracao.idioma)
    brutos = {campo: getattr(resultado, campo) for campo in CAMPOS_BRUTOS}
    textos_achados = [
        {
            "chave": achado.chave,
            "coluna": achado.coluna,
            "severidade": achado.severidade,
            "texto": tradutor.t(achado.chave, **achado.parametros),
        }
        for achado in resultado.achados
    ]
    secoes = [
        {
            "id": secao["id"],
            "titulo": secao["titulo"],
            "blocos": [bloco for bloco in secao["blocos"] if bloco["tipo"] != "imagem"],
        }
        for secao in documento["secoes"]
    ]
    conteudo = {
        "titulo": documento["titulo"],
        "idioma": documento["idioma"],
        "gerado_em": documento["gerado_em"],
        "origem": resultado.origem,
        "alvo": resultado.alvo,
        "tarefa": resultado.tarefa,
        "tarefa_inferida": resultado.tarefa_inferida,
        "configuracao": resultado.configuracao.model_dump(),
        "resultados": brutos,
        "achados": textos_achados,
        "codificacao": [decisao.renderizar(tradutor) for decisao in resultado.codificacao.values()],
        "imputacao": [decisao.renderizar(tradutor) for decisao in resultado.imputacao.values()],
        "secoes": secoes,
    }
    return tornar_serializavel(conteudo)


def salvar_json(resultado: ResultadoAnalise, documento: dict, pasta: Path) -> Path:
    caminho = pasta / NOME_ARQUIVO
    conteudo = montar_json(resultado, documento)
    caminho.write_text(json.dumps(conteudo, ensure_ascii=False, indent=2), encoding="utf-8")
    return caminho
