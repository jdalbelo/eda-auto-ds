"""Função pública `analisar`, que executa a análise e grava os relatórios."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from eda_auto_ds.configuracao import Configuracao, carregar_configuracao
from eda_auto_ds.pipeline import executar_analise
from eda_auto_ds.relatorio import FORMATOS, gerar_relatorios
from eda_auto_ds.resultado import ResultadoAnalise


def analisar(
    origem: str | Path | pd.DataFrame,
    alvo: str | None = None,
    tarefa: str | None = None,
    saida: str | Path = "relatorios",
    idioma: str | None = None,
    familia_modelo: str | None = None,
    semente_aleatoria: int | None = None,
    configuracao: Configuracao | str | Path | None = None,
    formatos: tuple[str, ...] = FORMATOS,
) -> ResultadoAnalise:
    """Analisa os dados, grava os relatórios em `saida` e devolve o resultado completo.

    Os argumentos explícitos (idioma, família, semente) prevalecem sobre o arquivo de configuração.
    """
    sobrescritas = {
        "idioma": idioma,
        "familia_modelo": familia_modelo,
        "semente_aleatoria": semente_aleatoria,
    }
    if isinstance(configuracao, Configuracao):
        valores = configuracao.model_dump()
        valores.update({chave: valor for chave, valor in sobrescritas.items() if valor is not None})
        configuracao = Configuracao(**valores)
    else:
        configuracao = carregar_configuracao(configuracao, **sobrescritas)
    resultado = executar_analise(origem, alvo, tarefa, configuracao)
    gerar_relatorios(resultado, saida, formatos)
    return resultado
