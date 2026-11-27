"""Estrutura que reúne tudo o que a análise produziu, antes de virar relatório."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from eda_auto_ds.achados import Achado
from eda_auto_ds.codificacao import DecisaoCodificacao
from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.imputacao import DecisaoImputacao
from eda_auto_ds.tipos import Tarefa, TipoVariavel


@dataclass
class ResultadoAnalise:
    configuracao: Configuracao
    origem: str
    dimensoes: dict
    amostragem: dict
    tipos: dict[str, TipoVariavel]
    alvo: str | None
    tarefa: Tarefa
    tarefa_inferida: bool
    qualidade: dict = field(default_factory=dict)
    univariada: dict = field(default_factory=dict)
    bivariada: dict = field(default_factory=dict)
    analise_alvo: dict = field(default_factory=dict)
    codificacao: dict[str, DecisaoCodificacao] = field(default_factory=dict)
    imputacao: dict[str, DecisaoImputacao] = field(default_factory=dict)
    codigo_preprocessamento: str = ""
    achados: list[Achado] = field(default_factory=list)
    avisos: list[Achado] = field(default_factory=list)
    amostras_numericas: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    arquivos: dict[str, Path] = field(default_factory=dict)
