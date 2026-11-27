"""Configuração da análise, validada com pydantic."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

IDIOMAS_SUPORTADOS = ("pt-BR", "en")


class Configuracao(BaseModel):
    idioma: str = "pt-BR"
    nivel_significancia: float = Field(0.05, gt=0, lt=1)
    metodo_correcao: Literal["fdr_bh", "bonferroni"] = "fdr_bh"
    semente_aleatoria: int = 42
    familia_modelo: Literal["linear", "arvore", "rede_neural", "auto"] = "auto"

    limite_cardinalidade_baixa: int = Field(10, ge=2)
    limite_cardinalidade_media: int = Field(50, ge=3)
    limite_categoria_rara: float = Field(0.01, gt=0, lt=0.5)
    limite_quase_constante: float = Field(0.99, gt=0.5, le=1)
    limite_correlacao_alta: float = Field(0.9, gt=0, lt=1)
    limite_vif: float = 10.0
    limite_discreta: int = Field(20, ge=2)

    limite_linhas_amostragem: int = Field(100_000, ge=1000)
    limite_linhas_testes_caros: int = Field(20_000, ge=1000)
    usar_isolation_forest: bool = False

    ordens_ordinais: dict[str, list[str]] = Field(default_factory=dict)
    tipos_manuais: dict[str, str] = Field(default_factory=dict)
    manter_colunas_com_vazamento: list[str] = Field(default_factory=list)
    # ordem de datas como 05/03/2024; None detecta pela coluna (e assume dia primeiro se ambígua)
    datas_dia_primeiro: bool | None = None

    @field_validator("idioma")
    @classmethod
    def validar_idioma(cls, valor: str) -> str:
        if valor not in IDIOMAS_SUPORTADOS:
            raise ValueError(
                f"idioma '{valor}' não suportado; use um de {', '.join(IDIOMAS_SUPORTADOS)}"
            )
        return valor


def carregar_configuracao(caminho: str | Path | None = None, **sobrescritas) -> Configuracao:
    """Lê o YAML (se houver) e aplica as sobrescritas explícitas por cima."""
    valores: dict = {}
    if caminho is not None:
        with open(caminho, encoding="utf-8") as arquivo:
            valores = yaml.safe_load(arquivo) or {}
    valores.update({chave: valor for chave, valor in sobrescritas.items() if valor is not None})
    return Configuracao(**valores)
