"""Achados: observações de qualidade e recomendações que o relatório traduz na renderização."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

SEVERIDADES = ("alta", "media", "baixa")


@dataclass
class Achado:
    chave: str
    parametros: dict = field(default_factory=dict)
    severidade: str = "media"
    coluna: str | None = None

    def como_dicionario(self) -> dict:
        return asdict(self)


def ordenar_por_severidade(achados: list[Achado]) -> list[Achado]:
    return sorted(achados, key=lambda achado: SEVERIDADES.index(achado.severidade))


def remover_duplicados(achados: list[Achado]) -> list[Achado]:
    """Descarta achados idênticos (mesma chave, coluna e parâmetros), mantendo o primeiro."""
    vistos: set[tuple] = set()
    unicos = []
    for achado in achados:
        identidade = (achado.chave, achado.coluna, repr(sorted(achado.parametros.items())))
        if identidade not in vistos:
            vistos.add(identidade)
            unicos.append(achado)
    return unicos
