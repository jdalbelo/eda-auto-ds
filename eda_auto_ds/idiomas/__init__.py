"""Carregamento das traduções e formatação numérica por idioma."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import yaml

PASTA_IDIOMAS = Path(__file__).parent
ARQUIVOS = {"pt-BR": "pt_BR.yaml", "en": "en.yaml"}
PARAMETROS_COM_NOME_TRADUZIDO = ("teste", "efeito_nome")


def achatar(arvore: dict, prefixo: str = "") -> dict[str, str]:
    """Transforma o YAML aninhado em chaves com ponto (`tipos.binaria`)."""
    achatado: dict[str, str] = {}
    for chave, valor in arvore.items():
        caminho = f"{prefixo}{chave}"
        if isinstance(valor, dict):
            achatado.update(achatar(valor, f"{caminho}."))
        else:
            achatado[caminho] = str(valor)
    return achatado


@cache
def carregar_textos(idioma: str) -> dict[str, str]:
    if idioma not in ARQUIVOS:
        raise ValueError(f"idioma '{idioma}' não suportado")
    with open(PASTA_IDIOMAS / ARQUIVOS[idioma], encoding="utf-8") as arquivo:
        return achatar(yaml.safe_load(arquivo))


class Tradutor:
    def __init__(self, idioma: str = "pt-BR"):
        self.idioma = idioma
        self.textos = carregar_textos(idioma)

    def t(self, chave: str, **parametros) -> str:
        """Busca o texto e preenche os parâmetros, formatando números pelo idioma."""
        modelo = self.textos[chave]
        formatados = {nome: self._formatar(nome, valor) for nome, valor in parametros.items()}
        return modelo.format(**formatados)

    def _formatar(self, nome: str, valor):
        if nome in PARAMETROS_COM_NOME_TRADUZIDO and isinstance(valor, str):
            return self.textos.get(f"nomes.{valor}", valor)
        if not isinstance(valor, float):
            return valor
        if nome in ("p_valor", "p_ajustado"):
            return self.p_valor(valor)
        return self.numero(valor, 1 if nome.startswith("percentual") else 3)

    def numero(self, valor: float, casas: int = 3) -> str:
        if valor != valor:
            return "NaN"
        if valor != 0 and abs(valor) < 10**-casas:
            texto = f"{valor:.2e}"
        else:
            texto = f"{valor:.{casas}f}"
        return texto.replace(".", ",") if self.idioma == "pt-BR" else texto

    def p_valor(self, valor: float) -> str:
        """Texto com o operador, para usar como "p {p_valor}": "= 0,034" ou "< 0,001"."""
        if valor < 0.001:
            return "< " + self.numero(0.001)
        return "= " + self.numero(valor, 3)
