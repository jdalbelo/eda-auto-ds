"""Gera o relatório em HTML autocontido (CSS, JavaScript e gráficos embutidos)."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from eda_auto_ds.idiomas import Tradutor

NOME_ARQUIVO = "relatorio.html"
NOME_MODELO = "relatorio.html.j2"
PASTA_MODELOS = Path(__file__).parent / "modelos"


def renderizar_html(documento: dict) -> str:
    ambiente = Environment(
        loader=FileSystemLoader(PASTA_MODELOS),
        autoescape=select_autoescape(["html", "j2"]),
    )
    rotulo_indice = Tradutor(documento["idioma"]).t("geral.indice")
    return ambiente.get_template(NOME_MODELO).render(
        documento=documento, rotulo_indice=rotulo_indice
    )


def salvar_html(documento: dict, pasta: Path) -> Path:
    caminho = pasta / NOME_ARQUIVO
    caminho.write_text(renderizar_html(documento), encoding="utf-8")
    return caminho
