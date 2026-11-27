"""Geração dos relatórios (HTML, Markdown e JSON) a partir do resultado da análise."""

from __future__ import annotations

from pathlib import Path

from eda_auto_ds.preprocessamento import salvar_sugestao
from eda_auto_ds.relatorio.formato_html import salvar_html
from eda_auto_ds.relatorio.formato_json import salvar_json
from eda_auto_ds.relatorio.formato_markdown import salvar_markdown
from eda_auto_ds.relatorio.montagem import montar_documento
from eda_auto_ds.resultado import ResultadoAnalise

FORMATOS = ("html", "md", "json")
FORMATOS_COM_GRAFICOS = ("html", "md")


def gerar_relatorios(
    resultado: ResultadoAnalise,
    pasta: str | Path,
    formatos: tuple[str, ...] = FORMATOS,
) -> dict[str, Path]:
    """Grava os relatórios pedidos e a sugestão de pré-processamento na pasta."""
    desconhecidos = [formato for formato in formatos if formato not in FORMATOS]
    if desconhecidos:
        raise ValueError(
            f"formato(s) desconhecido(s): {', '.join(desconhecidos)}; use {', '.join(FORMATOS)}"
        )
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    com_graficos = any(formato in FORMATOS_COM_GRAFICOS for formato in formatos)
    documento = montar_documento(resultado, com_graficos=com_graficos)
    gravadores = {
        "html": lambda: salvar_html(documento, pasta),
        "md": lambda: salvar_markdown(documento, pasta),
        "json": lambda: salvar_json(resultado, documento, pasta),
    }
    arquivos = {formato: gravadores[formato]() for formato in formatos}
    if resultado.codigo_preprocessamento:
        arquivos["codigo"] = salvar_sugestao(resultado.codigo_preprocessamento, pasta)
    resultado.arquivos = arquivos
    return arquivos
