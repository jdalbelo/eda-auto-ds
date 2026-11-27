"""Gera o relatório em Markdown, com os gráficos salvos na pasta graficos/."""

from __future__ import annotations

import base64
from pathlib import Path

NOME_ARQUIVO = "relatorio.md"
PASTA_GRAFICOS = "graficos"


def _celula(texto: str) -> str:
    return str(texto).replace("|", "\\|").replace("\n", " ")


def _tabela(bloco: dict) -> list[str]:
    cabecalho = "| " + " | ".join(_celula(c) for c in bloco["colunas"]) + " |"
    separador = "|" + "|".join(" --- " for _ in bloco["colunas"]) + "|"
    linhas = ["| " + " | ".join(_celula(c) for c in linha) + " |" for linha in bloco["linhas"]]
    return [f"**{bloco['titulo']}**", "", cabecalho, separador, *linhas]


def _achados(bloco: dict) -> list[str]:
    return [f"- **{item['rotulo']}**: {item['texto']}" for item in bloco["itens"]]


def _lista(bloco: dict) -> list[str]:
    if bloco["ordenada"]:
        return [f"{posicao}. {item}" for posicao, item in enumerate(bloco["itens"], start=1)]
    return [f"- {item}" for item in bloco["itens"]]


def renderizar_markdown(documento: dict) -> tuple[str, dict[str, bytes]]:
    """Devolve o texto do relatório e os gráficos (nome do arquivo → bytes PNG)."""
    imagens: dict[str, bytes] = {}
    linhas = [
        f"# {documento['titulo']}",
        "",
        f"_{documento['gerado_em']}_ — `{documento['origem']}`",
        "",
    ]
    linhas += [f"- [{item['titulo']}](#{item['id']})" for item in documento["indice"]]
    for secao in documento["secoes"]:
        linhas += ["", f'<a id="{secao["id"]}"></a>', "", f"## {secao['titulo']}", ""]
        for bloco in secao["blocos"]:
            tipo = bloco["tipo"]
            if tipo == "paragrafo":
                linhas.append(bloco["texto"])
            elif tipo == "lista":
                linhas += _lista(bloco)
            elif tipo == "tabela":
                linhas += _tabela(bloco)
            elif tipo == "achados":
                linhas += _achados(bloco)
            elif tipo == "codigo":
                linhas += ["```python", bloco["texto"].rstrip(), "```"]
            elif tipo == "imagem":
                nome = f"grafico_{len(imagens) + 1:02d}.png"
                imagens[nome] = base64.b64decode(bloco["dados"])
                linhas.append(f"![{bloco['titulo']}]({PASTA_GRAFICOS}/{nome})")
            linhas.append("")
    return "\n".join(linhas).rstrip() + "\n", imagens


def salvar_markdown(documento: dict, pasta: Path) -> Path:
    texto, imagens = renderizar_markdown(documento)
    if imagens:
        (pasta / PASTA_GRAFICOS).mkdir(parents=True, exist_ok=True)
        for nome, conteudo in imagens.items():
            (pasta / PASTA_GRAFICOS / nome).write_bytes(conteudo)
    caminho = pasta / NOME_ARQUIVO
    caminho.write_text(texto, encoding="utf-8")
    return caminho
