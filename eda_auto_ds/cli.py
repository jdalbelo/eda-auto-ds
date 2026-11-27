"""Interface de linha de comando: eda-auto-ds analisar dados.csv --alvo y."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from eda_auto_ds import __version__
from eda_auto_ds.api import analisar as executar
from eda_auto_ds.relatorio import FORMATOS

app = typer.Typer(help="Análise exploratória automática para projetos de Machine Learning.")


def _mostrar_versao(solicitado: bool) -> None:
    if solicitado:
        typer.echo(f"eda-auto-ds {__version__}")
        raise typer.Exit()


@app.callback()
def principal(
    versao: Annotated[
        bool,
        typer.Option("--versao", callback=_mostrar_versao, is_eager=True, help="Mostra a versão."),
    ] = False,
) -> None:
    """Análise exploratória automática para projetos de Machine Learning."""


@app.command()
def analisar(
    dados: Annotated[Path, typer.Argument(help="Arquivo CSV, Parquet, Excel ou JSON.")],
    alvo: Annotated[str | None, typer.Option("--alvo", "-a", help="Coluna alvo.")] = None,
    tarefa: Annotated[
        str | None,
        typer.Option(
            "--tarefa",
            "-t",
            help="classificacao, classificacao_binaria, multiclasse ou regressao (padrão: inferida).",
        ),
    ] = None,
    idioma: Annotated[
        str | None, typer.Option("--idioma", "-i", help="Idioma do relatório: pt-BR ou en.")
    ] = None,
    familia_modelo: Annotated[
        str | None,
        typer.Option("--familia-modelo", help="linear, arvore, rede_neural ou auto."),
    ] = None,
    saida: Annotated[Path, typer.Option("--saida", "-s", help="Pasta de saída.")] = Path(
        "relatorios"
    ),
    configuracao: Annotated[
        Path | None, typer.Option("--configuracao", "-c", help="Arquivo YAML de configuração.")
    ] = None,
    semente: Annotated[
        int | None, typer.Option("--semente", help="Semente aleatória (reprodutibilidade).")
    ] = None,
    formatos: Annotated[
        str,
        typer.Option(
            "--formatos", "-f", help="Formatos de saída separados por vírgula: html, md, json."
        ),
    ] = ",".join(FORMATOS),
) -> None:
    """Analisa o arquivo de dados e grava os relatórios na pasta de saída."""
    try:
        resultado = executar(
            dados,
            alvo=alvo,
            tarefa=tarefa,
            saida=saida,
            idioma=idioma,
            familia_modelo=familia_modelo,
            semente_aleatoria=semente,
            configuracao=configuracao,
            formatos=tuple(item.strip() for item in formatos.split(",") if item.strip()),
        )
    except (FileNotFoundError, ValueError) as erro:
        typer.secho(f"Erro: {erro}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from erro
    for formato, caminho in resultado.arquivos.items():
        typer.echo(f"{formato}: {caminho}")
