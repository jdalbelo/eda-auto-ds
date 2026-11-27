import json

import pytest
from typer.testing import CliRunner

from eda_auto_ds import __version__
from eda_auto_ds.cli import app

executor = CliRunner()


@pytest.fixture
def arquivo_csv(tabela_mista, tmp_path):
    caminho = tmp_path / "dados.csv"
    tabela_mista.to_csv(caminho, index=False)
    return caminho


def test_analisar_gera_os_relatorios(arquivo_csv, tmp_path):
    saida = tmp_path / "relatorios"
    resposta = executor.invoke(
        app,
        [
            "analisar",
            str(arquivo_csv),
            "--alvo",
            "y",
            "--tarefa",
            "classificacao",
            "--saida",
            str(saida),
        ],
    )
    assert resposta.exit_code == 0, resposta.output
    assert {"relatorio.html", "relatorio.md", "relatorio.json", "sugestao_preprocessamento.py"} <= {
        item.name for item in saida.iterdir()
    }


def test_idioma_e_formatos_sao_respeitados(arquivo_csv, tmp_path):
    saida = tmp_path / "en"
    resposta = executor.invoke(
        app,
        ["analisar", str(arquivo_csv), "-a", "y", "-i", "en", "-s", str(saida), "-f", "json"],
    )
    assert resposta.exit_code == 0, resposta.output
    assert not (saida / "relatorio.html").exists()
    assert json.loads((saida / "relatorio.json").read_text(encoding="utf-8"))["idioma"] == "en"


def test_alvo_inexistente_termina_com_erro_legivel(arquivo_csv, tmp_path):
    resposta = executor.invoke(
        app, ["analisar", str(arquivo_csv), "--alvo", "nada", "--saida", str(tmp_path / "x")]
    )
    assert resposta.exit_code == 1 and "nada" in resposta.output


def test_arquivo_inexistente_termina_com_erro(tmp_path):
    resposta = executor.invoke(app, ["analisar", str(tmp_path / "ausente.csv")])
    assert resposta.exit_code != 0


def test_versao():
    resposta = executor.invoke(app, ["--versao"])
    assert resposta.exit_code == 0 and __version__ in resposta.output
