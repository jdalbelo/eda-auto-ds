import json
import re

import numpy as np
import pandas as pd
import pytest

from eda_auto_ds import analisar
from eda_auto_ds.relatorio import gerar_relatorios
from eda_auto_ds.relatorio.formato_json import tornar_serializavel
from eda_auto_ds.tipos import TipoVariavel


def _recusar_constante(nome):
    raise AssertionError(f"constante não JSON no arquivo: {nome}")


def test_gera_os_tres_formatos_e_o_codigo(resultado_pt, tmp_path):
    arquivos = gerar_relatorios(resultado_pt, tmp_path)
    assert set(arquivos) == {"html", "md", "json", "codigo"}
    assert all(caminho.exists() and caminho.stat().st_size > 0 for caminho in arquivos.values())
    assert (tmp_path / "graficos").is_dir()


def test_html_e_autocontido_e_ordenavel(resultado_pt, tmp_path):
    html = gerar_relatorios(resultado_pt, tmp_path, ("html",))["html"].read_text(encoding="utf-8")
    assert "data:image/png;base64," in html and 'class="ordenavel"' in html
    assert not re.search(r'(?:src|href)="https?://', html)
    assert 'lang="pt-BR"' in html and 'href="#qualidade"' in html


def test_html_escapa_o_codigo_sugerido(resultado_pt, tmp_path):
    html = gerar_relatorios(resultado_pt, tmp_path, ("html",))["html"].read_text(encoding="utf-8")
    assert "ColumnTransformer" in html
    assert "&#34;" in html or "&#39;" in html


def test_markdown_referencia_graficos_existentes(resultado_pt, tmp_path):
    caminho = gerar_relatorios(resultado_pt, tmp_path, ("md",))["md"]
    texto = caminho.read_text(encoding="utf-8")
    imagens = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", texto)
    assert imagens and all((tmp_path / imagem).exists() for imagem in imagens)
    assert texto.startswith("# ") and "```python" in texto


def test_json_e_valido_e_nao_tem_nan(resultado_pt, tmp_path):
    caminho = gerar_relatorios(resultado_pt, tmp_path, ("json",))["json"]
    conteudo = json.loads(caminho.read_text(encoding="utf-8"), parse_constant=_recusar_constante)
    assert conteudo["alvo"] == "y" and conteudo["idioma"] == "pt-BR"
    assert {item["coluna"] for item in conteudo["codificacao"]} >= {"sexo", "cidade"}
    assert all("dados" not in bloco for secao in conteudo["secoes"] for bloco in secao["blocos"])


def test_serializador_converte_tipos_especiais():
    valor = {
        "inteiro": np.int64(3),
        "vetor": np.array([1.0, np.nan]),
        "enum": TipoVariavel.BINARIA,
        "data": pd.Timestamp("2024-01-02"),
        "infinito": float("inf"),
        1: {"aninhado": (np.float64(0.5), pd.NaT)},
    }
    assert tornar_serializavel(valor) == {
        "inteiro": 3,
        "vetor": [1.0, None],
        "enum": TipoVariavel.BINARIA.value,
        "data": "2024-01-02 00:00:00",
        "infinito": None,
        "1": {"aninhado": [0.5, None]},
    }


def test_formato_desconhecido_gera_erro(resultado_pt, tmp_path):
    with pytest.raises(ValueError, match="pdf"):
        gerar_relatorios(resultado_pt, tmp_path, ("pdf",))


def test_analisar_aplica_idioma_e_semente(tabela_mista, tmp_path):
    resultado = analisar(tabela_mista, alvo="y", saida=tmp_path, idioma="en", semente_aleatoria=7)
    assert resultado.configuracao.idioma == "en" and resultado.configuracao.semente_aleatoria == 7
    assert 'lang="en"' in resultado.arquivos["html"].read_text(encoding="utf-8")


def test_analisar_le_arquivo_de_configuracao(tabela_mista, tmp_path):
    arquivo = tmp_path / "config.yaml"
    arquivo.write_text("idioma: en\nfamilia_modelo: arvore\n", encoding="utf-8")
    resultado = analisar(
        tabela_mista, "y", saida=tmp_path / "saida", configuracao=arquivo, idioma="pt-BR"
    )
    assert resultado.configuracao.familia_modelo == "arvore"
    assert resultado.configuracao.idioma == "pt-BR"


def test_relatorio_sem_alvo_nao_tem_secao_do_alvo(tabela_mista, tmp_path):
    resultado = analisar(tabela_mista.drop(columns="y"), saida=tmp_path, formatos=("json",))
    secoes = json.loads(resultado.arquivos["json"].read_text(encoding="utf-8"))["secoes"]
    assert "alvo" not in [secao["id"] for secao in secoes]
