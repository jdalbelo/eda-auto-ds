import json
import re
from pathlib import Path

import eda_auto_ds
from eda_auto_ds.idiomas import carregar_textos
from eda_auto_ds.pipeline import executar_analise
from eda_auto_ds.relatorio.montagem import PREFIXOS_POR_SECAO, montar_documento

PASTA_CODIGO = Path(eda_auto_ds.__file__).parent
PADRAO_CHAVE_FIXA = re.compile(r'\.t\(\s*"([a-z_0-9.]+)"')


def _textos_do_documento(documento: dict) -> list[str]:
    return re.findall(r'"(?:texto|titulo)": "([^"]*)"', json.dumps(documento, ensure_ascii=False))


def _contar_imagens(documento: dict) -> int:
    return sum(
        bloco["tipo"] == "imagem" for secao in documento["secoes"] for bloco in secao["blocos"]
    )


def test_documento_tem_secoes_na_ordem_esperada(resultado_pt):
    documento = montar_documento(resultado_pt, com_graficos=False)
    identificadores = [secao["id"] for secao in documento["secoes"]]
    assert identificadores[:3] == ["resumo_executivo", "visao_geral", "qualidade"]
    assert "alvo" in identificadores and identificadores[-1] == "codigo"
    assert [item["id"] for item in documento["indice"]] == identificadores


def test_todo_achado_pertence_a_uma_secao(resultado_pt):
    for achado in resultado_pt.achados:
        assert any(achado.chave.startswith(prefixo) for prefixo in PREFIXOS_POR_SECAO), achado.chave


def test_chaves_usadas_no_codigo_existem_nos_dois_idiomas():
    chaves = set()
    for arquivo in PASTA_CODIGO.rglob("*.py"):
        chaves |= set(PADRAO_CHAVE_FIXA.findall(arquivo.read_text(encoding="utf-8")))
    for idioma in ("pt-BR", "en"):
        textos = carregar_textos(idioma)
        assert sorted(chave for chave in chaves if chave not in textos) == []


def test_resumo_executivo_traz_checklist_ordenada(resultado_pt):
    resumo = montar_documento(resultado_pt, com_graficos=False)["secoes"][0]
    listas = [bloco for bloco in resumo["blocos"] if bloco["tipo"] == "lista"]
    assert listas[-1]["ordenada"] and len(listas[-1]["itens"]) >= 2
    assert "sugestao_preprocessamento.py" in listas[-1]["itens"][-1]


def test_tabela_de_codificacao_tem_colunas_da_especificacao(resultado_pt):
    secao = next(
        s
        for s in montar_documento(resultado_pt, com_graficos=False)["secoes"]
        if s["id"] == "codificacao"
    )
    tabela = next(bloco for bloco in secao["blocos"] if bloco["tipo"] == "tabela")
    assert tabela["colunas"][2:5] == [
        "Precisa de codificador",
        "Codificador recomendado",
        "Justificativa",
    ]
    assert len(tabela["linhas"]) == len(resultado_pt.codificacao)


def test_graficos_sao_opcionais(resultado_pt):
    sem = montar_documento(resultado_pt, com_graficos=False)
    com = montar_documento(resultado_pt, com_graficos=True)
    assert _contar_imagens(sem) == 0 and _contar_imagens(com) > 0


def test_documento_em_ingles_nao_vaza_portugues(resultado_en):
    documento = montar_documento(resultado_en, com_graficos=False)
    texto = " ".join(_textos_do_documento(documento))
    for palavra in ("Variável", "Resumo executivo", "qui-quadrado", "Qualidade dos dados"):
        assert palavra not in texto
    assert documento["idioma"] == "en"


def test_documento_nao_deixa_parametros_sem_substituir(resultado_pt):
    documento = montar_documento(resultado_pt, com_graficos=False)
    assert not [t for t in _textos_do_documento(documento) if re.search(r"\{[a-z_]+\}", t)]


def test_checklist_cobre_os_problemas_do_dataset(tabela_com_problemas):
    resultado = executar_analise(tabela_com_problemas, "y")
    resumo = montar_documento(resultado, com_graficos=False)["secoes"][0]
    itens = next(b for b in resumo["blocos"] if b["tipo"] == "lista" and b["ordenada"])["itens"]
    texto = " ".join(itens)
    for trecho in (
        "vazamento de informação do alvo: vazamento",
        "10 linhas duplicadas",
        "Descarte as colunas",
        "valores ausentes",
        "desbalanceamento severo",
        "colinearidade (VIF alto) em: x, x_dobro",
    ):
        assert trecho in texto, trecho
