import re

import pytest

from eda_auto_ds.idiomas import ARQUIVOS, Tradutor, carregar_textos


def test_idiomas_tem_exatamente_as_mesmas_chaves():
    chaves_pt = set(carregar_textos("pt-BR"))
    chaves_en = set(carregar_textos("en"))
    assert chaves_pt - chaves_en == set()
    assert chaves_en - chaves_pt == set()


def test_idiomas_usam_os_mesmos_parametros_nos_templates():
    textos_pt = carregar_textos("pt-BR")
    textos_en = carregar_textos("en")
    for chave in textos_pt:
        parametros_pt = set(re.findall(r"{(\w+)}", textos_pt[chave]))
        parametros_en = set(re.findall(r"{(\w+)}", textos_en[chave]))
        assert parametros_pt == parametros_en, chave


@pytest.mark.parametrize("idioma", list(ARQUIVOS))
def test_nenhum_texto_fica_vazio(idioma):
    assert all(texto.strip() for texto in carregar_textos(idioma).values())


def test_formatacao_numerica_respeita_idioma():
    assert Tradutor("pt-BR").numero(3.14159) == "3,142"
    assert Tradutor("en").numero(3.14159) == "3.142"


def test_p_valor_muito_pequeno_vira_limite():
    assert Tradutor("pt-BR").p_valor(1e-9) == "< 0,001"
    assert Tradutor("en").p_valor(1e-9) == "< 0.001"


def test_p_valor_comum_vem_com_operador_de_igualdade():
    assert Tradutor("pt-BR").p_valor(0.034) == "= 0,034"
    assert Tradutor("en").p_valor(0.034) == "= 0.034"


def test_template_formata_float_pelo_idioma():
    tradutor = Tradutor("pt-BR")
    assert "0,500" in tradutor.t("geral.gerado_em", data=0.5)


def test_template_usa_uma_casa_para_percentuais_e_formata_p_valor():
    tradutor = Tradutor("pt-BR")
    texto = tradutor.t("achados.duplicatas_linhas", quantidade=3, percentual=12.345)
    assert "12,3%" in texto
    assert "< 0,001" in tradutor.t("achados.mcar_rejeitado", p_valor=1e-8)


def test_idioma_desconhecido_levanta_erro():
    with pytest.raises(ValueError):
        Tradutor("fr")


def test_nome_do_teste_e_do_efeito_sao_traduzidos_na_renderizacao():
    from eda_auto_ds.idiomas import Tradutor

    parametros = {
        "numerica": "a",
        "categorica": "b",
        "p_valor": 0.4,
        "p_ajustado": 0.5,
        "alfa": 0.05,
        "efeito": 0.1,
    }
    texto_pt = Tradutor("pt-BR").t(
        "bivariada.grupos.nao_significativo", teste="t_student", efeito_nome="d_cohen", **parametros
    )
    texto_en = Tradutor("en").t(
        "bivariada.grupos.nao_significativo",
        teste="qui_quadrado",
        efeito_nome="cramer_v",
        **parametros,
    )
    assert "teste t de Student" in texto_pt and "d de Cohen" in texto_pt
    assert "chi-square" in texto_en and "Cramér's V" in texto_en
    assert "qui-quadrado" not in texto_en
