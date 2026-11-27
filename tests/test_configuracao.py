import pytest
from pydantic import ValidationError

from eda_auto_ds.configuracao import carregar_configuracao


def test_configuracao_padrao():
    configuracao = carregar_configuracao()
    assert configuracao.idioma == "pt-BR"
    assert configuracao.nivel_significancia == 0.05
    assert configuracao.limite_cardinalidade_baixa == 10


def test_configuracao_rejeita_idioma_invalido():
    with pytest.raises(ValidationError):
        carregar_configuracao(idioma="fr")


def test_configuracao_le_arquivo_yaml_e_sobrescreve(tmp_path):
    caminho = tmp_path / "config.yaml"
    caminho.write_text("idioma: en\nnivel_significancia: 0.01\n", encoding="utf-8")
    configuracao = carregar_configuracao(caminho, nivel_significancia=0.1)
    assert configuracao.idioma == "en"
    assert configuracao.nivel_significancia == 0.1


def test_configuracao_ignora_sobrescrita_nula():
    configuracao = carregar_configuracao(idioma=None)
    assert configuracao.idioma == "pt-BR"
