from eda_auto_ds.achados import Achado, ordenar_por_severidade, remover_duplicados


def test_remover_duplicados_mantem_a_primeira_ocorrencia_e_a_ordem():
    primeiro = Achado("a.x", {"coluna": "c", "p": 0.1}, "alta", "c")
    repetido = Achado("a.x", {"p": 0.1, "coluna": "c"}, "baixa", "c")
    outro_parametro = Achado("a.x", {"coluna": "c", "p": 0.2}, "alta", "c")
    outra_coluna = Achado("a.x", {"coluna": "c", "p": 0.1}, "alta", "d")
    resultado = remover_duplicados([primeiro, repetido, outro_parametro, outra_coluna])
    assert resultado == [primeiro, outro_parametro, outra_coluna]


def test_ordenar_por_severidade_e_estavel_dentro_do_mesmo_nivel():
    baixa = Achado("b", severidade="baixa")
    alta_1 = Achado("a1", severidade="alta")
    media = Achado("m", severidade="media")
    alta_2 = Achado("a2", severidade="alta")
    assert ordenar_por_severidade([baixa, alta_1, media, alta_2]) == [alta_1, alta_2, media, baixa]


def test_como_dicionario_devolve_todos_os_campos():
    achado = Achado("chave", {"x": 1}, "alta", "col")
    assert achado.como_dicionario() == {
        "chave": "chave",
        "parametros": {"x": 1},
        "severidade": "alta",
        "coluna": "col",
    }
