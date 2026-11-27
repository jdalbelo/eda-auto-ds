import numpy as np
import pandas as pd
import pytest

from eda_auto_ds.achados import Achado
from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.qualidade import (
    analisar_duplicatas,
    classificar_colunas_problematicas,
    detectar_inconsistencias,
    detectar_leakage,
    gerar_achados,
    resumir_dimensoes,
)
from eda_auto_ds.tipos import Tarefa, inferir_tipos


@pytest.fixture
def configuracao():
    return Configuracao()


def test_dimensoes_informam_linhas_colunas_e_memoria():
    tabela = pd.DataFrame({"a": range(10), "b": ["x"] * 10})
    dimensoes = resumir_dimensoes(tabela)
    assert dimensoes["linhas"] == 10 and dimensoes["colunas"] == 2
    assert dimensoes["memoria_mb"] > 0


def test_duplicatas_contam_linhas_e_colunas_repetidas():
    tabela = pd.DataFrame({"a": [1, 2, 2, 3], "b": ["x", "y", "y", "z"], "c": [1, 2, 2, 3]})
    resultado = analisar_duplicatas(tabela)
    assert resultado["linhas_duplicadas"] == 1
    assert resultado["percentual_linhas_duplicadas"] == pytest.approx(25.0)
    assert resultado["colunas_duplicadas"] == [{"coluna": "c", "igual_a": "a"}]


def test_colunas_com_mesmo_hash_mas_valores_diferentes_nao_sao_duplicadas():
    tabela = pd.DataFrame({"a": [1, 2, 3], "b": [1, 2, 4]})
    assert analisar_duplicatas(tabela)["colunas_duplicadas"] == []


def test_inconsistencias_encontram_tokens_espacos_e_variantes_de_caixa():
    tabela = pd.DataFrame({"estado": ["SP", "sp", " RJ", "RJ", "MG"], "ok": list("abcde")})
    resultado = detectar_inconsistencias(tabela, {"estado": 2})
    assert resultado["estado"] == {
        "tokens_ausentes": 2,
        "valores_com_espacos": 1,
        "valores_com_variantes_de_caixa": 1,
    }
    assert "ok" not in resultado


def test_colunas_problematicas_classificam_constante_quase_constante_e_cardinalidade(configuracao):
    gerador = np.random.default_rng(0)
    tabela = pd.DataFrame(
        {
            "fixa": ["a"] * 400,
            "quase": ["a"] * 399 + ["b"],
            "muitas": gerador.choice([f"cat{i}" for i in range(80)], 400),
            "id_cliente": range(1, 401),
            "normal": gerador.normal(size=400),
        }
    )
    resultado = classificar_colunas_problematicas(
        tabela, inferir_tipos(tabela, configuracao), configuracao
    )
    assert resultado["constantes"] == ["fixa"]
    assert [item["coluna"] for item in resultado["quase_constantes"]] == ["quase"]
    assert [item["coluna"] for item in resultado["alta_cardinalidade"]] == ["muitas"]
    assert resultado["identificadores"] == ["id_cliente"]


@pytest.fixture
def tabela_classificacao():
    gerador = np.random.default_rng(5)
    alvo = gerador.integers(0, 2, 600)
    return pd.DataFrame(
        {
            "alvo": alvo,
            "ruido": gerador.normal(size=600),
            "categoria": gerador.choice(list("abc"), 600),
            "copia_do_alvo": np.where(alvo == 1, "positivo", "negativo"),
            "alvo_previsto": gerador.normal(size=600),
        }
    )


def test_leakage_em_classificacao_acusa_copia_do_alvo_e_nome_derivado(
    tabela_classificacao, configuracao
):
    tipos = inferir_tipos(tabela_classificacao, configuracao)
    suspeitas = detectar_leakage(
        tabela_classificacao, tipos, "alvo", Tarefa.CLASSIFICACAO_BINARIA, configuracao
    )
    motivos = {item["coluna"]: item["motivo"] for item in suspeitas}
    assert motivos["copia_do_alvo"] == "associacao_quase_perfeita"
    assert motivos["alvo_previsto"] == "nome_contem_alvo"
    assert "ruido" not in motivos and "categoria" not in motivos


def test_leakage_em_regressao_acusa_transformacao_do_alvo(configuracao):
    gerador = np.random.default_rng(6)
    preco = gerador.normal(100, 20, 500)
    tabela = pd.DataFrame(
        {
            "preco": preco,
            "valor_em_centavos": preco * 100 + 1,
            "area": gerador.normal(50, 10, 500),
        }
    )
    suspeitas = detectar_leakage(
        tabela, inferir_tipos(tabela, configuracao), "preco", Tarefa.REGRESSAO, configuracao
    )
    assert [item["coluna"] for item in suspeitas] == ["valor_em_centavos"]


def test_leakage_ignora_dataset_muito_pequeno(configuracao):
    tabela = pd.DataFrame({"alvo": [0, 1] * 5, "x": [0, 1] * 5})
    suspeitas = detectar_leakage(
        tabela,
        inferir_tipos(tabela, configuracao),
        "alvo",
        Tarefa.CLASSIFICACAO_BINARIA,
        configuracao,
    )
    assert suspeitas == []


def test_gerar_achados_traduz_resultados_em_chaves_com_severidade():
    resultado = {
        "duplicatas": {
            "linhas_duplicadas": 3,
            "percentual_linhas_duplicadas": 1.5,
            "colunas_duplicadas": [{"coluna": "c", "igual_a": "a"}],
        },
        "problematicas": {
            "constantes": ["fixa"],
            "quase_constantes": [{"coluna": "q", "percentual_dominante": 99.9}],
            "alta_cardinalidade": [{"coluna": "m", "categorias": 80}],
            "identificadores": ["id"],
        },
        "ausentes": {
            "por_coluna": {
                "a": {"quantidade": 50, "percentual": 50.0},
                "b": {"quantidade": 1, "percentual": 1.0},
            },
            "mcar": {"aplicavel": True, "rejeita_mcar": True, "p_valor": 0.001},
            "mecanismo": {"a": {"classificacao": "informativa"}},
        },
        "inconsistencias": {
            "e": {
                "tokens_ausentes": 2,
                "valores_com_espacos": 1,
                "valores_com_variantes_de_caixa": 1,
            }
        },
        "leakage": [
            {"coluna": "x", "motivo": "associacao_quase_perfeita", "pontuacao": 1.0},
            {"coluna": "alvo_y", "motivo": "nome_contem_alvo", "pontuacao": 0.4},
        ],
    }
    achados = gerar_achados(resultado)
    por_chave = {achado.chave: achado for achado in achados}

    assert all(isinstance(achado, Achado) for achado in achados)
    assert por_chave["achados.coluna_constante"].severidade == "alta"
    assert por_chave["achados.ausentes_na_coluna"].severidade == "alta"
    assert por_chave["achados.leakage_associacao"].severidade == "alta"
    assert por_chave["achados.leakage_nome"].severidade == "media"
    assert por_chave["achados.mcar_rejeitado"].parametros == {"p_valor": 0.001}
    assert "achados.ausencia_informativa" in por_chave
    assert sum(achado.chave == "achados.ausentes_na_coluna" for achado in achados) == 1


def test_gerar_achados_sem_resultados_devolve_lista_vazia():
    assert gerar_achados({}) == []
