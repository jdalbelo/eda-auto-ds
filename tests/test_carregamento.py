import pandas as pd
import pytest

from eda_auto_ds.carregamento import amostrar, carregar_tabela, substituir_tokens_ausentes


@pytest.fixture
def tabela_exemplo():
    return pd.DataFrame({"idade": [20, 30, 40], "cidade": ["Recife", "Natal", "Belém"]})


def test_carrega_dataframe_devolve_copia(tabela_exemplo):
    resultado = carregar_tabela(tabela_exemplo)
    resultado.loc[0, "idade"] = 99
    assert tabela_exemplo.loc[0, "idade"] == 20


@pytest.mark.parametrize("separador", [",", ";", "\t"])
def test_carrega_csv_detectando_separador(tmp_path, tabela_exemplo, separador):
    caminho = tmp_path / "dados.csv"
    tabela_exemplo.to_csv(caminho, sep=separador, index=False)
    resultado = carregar_tabela(caminho)
    assert list(resultado.columns) == ["idade", "cidade"]
    assert len(resultado) == 3


def test_carrega_parquet_e_json(tmp_path, tabela_exemplo):
    tabela_exemplo.to_parquet(tmp_path / "dados.parquet")
    tabela_exemplo.to_json(tmp_path / "dados.json")
    assert len(carregar_tabela(tmp_path / "dados.parquet")) == 3
    assert len(carregar_tabela(tmp_path / "dados.json")) == 3


def test_carrega_excel(tmp_path, tabela_exemplo):
    tabela_exemplo.to_excel(tmp_path / "dados.xlsx", index=False)
    assert len(carregar_tabela(tmp_path / "dados.xlsx")) == 3


def test_arquivo_inexistente_levanta_erro(tmp_path):
    with pytest.raises(FileNotFoundError):
        carregar_tabela(tmp_path / "nao_existe.csv")


def test_formato_nao_suportado_levanta_erro(tmp_path):
    caminho = tmp_path / "dados.xyz"
    caminho.write_text("a,b")
    with pytest.raises(ValueError, match="não suportado"):
        carregar_tabela(caminho)


def test_amostragem_so_acontece_acima_do_limite(tabela_exemplo):
    mesma, amostrou = amostrar(tabela_exemplo, limite_linhas=1000, semente_aleatoria=1)
    assert not amostrou and len(mesma) == 3

    grande = pd.DataFrame({"x": range(5000)})
    reduzida, amostrou = amostrar(grande, limite_linhas=1000, semente_aleatoria=1)
    assert amostrou and len(reduzida) == 1000


def test_amostragem_e_reprodutivel():
    grande = pd.DataFrame({"x": range(5000)})
    primeira, _ = amostrar(grande, 1000, 7)
    segunda, _ = amostrar(grande, 1000, 7)
    pd.testing.assert_frame_equal(primeira, segunda)


def test_tokens_ausentes_viram_nan_e_sao_contados():
    tabela = pd.DataFrame({"nota": ["10", "N/A", "?", " - ", "8"], "ok": ["a", "b", "c", "d", "e"]})
    limpa, contagem = substituir_tokens_ausentes(tabela)
    assert contagem == {"nota": 3}
    assert limpa["nota"].isna().sum() == 3
    assert tabela["nota"].isna().sum() == 0
