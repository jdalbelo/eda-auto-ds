"""Gera os relatórios de exemplo (Iris e clientes sintéticos) em pt-BR e en."""

from pathlib import Path

from gerar_dados_sinteticos import PASTA as PASTA_DADOS
from gerar_dados_sinteticos import gerar_clientes
from sklearn.datasets import load_iris

from eda_auto_ds import analisar
from eda_auto_ds.configuracao import Configuracao

RAIZ = Path(__file__).parent
IDIOMAS = ("pt-BR", "en")
ORDEM_ESCOLARIDADE = ["fundamental", "medio", "superior", "pos"]


def preparar_dados() -> dict[str, Path]:
    PASTA_DADOS.mkdir(parents=True, exist_ok=True)
    iris = load_iris(as_frame=True)
    tabela_iris = iris.frame.rename(
        columns=lambda nome: nome.replace(" (cm)", "").replace(" ", "_")
    )
    tabela_iris["especie"] = iris.target_names[iris.target]
    tabela_iris = tabela_iris.drop(columns="target")
    caminho_iris = PASTA_DADOS / "iris.csv"
    caminho_clientes = PASTA_DADOS / "clientes_sinteticos.csv"
    tabela_iris.to_csv(caminho_iris, index=False)
    gerar_clientes().to_csv(caminho_clientes, index=False)
    return {"iris": caminho_iris, "clientes": caminho_clientes}


def main() -> None:
    caminhos = preparar_dados()
    casos = {
        "iris": {"alvo": "especie", "configuracao": Configuracao()},
        "clientes": {
            "alvo": "cancelou",
            "configuracao": Configuracao(ordens_ordinais={"escolaridade": ORDEM_ESCOLARIDADE}),
        },
    }
    for nome, caso in casos.items():
        for idioma in IDIOMAS:
            analisar(
                caminhos[nome],
                alvo=caso["alvo"],
                saida=RAIZ / "relatorios" / nome / idioma,
                idioma=idioma,
                configuracao=caso["configuracao"],
            )


if __name__ == "__main__":
    main()
