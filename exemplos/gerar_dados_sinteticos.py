"""Gera exemplos/dados/clientes_sinteticos.csv, um dataset de churn com problemas plantados."""

from pathlib import Path

import numpy as np
import pandas as pd

LINHAS = 2000
SEMENTE = 2024
PASTA = Path(__file__).parent / "dados"


def gerar_clientes() -> pd.DataFrame:
    gerador = np.random.default_rng(SEMENTE)
    idade = gerador.normal(42, 12, LINHAS).clip(18, 90).round()
    renda = gerador.lognormal(8.2, 0.6, LINHAS) + idade * 15
    tempo_cliente = gerador.exponential(24, LINHAS).round()
    plano = gerador.choice(["basico", "padrao", "premium"], LINHAS, p=[0.5, 0.35, 0.15])
    escolaridade = gerador.choice(["fundamental", "medio", "superior", "pos"], LINHAS)
    cidades = [f"cidade_{numero:02d}" for numero in range(60)]
    cidade = gerador.choice(cidades, LINHAS)
    risco = -3.2 + 0.03 * (50 - idade) - 0.02 * tempo_cliente + 0.8 * (plano == "basico")
    cancelou = (gerador.random(LINHAS) < 1 / (1 + np.exp(-risco))).astype(int)

    comentarios = np.where(
        cancelou == 1,
        gerador.choice(["atendimento demorado e caro", "preço alto demais", "sinal ruim"], LINHAS),
        gerador.choice(["tudo certo", "ótimo atendimento", "recomendo o serviço"], LINHAS),
    )
    dados = pd.DataFrame(
        {
            "id_cliente": np.arange(1, LINHAS + 1),
            "idade": idade,
            "renda": renda.round(2),
            "tempo_cliente": tempo_cliente,
            "plano": plano,
            "escolaridade": escolaridade,
            "cidade": cidade,
            "pais": "BR",
            "data_cadastro": pd.date_range("2019-01-01", periods=LINHAS, freq="8h"),
            "comentario": comentarios,
            "renda_mensal_dobro": (renda * 2).round(2),
            "cancelamento_confirmado": np.where(cancelou == 1, "sim", "nao"),
            "cancelou": cancelou,
        }
    )
    ausentes_renda = (idade > 55) & (gerador.random(LINHAS) < 0.45)
    dados.loc[ausentes_renda, "renda"] = np.nan
    dados.loc[gerador.choice(LINHAS, 80, replace=False), "escolaridade"] = np.nan
    return pd.concat([dados, dados.sample(15, random_state=SEMENTE)], ignore_index=True)


if __name__ == "__main__":
    PASTA.mkdir(parents=True, exist_ok=True)
    gerar_clientes().to_csv(PASTA / "clientes_sinteticos.csv", index=False)
