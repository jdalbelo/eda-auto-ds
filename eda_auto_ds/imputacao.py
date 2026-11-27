"""Recomendação de imputação de valores ausentes por coluna."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from eda_auto_ds.achados import Achado
from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.idiomas import Tradutor
from eda_auto_ds.tipos import TIPOS_NUMERICOS, TipoVariavel

CATEGORIA_AUSENTE = "ausente"
LIMITE_MUITO_AUSENTE = 0.6
LIMITE_INDICADOR = 0.05
LIMITE_MAR_MULTIVARIADA = 0.3
LIMITE_LINHAS_KNN = 2000
LIMITE_ASSIMETRIA = 0.5
LIMITE_OUTLIERS = 0.01
TIPOS_SEM_IMPUTACAO = (TipoVariavel.IDENTIFICADOR, TipoVariavel.CONSTANTE)
ESTRATEGIAS_MULTIVARIADAS = ("knn", "iterativa")
ESTRATEGIAS_SIMPLES = {
    "mediana": "median",
    "media": "mean",
    "moda": "most_frequent",
    "constante": "constant",
}


@dataclass
class ContextoImputacao:
    coluna: str
    tipo: TipoVariavel
    proporcao_ausente: float
    n_linhas: int
    mecanismo: str | None
    associada_a_numerica: bool
    assimetria: float | None
    proporcao_outliers: float | None
    configuracao: Configuracao


@dataclass
class DecisaoImputacao:
    coluna: str
    tipo: TipoVariavel
    estrategia: str
    indicador_ausencia: bool
    preventiva: bool
    justificativa: Achado
    observacoes: list[Achado] = field(default_factory=list)
    parametros: dict = field(default_factory=dict)

    @property
    def multivariada(self) -> bool:
        return self.estrategia in ESTRATEGIAS_MULTIVARIADAS

    def renderizar(self, tradutor: Tradutor) -> dict:
        return {
            "coluna": self.coluna,
            "estrategia": tradutor.t(f"imputacao.estrategias.{self.estrategia}"),
            "estrategia_id": self.estrategia,
            "indicador_ausencia": self.indicador_ausencia,
            "preventiva": self.preventiva,
            "justificativa": tradutor.t(self.justificativa.chave, **self.justificativa.parametros),
            "observacoes": [
                tradutor.t(achado.chave, **achado.parametros) for achado in self.observacoes
            ],
        }


@dataclass(frozen=True)
class RegraImputacao:
    nome: str
    aplica: Callable[[ContextoImputacao], bool]
    decidir: Callable[[ContextoImputacao], tuple[str, dict]]


def _numerica(contexto: ContextoImputacao) -> bool:
    return contexto.tipo in TIPOS_NUMERICOS


def _simples(estrategia: str, **extras) -> tuple[str, dict]:
    return estrategia, {"strategy": ESTRATEGIAS_SIMPLES[estrategia], **extras}


def _escolher_media_ou_mediana(contexto: ContextoImputacao) -> tuple[str, dict]:
    if contexto.assimetria is None:
        return _simples("mediana")
    assimetrica = abs(contexto.assimetria) > LIMITE_ASSIMETRIA
    com_outliers = (contexto.proporcao_outliers or 0.0) > LIMITE_OUTLIERS
    return _simples("mediana" if assimetrica or com_outliers else "media")


def _multivariada_possivel(contexto: ContextoImputacao) -> bool:
    return (
        _numerica(contexto)
        and contexto.mecanismo == "provavel_mar"
        and contexto.associada_a_numerica
        and contexto.proporcao_ausente <= LIMITE_MAR_MULTIVARIADA
    )


def _decidir_knn(contexto: ContextoImputacao) -> tuple[str, dict]:
    return "knn", {"n_neighbors": 5}


def _decidir_iterativa(contexto: ContextoImputacao) -> tuple[str, dict]:
    return "iterativa", {"random_state": contexto.configuracao.semente_aleatoria, "max_iter": 10}


def _preventiva_nao_textual(contexto: ContextoImputacao) -> tuple[str, dict]:
    if contexto.tipo == TipoVariavel.DATETIME:
        return _simples("mediana")
    return _simples("moda")


REGRAS_IMPUTACAO: list[RegraImputacao] = [
    RegraImputacao(
        "sem_ausentes_numerica",
        lambda c: c.proporcao_ausente == 0 and _numerica(c),
        _escolher_media_ou_mediana,
    ),
    RegraImputacao(
        "sem_ausentes_categorica",
        lambda c: c.proporcao_ausente == 0 and c.tipo != TipoVariavel.TEXTO_LIVRE,
        _preventiva_nao_textual,
    ),
    RegraImputacao(
        "sem_ausentes_texto",
        lambda c: c.proporcao_ausente == 0,
        lambda c: _simples("constante", fill_value=""),
    ),
    RegraImputacao(
        "muito_ausente_numerica",
        lambda c: c.proporcao_ausente > LIMITE_MUITO_AUSENTE and _numerica(c),
        lambda c: _simples("mediana"),
    ),
    RegraImputacao(
        "muito_ausente_categorica",
        lambda c: (
            c.proporcao_ausente > LIMITE_MUITO_AUSENTE
            and c.tipo not in (TipoVariavel.DATETIME, TipoVariavel.TEXTO_LIVRE)
        ),
        lambda c: _simples("constante", fill_value=CATEGORIA_AUSENTE),
    ),
    RegraImputacao(
        "numerica_informativa",
        lambda c: _numerica(c) and c.mecanismo == "informativa",
        _escolher_media_ou_mediana,
    ),
    RegraImputacao(
        "numerica_mar_knn",
        lambda c: _multivariada_possivel(c) and c.n_linhas <= LIMITE_LINHAS_KNN,
        _decidir_knn,
    ),
    RegraImputacao(
        "numerica_mar_iterativa",
        lambda c: (
            _multivariada_possivel(c) and c.n_linhas <= c.configuracao.limite_linhas_testes_caros
        ),
        _decidir_iterativa,
    ),
    RegraImputacao("numerica_univariada", _numerica, _escolher_media_ou_mediana),
    RegraImputacao(
        "datetime",
        lambda c: c.tipo == TipoVariavel.DATETIME,
        lambda c: _simples("mediana"),
    ),
    RegraImputacao(
        "texto",
        lambda c: c.tipo == TipoVariavel.TEXTO_LIVRE,
        lambda c: _simples("constante", fill_value=""),
    ),
    RegraImputacao(
        "ordinal_ou_binaria",
        lambda c: c.tipo in (TipoVariavel.CATEGORICA_ORDINAL, TipoVariavel.BINARIA),
        lambda c: _simples("moda"),
    ),
    RegraImputacao(
        "nominal_moda",
        lambda c: c.proporcao_ausente <= LIMITE_INDICADOR and c.mecanismo != "informativa",
        lambda c: _simples("moda"),
    ),
    RegraImputacao(
        "nominal_constante",
        lambda c: True,
        lambda c: _simples("constante", fill_value=CATEGORIA_AUSENTE),
    ),
]


def registrar_regra_imputacao(regra: RegraImputacao, antes_de: str | None = None) -> None:
    """Insere uma regra própria; a primeira regra que se aplica vence."""
    posicao = len(REGRAS_IMPUTACAO)
    if antes_de is not None:
        posicao = next(i for i, item in enumerate(REGRAS_IMPUTACAO) if item.nome == antes_de)
    REGRAS_IMPUTACAO.insert(posicao, regra)


def _precisa_de_indicador(contexto: ContextoImputacao, nome_regra: str) -> bool:
    if contexto.proporcao_ausente == 0:
        return False
    if nome_regra.startswith("muito_ausente"):
        return True
    if contexto.mecanismo in ("informativa", "provavel_mar"):
        return True
    return contexto.proporcao_ausente > LIMITE_INDICADOR


def _observacoes(contexto: ContextoImputacao, nome_regra: str, indicador: bool) -> list[Achado]:
    nomes: list[str] = []
    if indicador:
        nomes.append("indicador")
    if nome_regra.startswith("muito_ausente"):
        nomes.append("considerar_descartar")
    if nome_regra.startswith("numerica_mar"):
        nomes.append("ajustar_so_no_treino")
    if contexto.mecanismo == "informativa":
        nomes.append("ausencia_informativa")
    parametros = {"coluna": contexto.coluna, "percentual": contexto.proporcao_ausente * 100.0}
    return [
        Achado(f"imputacao.observacao.{nome}", parametros, "baixa", contexto.coluna)
        for nome in nomes
    ]


def decidir_imputacao(contexto: ContextoImputacao) -> DecisaoImputacao:
    regra = next(item for item in REGRAS_IMPUTACAO if item.aplica(contexto))
    estrategia, parametros = regra.decidir(contexto)
    indicador = _precisa_de_indicador(contexto, regra.nome)
    if indicador:
        parametros = {**parametros, "add_indicator": True}
    justificativa = Achado(
        f"imputacao.justificativa.{regra.nome}",
        {
            "coluna": contexto.coluna,
            "percentual": contexto.proporcao_ausente * 100.0,
            "percentual_limite_ausente": LIMITE_MUITO_AUSENTE * 100.0,
            "limite_linhas": LIMITE_LINHAS_KNN,
        },
        "baixa",
        contexto.coluna,
    )
    return DecisaoImputacao(
        coluna=contexto.coluna,
        tipo=contexto.tipo,
        estrategia=estrategia,
        indicador_ausencia=indicador,
        preventiva=contexto.proporcao_ausente == 0,
        justificativa=justificativa,
        observacoes=_observacoes(contexto, regra.nome, indicador),
        parametros=parametros,
    )


def _associada_a_numerica(mecanismo: dict, tipos: dict[str, TipoVariavel], coluna: str) -> bool:
    if coluna not in mecanismo:
        return False
    return any(
        tipos.get(item["coluna"]) in TIPOS_NUMERICOS for item in mecanismo[coluna]["associacoes"]
    )


def recomendar_imputacao(
    tabela: pd.DataFrame,
    tipos: dict[str, TipoVariavel],
    configuracao: Configuracao,
    mecanismo: dict | None = None,
    analises_numericas: dict[str, dict] | None = None,
    coluna_alvo: str | None = None,
) -> dict[str, DecisaoImputacao]:
    """Uma decisão por variável explicativa; colunas sem ausentes ganham imputação preventiva."""
    mecanismo = mecanismo or {}
    analises_numericas = analises_numericas or {}
    decisoes: dict[str, DecisaoImputacao] = {}
    for coluna, tipo in tipos.items():
        if coluna == coluna_alvo or tipo in TIPOS_SEM_IMPUTACAO:
            continue
        analise = analises_numericas.get(coluna)
        contexto = ContextoImputacao(
            coluna=coluna,
            tipo=tipo,
            proporcao_ausente=float(tabela[coluna].isna().mean()),
            n_linhas=len(tabela),
            mecanismo=mecanismo.get(coluna, {}).get("classificacao"),
            associada_a_numerica=_associada_a_numerica(mecanismo, tipos, coluna),
            assimetria=analise["descricao"]["assimetria"] if analise else None,
            proporcao_outliers=analise["outliers"]["iqr"]["proporcao"] if analise else None,
            configuracao=configuracao,
        )
        decisoes[coluna] = decidir_imputacao(contexto)
    return decisoes
