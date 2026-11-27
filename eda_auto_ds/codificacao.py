"""Tabela de regras que decide, por variável, se precisa de codificador e qual usar."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from eda_auto_ds.achados import Achado
from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.idiomas import Tradutor
from eda_auto_ds.tipos import TIPOS_NUMERICOS, Tarefa, TipoVariavel

FAMILIAS = ("linear", "arvore", "rede_neural")
FAMILIAS_QUE_EXIGEM_ESCALA = ("linear", "rede_neural")
RESERVA_DESCONHECIDOS = -1


@dataclass
class ContextoColuna:
    coluna: str
    tipo: TipoVariavel
    familia: str
    tarefa: Tarefa
    cardinalidade: int
    proporcao_ausente: float
    categorias_raras: int
    ja_numerica: bool
    ordem: list | None
    configuracao: Configuracao
    vazamento: bool = False
    dia_primeiro: bool | None = None

    @property
    def tem_alvo(self) -> bool:
        return self.tarefa != Tarefa.SEM_ALVO


@dataclass
class DecisaoCodificacao:
    coluna: str
    tipo: TipoVariavel
    familia: str
    precisa_codificador: bool
    codificador_recomendado: str
    justificativa: Achado
    observacoes: list[Achado] = field(default_factory=list)
    parametros: dict = field(default_factory=dict)

    def renderizar(self, tradutor: Tradutor) -> dict:
        """Versão textual da decisão, no idioma do tradutor."""
        return {
            "coluna": self.coluna,
            "tipo": tradutor.t(f"tipos.{self.tipo.value}"),
            "precisa_codificador": self.precisa_codificador,
            "codificador": self.codificador_recomendado,
            "codificador_recomendado": tradutor.t(
                f"codificacao.codificadores.{self.codificador_recomendado}"
            ),
            "justificativa": tradutor.t(self.justificativa.chave, **self.justificativa.parametros),
            "observacoes": [
                tradutor.t(achado.chave, **achado.parametros) for achado in self.observacoes
            ],
        }


@dataclass(frozen=True)
class Regra:
    nome: str
    aplica: Callable[[ContextoColuna], bool]
    decidir: Callable[[ContextoColuna], tuple[str, dict]]

    @property
    def chave_justificativa(self) -> str:
        return f"codificacao.justificativa.{self.nome}"


def resolver_familia(familia_modelo: str) -> str:
    """No modo automático vale a regra mais exigente, a de modelos lineares."""
    return "linear" if familia_modelo == "auto" else familia_modelo


def _nominal_ate(limite: str) -> Callable[[ContextoColuna], bool]:
    def verificar(contexto: ContextoColuna) -> bool:
        if contexto.tipo != TipoVariavel.CATEGORICA_NOMINAL:
            return False
        return contexto.cardinalidade <= getattr(contexto.configuracao, limite)

    return verificar


def _decidir_one_hot(contexto: ContextoColuna) -> tuple[str, dict]:
    parametros: dict = {"handle_unknown": "ignore"}
    if contexto.familia == "linear":
        parametros["drop"] = "first"
    if contexto.categorias_raras >= 2:
        parametros["min_frequency"] = contexto.configuracao.limite_categoria_rara
        parametros["handle_unknown"] = "infrequent_if_exist"
    return "one_hot", parametros


def _decidir_alvo(contexto: ContextoColuna) -> tuple[str, dict]:
    # Em regressão, "auto" trataria um alvo inteiro como multiclasse (uma coluna por valor).
    parametros = {
        "target_type": "continuous" if contexto.tarefa == Tarefa.REGRESSAO else "auto",
        "smooth": "auto",
        "cv": 5,
        "random_state": contexto.configuracao.semente_aleatoria,
    }
    return "alvo", parametros


def _decidir_ordinal_arbitrario(contexto: ContextoColuna) -> tuple[str, dict]:
    return "ordinal_arbitrario", {
        "handle_unknown": "use_encoded_value",
        "unknown_value": RESERVA_DESCONHECIDOS,
    }


def _decidir_ordinal(contexto: ContextoColuna) -> tuple[str, dict]:
    return "ordinal", {
        "categories": [list(contexto.ordem or [])],
        "handle_unknown": "use_encoded_value",
        "unknown_value": RESERVA_DESCONHECIDOS,
    }


def _decidir_datetime(contexto: ContextoColuna) -> tuple[str, dict]:
    parametros: dict = {"ciclico": contexto.familia != "arvore"}
    if contexto.dia_primeiro is not None:
        parametros["dia_primeiro"] = contexto.dia_primeiro
    return "componentes_datetime", parametros


def _media_cardinalidade_usa_alvo(contexto: ContextoColuna) -> bool:
    return contexto.tem_alvo and contexto.familia != "arvore"


REGRAS: list[Regra] = [
    Regra(
        "vazamento",
        lambda c: c.vazamento,
        lambda c: ("descartar", {}),
    ),
    Regra(
        "identificador",
        lambda c: c.tipo == TipoVariavel.IDENTIFICADOR,
        lambda c: ("descartar", {}),
    ),
    Regra(
        "constante",
        lambda c: c.tipo == TipoVariavel.CONSTANTE,
        lambda c: ("descartar", {}),
    ),
    Regra(
        "numerica",
        lambda c: c.tipo in TIPOS_NUMERICOS,
        lambda c: ("nenhum", {}),
    ),
    Regra(
        "binaria_numerica",
        lambda c: c.tipo == TipoVariavel.BINARIA and c.ja_numerica,
        lambda c: ("nenhum", {}),
    ),
    Regra(
        "binaria",
        lambda c: c.tipo == TipoVariavel.BINARIA,
        lambda c: ("binario", {"drop": "if_binary", "handle_unknown": "ignore"}),
    ),
    Regra(
        "ordinal",
        lambda c: c.tipo == TipoVariavel.CATEGORICA_ORDINAL,
        _decidir_ordinal,
    ),
    Regra("nominal_baixa", _nominal_ate("limite_cardinalidade_baixa"), _decidir_one_hot),
    Regra(
        "nominal_media_alvo",
        lambda c: (
            _nominal_ate("limite_cardinalidade_media")(c) and _media_cardinalidade_usa_alvo(c)
        ),
        _decidir_alvo,
    ),
    Regra(
        "nominal_media_arvore",
        lambda c: _nominal_ate("limite_cardinalidade_media")(c) and c.familia == "arvore",
        _decidir_ordinal_arbitrario,
    ),
    Regra(
        "nominal_media_sem_alvo",
        lambda c: _nominal_ate("limite_cardinalidade_media")(c) and not c.tem_alvo,
        _decidir_one_hot,
    ),
    Regra(
        "nominal_alta",
        lambda c: c.tipo == TipoVariavel.CATEGORICA_NOMINAL and c.tem_alvo,
        _decidir_alvo,
    ),
    Regra(
        "nominal_alta_sem_alvo",
        lambda c: c.tipo == TipoVariavel.CATEGORICA_NOMINAL,
        _decidir_ordinal_arbitrario,
    ),
    Regra(
        "datetime",
        lambda c: c.tipo == TipoVariavel.DATETIME,
        _decidir_datetime,
    ),
    Regra(
        "texto",
        lambda c: c.tipo == TipoVariavel.TEXTO_LIVRE,
        lambda c: ("tfidf", {"max_features": 100, "strip_accents": "unicode"}),
    ),
]


def registrar_regra(regra: Regra, antes_de: str | None = None) -> None:
    """Insere uma regra própria; a primeira regra que se aplica a uma coluna vence."""
    posicao = len(REGRAS)
    if antes_de is not None:
        posicao = next(i for i, existente in enumerate(REGRAS) if existente.nome == antes_de)
    REGRAS.insert(posicao, regra)


def escolher_regra(contexto: ContextoColuna) -> Regra:
    for regra in REGRAS:
        if regra.aplica(contexto):
            return regra
    raise LookupError(f"nenhuma regra de codificação cobre a coluna '{contexto.coluna}'")


def _parametros_da_justificativa(contexto: ContextoColuna) -> dict:
    return {
        "coluna": contexto.coluna,
        "categorias": contexto.cardinalidade,
        "limite_baixa": contexto.configuracao.limite_cardinalidade_baixa,
        "limite_media": contexto.configuracao.limite_cardinalidade_media,
    }


def _observacoes(contexto: ContextoColuna, codificador: str, parametros: dict) -> list[Achado]:
    coluna = contexto.coluna
    chaves: list[tuple[str, dict]] = []

    if contexto.tipo in TIPOS_NUMERICOS:
        if contexto.familia in FAMILIAS_QUE_EXIGEM_ESCALA:
            chaves.append(("escala_necessaria", {}))
        else:
            chaves.append(("escala_dispensavel", {}))
    if codificador == "one_hot":
        if parametros.get("drop") == "first":
            chaves.append(("drop_primeira", {}))
        if "min_frequency" in parametros:
            chaves.append(
                (
                    "raras_agrupadas",
                    {
                        "n_raras": contexto.categorias_raras,
                        "percentual_limite": contexto.configuracao.limite_categoria_rara * 100.0,
                    },
                )
            )
    if codificador in ("one_hot", "binario", "ordinal", "ordinal_arbitrario", "alvo"):
        chaves.append((f"desconhecidos_{codificador}", {}))
    if codificador == "alvo":
        chaves.append(("alvo_validacao_cruzada", {}))
        if contexto.tarefa == Tarefa.MULTICLASSE:
            chaves.append(("alvo_multiclasse", {}))
        if contexto.familia == "rede_neural":
            chaves.append(("rede_embedding", {}))
    if codificador == "ordinal" and contexto.familia in FAMILIAS_QUE_EXIGEM_ESCALA:
        chaves.append(("ordinal_distancia", {}))
    if codificador == "ordinal_arbitrario":
        chaves.append(("ordem_arbitraria", {}))
    if codificador == "componentes_datetime" and parametros.get("ciclico"):
        chaves.append(("ciclico", {}))
    if contexto.proporcao_ausente > 0 and codificador not in ("descartar", "nenhum"):
        chaves.append(("ausentes", {"percentual": contexto.proporcao_ausente * 100.0}))
    if (
        not contexto.tem_alvo
        and contexto.tipo == TipoVariavel.CATEGORICA_NOMINAL
        and contexto.cardinalidade > contexto.configuracao.limite_cardinalidade_baixa
    ):
        chaves.append(("sem_alvo", {}))

    return [
        Achado(f"codificacao.observacao.{nome}", {"coluna": coluna, **extras}, "baixa", coluna)
        for nome, extras in chaves
    ]


def decidir_coluna(contexto: ContextoColuna) -> DecisaoCodificacao:
    regra = escolher_regra(contexto)
    codificador, parametros = regra.decidir(contexto)
    justificativa = Achado(
        regra.chave_justificativa,
        _parametros_da_justificativa(contexto),
        "baixa",
        contexto.coluna,
    )
    observacoes = _observacoes(contexto, codificador, parametros)
    return DecisaoCodificacao(
        coluna=contexto.coluna,
        tipo=contexto.tipo,
        familia=contexto.familia,
        precisa_codificador=codificador not in ("nenhum", "descartar"),
        codificador_recomendado=codificador,
        justificativa=justificativa,
        observacoes=observacoes,
        parametros=parametros,
    )


def _ja_numerica(serie: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(serie) or pd.api.types.is_bool_dtype(serie)


def recomendar_codificacao(
    tabela: pd.DataFrame,
    tipos: dict[str, TipoVariavel],
    configuracao: Configuracao,
    coluna_alvo: str | None = None,
    tarefa: Tarefa = Tarefa.SEM_ALVO,
    ordens: dict[str, list] | None = None,
    colunas_com_vazamento: set[str] | None = None,
    datas_dia_primeiro: dict[str, bool] | None = None,
) -> dict[str, DecisaoCodificacao]:
    """Aplica a tabela de regras a cada variável explicativa (o alvo fica de fora)."""
    familia = resolver_familia(configuracao.familia_modelo)
    ordens = ordens or {}
    colunas_com_vazamento = colunas_com_vazamento or set()
    decisoes: dict[str, DecisaoCodificacao] = {}
    for coluna, tipo in tipos.items():
        if coluna == coluna_alvo:
            continue
        serie = tabela[coluna]
        proporcoes = serie.dropna().astype(str).value_counts(normalize=True)
        contexto = ContextoColuna(
            coluna=coluna,
            tipo=tipo,
            familia=familia,
            tarefa=tarefa,
            cardinalidade=int(serie.nunique(dropna=True)),
            proporcao_ausente=float(serie.isna().mean()),
            categorias_raras=int((proporcoes < configuracao.limite_categoria_rara).sum()),
            ja_numerica=_ja_numerica(serie),
            ordem=ordens.get(coluna),
            configuracao=configuracao,
            vazamento=coluna in colunas_com_vazamento,
            dia_primeiro=(datas_dia_primeiro or {}).get(coluna),
        )
        decisoes[coluna] = decidir_coluna(contexto)
    return decisoes
