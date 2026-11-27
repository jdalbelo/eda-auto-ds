"""Orquestra todas as análises; a falha de uma etapa vira aviso e as demais seguem."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from eda_auto_ds.achados import Achado, ordenar_por_severidade, remover_duplicados
from eda_auto_ds.analise_alvo import (
    analisar_alvo_regressao,
    analisar_classes,
    calcular_informacao_mutua,
    gerar_achado_divisao,
    gerar_achados_ranking,
    ranquear_variaveis,
    sugerir_divisao,
)
from eda_auto_ds.ausentes import avaliar_mecanismo_ausencia, resumir_ausentes, testar_mcar_little
from eda_auto_ds.bivariada import (
    associar_categoricas,
    calcular_multicolinearidade,
    comparar_numericas_por_categoricas,
    correlacionar_numericas,
    gerar_achados_bivariada,
)
from eda_auto_ds.carregamento import amostrar, carregar_tabela, substituir_tokens_ausentes
from eda_auto_ds.codificacao import recomendar_codificacao
from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.datas import detectar_formato_dia_mes, gerar_achados_datas
from eda_auto_ds.imputacao import recomendar_imputacao
from eda_auto_ds.preprocessamento import gerar_codigo_preprocessamento
from eda_auto_ds.qualidade import (
    analisar_duplicatas,
    classificar_colunas_problematicas,
    detectar_inconsistencias,
    detectar_leakage,
    gerar_achados,
    resumir_dimensoes,
)
from eda_auto_ds.resultado import ResultadoAnalise
from eda_auto_ds.temporal import (
    analisar_datetime,
    detectar_serie_temporal,
    gerar_achado_estacionariedade,
    testar_estacionariedade,
)
from eda_auto_ds.tipos import (
    TIPOS_CATEGORICOS,
    TIPOS_NUMERICOS,
    Tarefa,
    TipoVariavel,
    converter_colunas,
    inferir_tarefa,
    inferir_tipos,
    obter_ordens,
)
from eda_auto_ds.univariada import analisar_categorica, analisar_numerica

logger = logging.getLogger("eda_auto_ds")

LIMITE_COLUNAS_BIVARIADA = 40
LIMITE_SERIES_ESTACIONARIEDADE = 10
LIMITE_COLUNAS_GRAFICOS = 12
LIMITE_PONTOS_GRAFICOS = 2000
TAREFAS_GENERICAS = ("classificacao", "classification")


class Etapas:
    """Executa cada análise isolada: se falhar, registra o aviso e devolve o valor padrão."""

    def __init__(self) -> None:
        self.avisos: list[Achado] = []

    def executar(self, nome: str, funcao: Callable, *argumentos, padrao=None):
        try:
            return funcao(*argumentos)
        except Exception as erro:
            logger.warning("etapa '%s' falhou e foi ignorada: %s", nome, erro)
            self.avisos.append(
                Achado("avisos.etapa_falhou", {"etapa": nome, "erro": str(erro)}, "media")
            )
            return padrao


def resolver_tarefa(
    informada: str | None, serie_alvo: pd.Series, tipo_alvo: TipoVariavel
) -> tuple[Tarefa, bool]:
    if informada in TAREFAS_GENERICAS:
        binaria = serie_alvo.nunique(dropna=True) == 2
        return (Tarefa.CLASSIFICACAO_BINARIA if binaria else Tarefa.MULTICLASSE), False
    if informada is not None and informada not in {t.value for t in Tarefa}:
        validas = ", ".join(sorted({t.value for t in Tarefa} | set(TAREFAS_GENERICAS)))
        raise ValueError(f"tarefa '{informada}' desconhecida; use uma de {validas}")
    return inferir_tarefa(serie_alvo, tipo_alvo, informada)


def _recolher_achados(resultado: dict | None, destino: list[Achado]) -> dict:
    if resultado is None:
        return {}
    destino.extend(resultado.pop("achados", []))
    return resultado


def _qualidade(contexto: dict, etapas: Etapas) -> tuple[dict, list[Achado]]:
    bruta, tabela, tipos = contexto["bruta"], contexto["tabela"], contexto["tipos"]
    configuracao, alvo = contexto["configuracao"], contexto["alvo"]

    ausentes = etapas.executar("qualidade.ausentes", resumir_ausentes, tabela, padrao={})
    ausentes["mcar"] = etapas.executar(
        "qualidade.mcar",
        testar_mcar_little,
        tabela,
        tipos,
        configuracao,
        padrao={"aplicavel": False, "motivo": "falhou"},
    )
    ausentes["mecanismo"] = etapas.executar(
        "qualidade.mecanismo",
        avaliar_mecanismo_ausencia,
        tabela,
        tipos,
        configuracao,
        alvo,
        padrao={},
    )
    resultado = {
        "dimensoes": resumir_dimensoes(bruta),
        "duplicatas": etapas.executar(
            "qualidade.duplicatas", analisar_duplicatas, bruta, padrao={}
        ),
        "inconsistencias": etapas.executar(
            "qualidade.inconsistencias",
            detectar_inconsistencias,
            tabela,
            contexto["contagem_tokens"],
            padrao={},
        ),
        "problematicas": etapas.executar(
            "qualidade.problematicas",
            classificar_colunas_problematicas,
            tabela,
            tipos,
            configuracao,
            padrao={},
        ),
        "ausentes": ausentes,
        "leakage": [],
    }
    if alvo is not None:
        resultado["leakage"] = etapas.executar(
            "qualidade.leakage",
            detectar_leakage,
            contexto["tabela_alvo"],
            tipos,
            alvo,
            contexto["tarefa"],
            configuracao,
            padrao=[],
        )
    achados = etapas.executar("qualidade.achados", gerar_achados, resultado, padrao=[])
    return resultado, achados


def _colunas_a_descartar_por_vazamento(
    suspeitas: list[dict], configuracao: Configuracao
) -> set[str]:
    """Só a associação quase perfeita descarta; a suspeita pelo nome fica para revisão humana."""
    quase_perfeitas = {
        item["coluna"] for item in suspeitas if item["motivo"] == "associacao_quase_perfeita"
    }
    return quase_perfeitas - set(configuracao.manter_colunas_com_vazamento)


def _univariada(contexto: dict, etapas: Etapas) -> tuple[dict, list[Achado]]:
    tabela, tipos, configuracao = contexto["tabela"], contexto["tipos"], contexto["configuracao"]
    achados: list[Achado] = []
    resultado: dict = {"numericas": {}, "categoricas": {}, "datetime": {}, "estacionariedade": {}}

    for coluna, tipo in tipos.items():
        nome = f"univariada.{coluna}"
        if tipo in TIPOS_NUMERICOS:
            analise = etapas.executar(nome, analisar_numerica, tabela[coluna], coluna, configuracao)
            if analise is not None:
                resultado["numericas"][coluna] = _recolher_achados(analise, achados)
        elif tipo in TIPOS_CATEGORICOS:
            analise = etapas.executar(
                nome, analisar_categorica, tabela[coluna], coluna, configuracao
            )
            if analise is not None:
                resultado["categoricas"][coluna] = _recolher_achados(analise, achados)
        elif tipo == TipoVariavel.DATETIME:
            analise = etapas.executar(nome, analisar_datetime, tabela[coluna], coluna, configuracao)
            if analise is not None:
                resultado["datetime"][coluna] = _recolher_achados(analise, achados)

    estacionariedade, achados_adf = etapas.executar(
        "temporal.estacionariedade", _estacionariedade, contexto, padrao=({}, [])
    )
    resultado["estacionariedade"] = estacionariedade
    return resultado, achados + achados_adf


def _estacionariedade(contexto: dict) -> tuple[dict, list[Achado]]:
    tabela, tipos = contexto["tabela"], contexto["tipos"]
    coluna_tempo = detectar_serie_temporal(tabela, tipos)
    if coluna_tempo is None:
        return {}, []
    ordenada = tabela.sort_values(coluna_tempo)
    alfa = contexto["configuracao"].nivel_significancia
    numericas = [c for c, t in tipos.items() if t in TIPOS_NUMERICOS]
    resultado: dict = {"coluna_tempo": coluna_tempo, "series": {}}
    achados: list[Achado] = []
    for coluna in numericas[:LIMITE_SERIES_ESTACIONARIEDADE]:
        teste = testar_estacionariedade(ordenada[coluna], alfa)
        if teste["aplicavel"]:
            resultado["series"][coluna] = teste
            achados.append(gerar_achado_estacionariedade(coluna, teste, alfa))
    return resultado, achados


def _bivariada(contexto: dict, etapas: Etapas) -> tuple[dict, list[Achado]]:
    tabela, tipos, configuracao = contexto["tabela"], contexto["tipos"], contexto["configuracao"]
    numericas = [c for c, t in tipos.items() if t in TIPOS_NUMERICOS][:LIMITE_COLUNAS_BIVARIADA]
    categoricas = [
        c
        for c, t in tipos.items()
        if t in TIPOS_CATEGORICOS and tabela[c].nunique() <= configuracao.limite_cardinalidade_media
    ][:LIMITE_COLUNAS_BIVARIADA]

    resultado: dict = {}
    if len(numericas) >= 2:
        resultado["correlacoes"] = etapas.executar(
            "bivariada.correlacoes", correlacionar_numericas, tabela, numericas, configuracao
        )
        explicativas = [c for c in numericas if c != contexto["alvo"]]
        if len(explicativas) >= 2:
            resultado["multicolinearidade"] = etapas.executar(
                "bivariada.multicolinearidade",
                calcular_multicolinearidade,
                tabela,
                explicativas,
                configuracao,
            )
    if len(categoricas) >= 2:
        resultado["categoricas"] = etapas.executar(
            "bivariada.categoricas", associar_categoricas, tabela, categoricas, configuracao
        )
    if numericas and categoricas:
        resultado["grupos"] = etapas.executar(
            "bivariada.grupos",
            comparar_numericas_por_categoricas,
            tabela,
            numericas,
            categoricas,
            configuracao,
        )
    resultado = {nome: valor for nome, valor in resultado.items() if valor is not None}
    achados = etapas.executar(
        "bivariada.achados", gerar_achados_bivariada, resultado, configuracao, padrao=[]
    )
    return resultado, achados


def _analise_alvo(contexto: dict, etapas: Etapas) -> tuple[dict, list[Achado]]:
    alvo, tarefa = contexto["alvo"], contexto["tarefa"]
    tabela, tipos, configuracao = (
        contexto["tabela_alvo"],
        contexto["tipos"],
        contexto["configuracao"],
    )
    achados: list[Achado] = []
    resultado: dict = {}

    if tarefa == Tarefa.REGRESSAO:
        analise = etapas.executar(
            "alvo.distribuicao", analisar_alvo_regressao, tabela[alvo], alvo, configuracao
        )
        resultado["distribuicao"] = _recolher_achados(analise, achados)
    else:
        analise = etapas.executar("alvo.classes", analisar_classes, tabela[alvo], alvo)
        resultado["classes"] = _recolher_achados(analise, achados)

    informacao = etapas.executar(
        "alvo.informacao_mutua",
        calcular_informacao_mutua,
        tabela,
        tipos,
        alvo,
        tarefa,
        configuracao,
        padrao={},
    )
    ranking = etapas.executar(
        "alvo.ranking", ranquear_variaveis, tabela, tipos, alvo, tarefa, configuracao, informacao
    )
    if ranking is not None:
        resultado["ranking"] = ranking
        achados += etapas.executar(
            "alvo.achados_ranking", gerar_achados_ranking, alvo, ranking, configuracao, padrao=[]
        )
    divisao = etapas.executar("alvo.divisao", sugerir_divisao, tabela, tipos, alvo, tarefa)
    if divisao is not None:
        resultado["divisao"] = divisao
        achados.append(gerar_achado_divisao(alvo, divisao))
    return resultado, achados


def _amostras_para_graficos(contexto: dict) -> dict[str, np.ndarray]:
    tabela, semente = contexto["tabela"], contexto["configuracao"].semente_aleatoria
    amostras = {}
    numericas = [c for c, t in contexto["tipos"].items() if t in TIPOS_NUMERICOS]
    for coluna in numericas[:LIMITE_COLUNAS_GRAFICOS]:
        valores = pd.to_numeric(tabela[coluna], errors="coerce").dropna()
        if len(valores) > LIMITE_PONTOS_GRAFICOS:
            valores = valores.sample(LIMITE_PONTOS_GRAFICOS, random_state=semente)
        amostras[coluna] = valores.to_numpy(dtype=float)
    return amostras


def _preparar_contexto(origem, alvo, tarefa_informada, configuracao) -> dict:
    bruta = carregar_tabela(origem)
    if alvo is not None and alvo not in bruta.columns:
        raise ValueError(f"coluna alvo '{alvo}' não existe nos dados")
    bruta, contagem_tokens = substituir_tokens_ausentes(bruta)
    tabela, amostrada = amostrar(
        bruta, configuracao.limite_linhas_amostragem, configuracao.semente_aleatoria
    )
    tipos = inferir_tipos(tabela, configuracao)
    # a ordem de dia e mês é decidida na coluna inteira, antes da amostragem
    formatos_data = {}
    for coluna, tipo in tipos.items():
        if tipo == TipoVariavel.DATETIME:
            formato = detectar_formato_dia_mes(bruta[coluna], configuracao.datas_dia_primeiro)
            if formato is not None:
                formatos_data[coluna] = formato
    tabela = converter_colunas(tabela, tipos, formatos_data)

    tarefa, inferida = Tarefa.SEM_ALVO, False
    tabela_alvo = tabela
    if alvo is not None:
        tarefa, inferida = resolver_tarefa(tarefa_informada, tabela[alvo], tipos[alvo])
        tabela_alvo = tabela.dropna(subset=[alvo])
    return {
        "bruta": bruta,
        "tabela": tabela,
        "tabela_alvo": tabela_alvo,
        "tipos": tipos,
        "alvo": alvo,
        "tarefa": tarefa,
        "tarefa_inferida": inferida,
        "contagem_tokens": contagem_tokens,
        "formatos_data": formatos_data,
        "configuracao": configuracao,
        "amostragem": {
            "aplicada": amostrada,
            "linhas_originais": len(bruta),
            "linhas_analisadas": len(tabela),
        },
    }


def executar_analise(
    origem: str | Path | pd.DataFrame,
    alvo: str | None = None,
    tarefa: str | None = None,
    configuracao: Configuracao | None = None,
) -> ResultadoAnalise:
    configuracao = configuracao or Configuracao()
    etapas = Etapas()
    contexto = _preparar_contexto(origem, alvo, tarefa, configuracao)
    tipos, tabela = contexto["tipos"], contexto["tabela"]

    qualidade, achados_qualidade = _qualidade(contexto, etapas)
    univariada, achados_univariada = _univariada(contexto, etapas)
    bivariada, achados_bivariada = _bivariada(contexto, etapas)
    analise_alvo: dict = {}
    achados_alvo: list[Achado] = []
    if alvo is not None:
        analise_alvo, achados_alvo = _analise_alvo(contexto, etapas)

    ordens = obter_ordens(tabela, tipos, configuracao)
    codificacao = etapas.executar(
        "codificacao",
        recomendar_codificacao,
        tabela,
        tipos,
        configuracao,
        alvo,
        contexto["tarefa"],
        ordens,
        _colunas_a_descartar_por_vazamento(qualidade["leakage"], configuracao),
        {c: formato.dia_primeiro for c, formato in contexto["formatos_data"].items()},
        padrao={},
    )
    imputacao = etapas.executar(
        "imputacao",
        recomendar_imputacao,
        tabela,
        tipos,
        configuracao,
        qualidade["ausentes"].get("mecanismo", {}),
        univariada["numericas"],
        alvo,
        padrao={},
    )
    codigo = ""
    if codificacao and imputacao:
        codigo = etapas.executar(
            "preprocessamento",
            gerar_codigo_preprocessamento,
            codificacao,
            imputacao,
            tipos,
            configuracao,
            alvo,
            univariada["numericas"],
            padrao="",
        )

    achados = [
        *achados_qualidade,
        *gerar_achados_datas(contexto["formatos_data"]),
        *achados_univariada,
        *achados_bivariada,
        *achados_alvo,
    ]
    if contexto["amostragem"]["aplicada"]:
        achados.append(Achado("avisos.amostragem", dict(contexto["amostragem"]), "baixa"))
    return ResultadoAnalise(
        configuracao=configuracao,
        origem="DataFrame" if isinstance(origem, pd.DataFrame) else str(origem),
        dimensoes=qualidade["dimensoes"],
        amostragem=contexto["amostragem"],
        tipos=tipos,
        alvo=alvo,
        tarefa=contexto["tarefa"],
        tarefa_inferida=contexto["tarefa_inferida"],
        qualidade=qualidade,
        univariada=univariada,
        bivariada=bivariada,
        analise_alvo=analise_alvo,
        codificacao=codificacao,
        imputacao=imputacao,
        codigo_preprocessamento=codigo,
        achados=ordenar_por_severidade(remover_duplicados(achados)),
        avisos=etapas.avisos,
        amostras_numericas=_amostras_para_graficos(contexto),
    )
