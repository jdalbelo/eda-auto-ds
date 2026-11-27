"""Geração do script `sugestao_preprocessamento.py` (ColumnTransformer + Pipeline do sklearn)."""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from pathlib import Path
from textwrap import indent

from eda_auto_ds.codificacao import FAMILIAS_QUE_EXIGEM_ESCALA, DecisaoCodificacao, resolver_familia
from eda_auto_ds.configuracao import Configuracao
from eda_auto_ds.datas import PADRAO_DIA_MES, converter_dia_mes
from eda_auto_ds.idiomas import Tradutor
from eda_auto_ds.imputacao import DecisaoImputacao
from eda_auto_ds.tipos import TIPOS_NUMERICOS, TipoVariavel

NOME_ARQUIVO = "sugestao_preprocessamento.py"
LARGURA_IMPORTACAO = 88
MODULOS = {
    "ColumnTransformer": "sklearn.compose",
    "FunctionTransformer": "sklearn.preprocessing",
    "IterativeImputer": "sklearn.impute",
    "KNNImputer": "sklearn.impute",
    "MinMaxScaler": "sklearn.preprocessing",
    "OneHotEncoder": "sklearn.preprocessing",
    "OrdinalEncoder": "sklearn.preprocessing",
    "Pipeline": "sklearn.pipeline",
    "PowerTransformer": "sklearn.preprocessing",
    "RobustScaler": "sklearn.preprocessing",
    "SimpleImputer": "sklearn.impute",
    "StandardScaler": "sklearn.preprocessing",
    "TargetEncoder": "sklearn.preprocessing",
    "TfidfVectorizer": "sklearn.feature_extraction.text",
}
CLASSES_DE_IMPUTACAO = {
    "mediana": "SimpleImputer",
    "media": "SimpleImputer",
    "moda": "SimpleImputer",
    "constante": "SimpleImputer",
    "knn": "KNNImputer",
    "iterativa": "IterativeImputer",
}
TRANSFORMACOES_NUMERICAS = {
    "log": "FunctionTransformer(np.log, feature_names_out='one-to-one')",
    "log1p": "FunctionTransformer(np.log1p, feature_names_out='one-to-one')",
    "raiz_quadrada": "FunctionTransformer(np.sqrt, feature_names_out='one-to-one')",
    "box_cox": "PowerTransformer(method='box-cox')",
    "yeo_johnson": "PowerTransformer(method='yeo-johnson')",
}
TRANSFORMACOES_QUE_PADRONIZAM = ("box_cox", "yeo_johnson")


@dataclass
class Passo:
    nome: str
    expressao: str
    classes: set[str]


@dataclass
class Bloco:
    nome: str
    passos: list[Passo]
    colunas: list[str]
    extras: set[str] = field(default_factory=set)


def _literal(valor) -> str:
    """Representação em código Python, com aspas duplas nas strings."""
    if isinstance(valor, str):
        return json.dumps(valor, ensure_ascii=False)
    if isinstance(valor, list | tuple):
        return "[" + ", ".join(_literal(item) for item in valor) + "]"
    return repr(valor)


def _argumentos(parametros: dict) -> str:
    return ", ".join(f"{nome}={_literal(valor)}" for nome, valor in parametros.items())


def _passo_imputador(decisao: DecisaoImputacao) -> Passo:
    classe = CLASSES_DE_IMPUTACAO[decisao.estrategia]
    return Passo("imputador", f"{classe}({_argumentos(decisao.parametros)})", {classe})


def _tratamento_numerico(familia: str, analise: dict | None) -> tuple[str | None, str | None]:
    """Devolve (transformação, escalonador) da coluna numérica; None quando não se aplica."""
    if familia not in FAMILIAS_QUE_EXIGEM_ESCALA:
        return None, None
    analise = analise or {}
    transformacao = analise.get("transformacao", {}).get("transformacao", "nenhuma")
    if transformacao in TRANSFORMACOES_QUE_PADRONIZAM:
        return transformacao, None
    escalonador = analise.get("escala", {}).get("escala", "StandardScaler")
    return (None if transformacao == "nenhuma" else transformacao), escalonador


def _passos_de_tratamento(transformacao: str | None, escalonador: str | None) -> list[Passo]:
    passos = []
    if transformacao is not None:
        expressao = TRANSFORMACOES_NUMERICAS[transformacao]
        passos.append(Passo("transformador", expressao, {expressao.split("(")[0]}))
    if escalonador is not None:
        passos.append(Passo("escalonador", f"{escalonador}()", {escalonador}))
    return passos


def _expressao_pipeline(passos: list[Passo]) -> str:
    if len(passos) == 1:
        return passos[0].expressao
    internos = ", ".join(f"({_literal(p.nome)}, {p.expressao})" for p in passos)
    return f"Pipeline([{internos}])"


def _blocos_numericos(
    colunas: list[str],
    imputacoes: dict[str, DecisaoImputacao],
    familia: str,
    analises: dict[str, dict],
) -> list[Bloco]:
    if not colunas:
        return []
    multivariadas = [imputacoes[c] for c in colunas if imputacoes[c].multivariada]
    if multivariadas:
        return [_bloco_numerico_conjunto(colunas, imputacoes, multivariadas, familia, analises)]

    grupos: dict[tuple, list[str]] = {}
    for coluna in colunas:
        decisao = imputacoes[coluna]
        chave = (
            decisao.estrategia,
            tuple(decisao.parametros.items()),
            *_tratamento_numerico(familia, analises.get(coluna)),
        )
        grupos.setdefault(chave, []).append(coluna)

    blocos = []
    for indice, membros in enumerate(grupos.values(), start=1):
        passos = [_passo_imputador(imputacoes[membros[0]])]
        passos += _passos_de_tratamento(*_tratamento_numerico(familia, analises.get(membros[0])))
        blocos.append(Bloco(f"numericas_{indice}", passos, membros))
    return blocos


def _bloco_numerico_conjunto(
    colunas: list[str],
    imputacoes: dict[str, DecisaoImputacao],
    multivariadas: list[DecisaoImputacao],
    familia: str,
    analises: dict[str, dict],
) -> Bloco:
    """Se alguma numérica pede imputação multivariada, o bloco todo é imputado em conjunto."""
    escolhida = next((d for d in multivariadas if d.estrategia == "iterativa"), multivariadas[0])
    parametros = dict(escolhida.parametros)
    if any(imputacoes[c].indicador_ausencia for c in colunas):
        parametros["add_indicator"] = True
    classe = CLASSES_DE_IMPUTACAO[escolhida.estrategia]
    imputador = Passo(
        "imputador",
        f"{classe}({_argumentos(parametros)}).set_output(transform='pandas')",
        {classe},
    )

    grupos: dict[tuple, list[str]] = {}
    for coluna in colunas:
        tratamento = _tratamento_numerico(familia, analises.get(coluna))
        if tratamento != (None, None):
            grupos.setdefault(tratamento, []).append(coluna)
    classes = {"ColumnTransformer", "Pipeline"}
    entradas = []
    for indice, (tratamento, membros) in enumerate(grupos.items(), start=1):
        passos = _passos_de_tratamento(*tratamento)
        for passo in passos:
            classes |= passo.classes
        nome = _literal(f"tratamento_{indice}")
        entradas.append(f"({nome}, {_expressao_pipeline(passos)}, {_literal(membros)})")
    interno = f"ColumnTransformer([{', '.join(entradas)}], remainder='passthrough')"
    return Bloco("numericas", [imputador, Passo("tratamento", interno, classes)], colunas)


def _passo_ausentes() -> Passo:
    """O SimpleImputer só reconhece np.nan; None e pd.NA precisam ser trocados antes."""
    return Passo(
        "ausentes",
        "FunctionTransformer(padronizar_ausentes, feature_names_out='one-to-one')",
        {"FunctionTransformer"},
    )


def _passo_codificador(decisao: DecisaoCodificacao) -> Passo:
    parametros = dict(decisao.parametros)
    nome = decisao.codificador_recomendado
    if nome in ("one_hot", "binario"):
        parametros["sparse_output"] = False
        classe = "OneHotEncoder"
    elif nome in ("ordinal", "ordinal_arbitrario"):
        classe = "OrdinalEncoder"
    else:
        classe = "TargetEncoder"
    return Passo("codificador", f"{classe}({_argumentos(parametros)})", {classe})


def _blocos_categoricos(
    colunas: list[str],
    codificacoes: dict[str, DecisaoCodificacao],
    imputacoes: dict[str, DecisaoImputacao],
) -> list[Bloco]:
    grupos: dict[tuple, list[str]] = {}
    for coluna in colunas:
        decisao, imputacao = codificacoes[coluna], imputacoes[coluna]
        chave = (
            imputacao.estrategia,
            tuple(imputacao.parametros.items()),
            decisao.codificador_recomendado,
            _argumentos(decisao.parametros),
        )
        grupos.setdefault(chave, []).append(coluna)

    blocos = []
    for indice, membros in enumerate(grupos.values(), start=1):
        passos = [_passo_ausentes(), _passo_imputador(imputacoes[membros[0]])]
        if codificacoes[membros[0]].precisa_codificador:
            passos.append(_passo_codificador(codificacoes[membros[0]]))
        blocos.append(Bloco(f"categoricas_{indice}", passos, membros, {"ausentes"}))
    return blocos


def _blocos_datetime(
    colunas: list[str],
    codificacoes: dict[str, DecisaoCodificacao],
    imputacoes: dict[str, DecisaoImputacao],
    familia: str,
) -> list[Bloco]:
    grupos: dict[tuple, list[str]] = {}
    for coluna in colunas:
        chave = (
            tuple(codificacoes[coluna].parametros.items()),
            tuple(imputacoes[coluna].parametros.items()),
        )
        grupos.setdefault(chave, []).append(coluna)

    blocos = []
    for indice, (chave, membros) in enumerate(grupos.items(), start=1):
        extrator = Passo(
            "extrator",
            "FunctionTransformer(extrair_componentes_datetime, "
            f"kw_args={dict(chave[0])!r}, feature_names_out=nomes_componentes_datetime)",
            {"FunctionTransformer"},
        )
        passos = [extrator, _passo_imputador(imputacoes[membros[0]])]
        if familia in FAMILIAS_QUE_EXIGEM_ESCALA:
            passos.append(Passo("escalonador", "StandardScaler()", {"StandardScaler"}))
        extras = {"datetime"}
        if "dia_primeiro" in dict(chave[0]):
            extras.add("dia_mes")
        blocos.append(Bloco(f"datas_{indice}", passos, membros, extras))
    return blocos


def _blocos_texto(
    colunas: list[str],
    codificacoes: dict[str, DecisaoCodificacao],
    imputacoes: dict[str, DecisaoImputacao],
) -> list[Bloco]:
    blocos = []
    for indice, coluna in enumerate(colunas, start=1):
        passos = [
            _passo_ausentes(),
            _passo_imputador(imputacoes[coluna]),
            Passo("achatador", "FunctionTransformer(achatar_coluna)", {"FunctionTransformer"}),
            Passo(
                "vetorizador",
                f"TfidfVectorizer({_argumentos(codificacoes[coluna].parametros)})",
                {"TfidfVectorizer"},
            ),
        ]
        blocos.append(Bloco(f"texto_{indice}", passos, [coluna], {"ausentes", "texto"}))
    return blocos


def montar_blocos(
    codificacoes: dict[str, DecisaoCodificacao],
    imputacoes: dict[str, DecisaoImputacao],
    tipos: dict[str, TipoVariavel],
    familia: str,
    analises_numericas: dict[str, dict],
) -> list[Bloco]:
    numericas, categoricas, datas, textos = [], [], [], []
    for coluna, decisao in codificacoes.items():
        if decisao.codificador_recomendado == "descartar":
            continue
        tipo = tipos[coluna]
        if tipo in TIPOS_NUMERICOS:
            numericas.append(coluna)
        elif tipo == TipoVariavel.DATETIME:
            datas.append(coluna)
        elif tipo == TipoVariavel.TEXTO_LIVRE:
            textos.append(coluna)
        else:
            categoricas.append(coluna)
    return [
        *_blocos_numericos(numericas, imputacoes, familia, analises_numericas),
        *_blocos_categoricos(categoricas, codificacoes, imputacoes),
        *_blocos_datetime(datas, codificacoes, imputacoes, familia),
        *_blocos_texto(textos, codificacoes, imputacoes),
    ]


def _linha_de_importacao(modulo: str, nomes: str) -> str:
    linha = f"from {modulo} import {nomes}"
    if len(linha) <= LARGURA_IMPORTACAO:
        return linha
    itens = "".join(f"    {nome},\n" for nome in nomes.split(", "))
    return f"from {modulo} import (\n{itens})"


def _importacoes(classes: set[str], usa_numpy: bool, usa_pandas: bool, usa_re: bool) -> str:
    linhas = ["import re\n"] if usa_re else []
    if usa_numpy:
        linhas.append("import numpy as np")
    if usa_pandas:
        linhas.append("import pandas as pd")
    por_modulo: dict[str, str] = {}
    for classe in sorted(classes):
        modulo = MODULOS[classe]
        anteriores = por_modulo.get(modulo, "")
        por_modulo[modulo] = f"{anteriores}, {classe}" if anteriores else classe
    importacoes = {
        modulo: _linha_de_importacao(modulo, nomes) for modulo, nomes in por_modulo.items()
    }
    if "IterativeImputer" in classes:
        importacoes["sklearn.experimental"] = (
            "from sklearn.experimental import enable_iterative_imputer  # noqa: F401"
        )
    linhas += [importacoes[modulo] for modulo in sorted(importacoes)]
    return "\n".join(linhas)


def _funcoes_auxiliares(extras: set[str], tradutor: Tradutor) -> str:
    texto = []
    argumento_dia = ", dia_primeiro: bool | None = None" if "dia_mes" in extras else ""
    conversao = 'pd.to_datetime(tabela[coluna], errors="coerce")'
    if "dia_mes" in extras:
        conversao = "_ler_datas(tabela[coluna], dia_primeiro)"
        texto.append(
            f'''
PADRAO_DIA_MES = r"{PADRAO_DIA_MES}"


{inspect.getsource(converter_dia_mes)}

def _ler_datas(serie: pd.Series, dia_primeiro: bool | None) -> pd.Series:
    if dia_primeiro is None or pd.api.types.is_datetime64_any_dtype(serie):
        return pd.to_datetime(serie, errors="coerce")
    return converter_dia_mes(serie, dia_primeiro)

'''
        )
    if "datetime" in extras:
        texto.append(
            f'''

def _nomes_das_componentes(coluna: str, ciclico: bool) -> list[str]:
    nomes = [f"{{coluna}}_ano", f"{{coluna}}_mes", f"{{coluna}}_dia_semana"]
    if ciclico:
        nomes += [
            f"{{coluna}}_mes_seno",
            f"{{coluna}}_mes_cosseno",
            f"{{coluna}}_dia_semana_seno",
            f"{{coluna}}_dia_semana_cosseno",
        ]
    return nomes


def extrair_componentes_datetime(
    tabela: pd.DataFrame, ciclico: bool = False{argumento_dia}
) -> pd.DataFrame:
    """{tradutor.t("preprocessamento.doc_datetime")}"""
    componentes = {{}}
    for coluna in tabela.columns:
        datas = {conversao}
        nomes = _nomes_das_componentes(coluna, ciclico)
        componentes[nomes[0]] = datas.dt.year
        componentes[nomes[1]] = datas.dt.month
        componentes[nomes[2]] = datas.dt.day_of_week
        if ciclico:
            componentes[nomes[3]] = np.sin(2 * np.pi * datas.dt.month / 12)
            componentes[nomes[4]] = np.cos(2 * np.pi * datas.dt.month / 12)
            componentes[nomes[5]] = np.sin(2 * np.pi * datas.dt.day_of_week / 7)
            componentes[nomes[6]] = np.cos(2 * np.pi * datas.dt.day_of_week / 7)
    return pd.DataFrame(componentes, index=tabela.index)


def nomes_componentes_datetime(transformador, nomes_entrada):
    ciclico = transformador.kw_args["ciclico"]
    return np.array([n for c in nomes_entrada for n in _nomes_das_componentes(c, ciclico)])

'''
        )
    if "ausentes" in extras:
        texto.append(
            f'''

def padronizar_ausentes(tabela: pd.DataFrame) -> pd.DataFrame:
    """{tradutor.t("preprocessamento.doc_ausentes")}"""
    return tabela.apply(
        lambda coluna: coluna
        if pd.api.types.is_numeric_dtype(coluna)
        else coluna.astype(object).where(coluna.notna(), np.nan)
    )

'''
        )
    if "texto" in extras:
        texto.append(
            f'''

def achatar_coluna(valores) -> np.ndarray:
    """{tradutor.t("preprocessamento.doc_achatar")}"""
    return np.asarray(valores).ravel()

'''
        )
    return "".join(f"\n\n{bloco.strip()}\n" for bloco in texto)


def _entrada_do_bloco(bloco: Bloco) -> str:
    if len(bloco.passos) == 1:
        transformador = bloco.passos[0].expressao
    else:
        passos = "\n".join(
            f"                    ({_literal(p.nome)}, {p.expressao})," for p in bloco.passos
        )
        transformador = f"Pipeline(\n                [\n{passos}\n                ]\n            )"
    return (
        f"        (\n            {_literal(bloco.nome)},\n            {transformador},\n"
        f"            {_literal(bloco.colunas)},\n        ),"
    )


def gerar_codigo_preprocessamento(
    codificacoes: dict[str, DecisaoCodificacao],
    imputacoes: dict[str, DecisaoImputacao],
    tipos: dict[str, TipoVariavel],
    configuracao: Configuracao,
    coluna_alvo: str | None,
    analises_numericas: dict[str, dict] | None = None,
) -> str:
    """Monta o texto do script que reproduz as recomendações de imputação e codificação."""
    tradutor = Tradutor(configuracao.idioma)
    familia = resolver_familia(configuracao.familia_modelo)
    blocos = montar_blocos(codificacoes, imputacoes, tipos, familia, analises_numericas or {})
    classes = {"ColumnTransformer", "Pipeline"}.union(
        *(p.classes for b in blocos for p in b.passos)
    )
    extras = set().union(*(bloco.extras for bloco in blocos))
    usa_numpy = bool(extras) or any("np." in p.expressao for b in blocos for p in b.passos)
    usa_pandas = bool(extras & {"ausentes", "datetime"})
    descartadas = [c for c, d in codificacoes.items() if d.codificador_recomendado == "descartar"]
    entradas = indent("\n".join(_entrada_do_bloco(bloco) for bloco in blocos), "    ")

    return f'''"""{tradutor.t("preprocessamento.cabecalho")}"""

{_importacoes(classes, usa_numpy, usa_pandas, "dia_mes" in extras)}

COLUNA_ALVO = {_literal(coluna_alvo)}
COLUNAS_DESCARTADAS = {_literal(descartadas)}
FAMILIA_MODELO = {_literal(familia)}
{_funcoes_auxiliares(extras, tradutor)}

def construir_preprocessador() -> ColumnTransformer:
    """{tradutor.t("preprocessamento.doc_preprocessador")}"""
    return ColumnTransformer(
        [
{entradas}
        ],
        remainder="drop",
    )


def construir_pipeline(modelo) -> Pipeline:
    """{tradutor.t("preprocessamento.doc_pipeline")}"""
    return Pipeline([("preprocessamento", construir_preprocessador()), ("modelo", modelo)])
'''


def salvar_sugestao(codigo: str, pasta: str | Path) -> Path:
    caminho = Path(pasta) / NOME_ARQUIVO
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(codigo, encoding="utf-8")
    return caminho
