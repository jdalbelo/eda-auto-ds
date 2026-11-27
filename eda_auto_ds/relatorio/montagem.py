"""Monta o documento do relatório (seções e blocos) já no idioma escolhido."""

from __future__ import annotations

from datetime import datetime

from eda_auto_ds.achados import SEVERIDADES, Achado
from eda_auto_ds.codificacao import resolver_familia
from eda_auto_ds.idiomas import Tradutor
from eda_auto_ds.relatorio import graficos
from eda_auto_ds.resultado import ResultadoAnalise

LIMITE_DESTAQUES = 8
LIMITE_PARES = 15
LIMITE_COMPARACOES = 20
LIMITE_GRAFICOS_NUMERICOS = 8
LIMITE_BARRAS = 20
PREFIXOS_POR_SECAO = {
    "achados.": "qualidade",
    "avisos.": "visao_geral",
    "univariada.": "univariada",
    "temporal.": "univariada",
    "bivariada.": "bivariada",
    "alvo.": "alvo",
}
NIVEIS_DE_ATENCAO_DAS_CLASSES = ("moderado", "severo")


def paragrafo(texto: str) -> dict:
    return {"tipo": "paragrafo", "texto": texto}


def lista(itens: list[str], ordenada: bool = False) -> dict:
    return {"tipo": "lista", "itens": itens, "ordenada": ordenada}


def tabela(titulo: str, colunas: list[str], linhas: list[list[str]]) -> dict:
    return {"tipo": "tabela", "titulo": titulo, "colunas": colunas, "linhas": linhas}


def imagem(titulo: str, dados_base64: str) -> dict:
    return {"tipo": "imagem", "titulo": titulo, "dados": dados_base64}


def codigo(texto: str) -> dict:
    return {"tipo": "codigo", "texto": texto}


class Montador:
    def __init__(self, resultado: ResultadoAnalise, com_graficos: bool = True):
        self.resultado = resultado
        self.com_graficos = com_graficos
        self.t = Tradutor(resultado.configuracao.idioma)

    def _texto(self, achado: Achado) -> str:
        return self.t.t(achado.chave, **achado.parametros)

    def _rotulo(self, chave: str) -> str:
        return self.t.t(f"relatorio.{chave}")

    def _cabecalho(self, nomes: list[str]) -> list[str]:
        return [self._rotulo(f"colunas.{nome}") for nome in nomes]

    def _n(self, valor, casas: int = 3) -> str:
        if valor is None:
            return "—"
        if isinstance(valor, bool):
            return self.t.t("geral.sim" if valor else "geral.nao")
        if isinstance(valor, float):
            return self.t.numero(valor, casas)
        return str(valor)

    def _percentual(self, valor: float | None) -> str:
        return "—" if valor is None else f"{self.t.numero(float(valor), 1)}%"

    def _p(self, valor: float | None) -> str:
        return "—" if valor is None else self.t.p_valor(valor).replace("= ", "")

    def _nome(self, nome: str) -> str:
        return self.t.textos.get(f"nomes.{nome}", nome)

    def _magnitude(self, nome: str | None) -> str:
        return "—" if nome is None else self.t.textos.get(f"relatorio.magnitudes.{nome}", nome)

    def _item_de_achado(self, achado: Achado) -> dict:
        return {
            "severidade": achado.severidade,
            "rotulo": self.t.t(f"severidades.{achado.severidade}"),
            "texto": self._texto(achado),
        }

    def _achados_da_secao(self, secao: str) -> dict | None:
        itens = [
            self._item_de_achado(achado)
            for achado in self.resultado.achados
            if any(
                achado.chave.startswith(prefixo) and destino == secao
                for prefixo, destino in PREFIXOS_POR_SECAO.items()
            )
        ]
        return {"tipo": "achados", "itens": itens} if itens else None

    def _secao(self, identificador: str, blocos: list[dict | None]) -> dict:
        return {
            "id": identificador,
            "titulo": self.t.t(f"secoes.{identificador}"),
            "blocos": [bloco for bloco in blocos if bloco is not None],
        }

    def montar(self) -> dict:
        resultado = self.resultado
        secoes = [
            self.resumo_executivo(),
            self.visao_geral(),
            self.qualidade(),
            self.univariada(),
            self.bivariada(),
        ]
        if resultado.alvo is not None:
            secoes.append(self.alvo())
        secoes += [self.codificacao(), self.imputacao(), self.codigo()]
        if resultado.avisos:
            secoes.append(self.avisos())
        data = datetime.now().strftime("%Y-%m-%d %H:%M")
        return {
            "titulo": self.t.t("geral.titulo_relatorio"),
            "idioma": resultado.configuracao.idioma,
            "gerado_em": self.t.t("geral.gerado_em", data=data),
            "origem": resultado.origem,
            "indice": [{"id": s["id"], "titulo": s["titulo"]} for s in secoes],
            "secoes": secoes,
        }

    def resumo_executivo(self) -> dict:
        resultado = self.resultado
        contagem = dict.fromkeys(SEVERIDADES, 0)
        for achado in resultado.achados:
            contagem[achado.severidade] += 1
        destaques = [
            self._item_de_achado(achado)
            for achado in resultado.achados
            if achado.severidade != "baixa"
        ][:LIMITE_DESTAQUES]
        contagem_texto = self.t.t("relatorio.resumo.contagem", **contagem)
        return {
            "id": "resumo_executivo",
            "titulo": self.t.t("geral.resumo_executivo"),
            "blocos": [
                lista(self._itens_de_visao()),
                paragrafo(contagem_texto),
                {"tipo": "achados", "itens": destaques} if destaques else None,
                paragrafo(self._rotulo("resumo.proximos_passos")),
                lista(self._checklist(), ordenada=True),
            ],
        }

    def _itens_de_visao(self) -> list[str]:
        resultado = self.resultado
        itens = [
            self.t.t(
                "relatorio.visao.dimensoes",
                linhas=resultado.dimensoes["linhas"],
                colunas=resultado.dimensoes["colunas"],
            )
        ]
        if resultado.alvo is None:
            itens.append(self.t.t("geral.sem_alvo"))
        else:
            origem = "inferida" if resultado.tarefa_inferida else "informada"
            itens.append(
                self.t.t(
                    "relatorio.visao.alvo",
                    alvo=resultado.alvo,
                    tarefa=self.t.t(f"tarefas.{resultado.tarefa.value}"),
                    origem=self.t.t(f"relatorio.origem_tarefa.{origem}"),
                )
            )
        if resultado.amostragem["aplicada"]:
            itens.append(
                self.t.t(
                    "geral.amostragem_usada",
                    total=resultado.amostragem["linhas_originais"],
                    amostra=resultado.amostragem["linhas_analisadas"],
                    semente=resultado.configuracao.semente_aleatoria,
                )
            )
        return itens

    def _checklist(self) -> list[str]:
        resultado = self.resultado
        qualidade = resultado.qualidade
        passos: list[str] = []

        def adicionar(chave: str, **parametros) -> None:
            passos.append(self.t.t(f"relatorio.checklist.{chave}", **parametros))

        leakage = [item["coluna"] for item in qualidade.get("leakage", [])]
        if leakage:
            adicionar("leakage", colunas=", ".join(leakage))
        duplicadas = qualidade.get("duplicatas", {}).get("linhas_duplicadas", 0)
        if duplicadas:
            adicionar("duplicatas", quantidade=duplicadas)
        descartar = [
            coluna
            for coluna, decisao in resultado.codificacao.items()
            if decisao.codificador_recomendado == "descartar"
            # vazamento tem item próprio no checklist e pode ter muito valor preditivo
            and not decisao.justificativa.chave.endswith(".vazamento")
        ]
        if descartar:
            adicionar("descartar", colunas=", ".join(descartar))
        com_ausentes = [c for c, d in resultado.imputacao.items() if not d.preventiva]
        if com_ausentes:
            adicionar("ausentes", colunas=", ".join(com_ausentes))
        nivel = resultado.analise_alvo.get("classes", {}).get("nivel")
        if nivel in NIVEIS_DE_ATENCAO_DAS_CLASSES:
            adicionar(
                "desbalanceamento", nivel=self.t.t(f"relatorio.niveis_desbalanceamento.{nivel}")
            )
        vif_alto = resultado.bivariada.get("multicolinearidade", {}).get("colunas_vif_alto")
        if vif_alto:
            adicionar("colinearidade", colunas=", ".join(vif_alto))
        divisao = resultado.analise_alvo.get("divisao")
        if divisao:
            estrategia = self.t.t(f"relatorio.estrategias_divisao.{divisao['estrategia']}")
            adicionar("divisao", estrategia=estrategia)
        adicionar("pipeline")
        return passos

    def visao_geral(self) -> dict:
        resultado = self.resultado
        dimensoes = resultado.dimensoes
        ausentes = resultado.qualidade.get("ausentes", {}).get("por_coluna", {})
        tipos = [
            [
                coluna,
                self.t.t(f"tipos.{tipo.value}"),
                self._percentual(ausentes.get(coluna, {}).get("percentual", 0.0)),
            ]
            for coluna, tipo in resultado.tipos.items()
        ]
        return self._secao(
            "visao_geral",
            [
                tabela(
                    self._rotulo("visao.titulo_dimensoes"),
                    self._cabecalho(["indicador", "valor"]),
                    [
                        [self._rotulo("visao.linhas"), str(dimensoes["linhas"])],
                        [self._rotulo("visao.colunas"), str(dimensoes["colunas"])],
                        [self._rotulo("visao.memoria"), self._n(dimensoes.get("memoria_mb"))],
                    ],
                ),
                tabela(
                    self._rotulo("visao.titulo_tipos"),
                    self._cabecalho(["variavel", "tipo", "ausentes"]),
                    tipos,
                ),
                self._achados_da_secao("visao_geral"),
            ],
        )

    def qualidade(self) -> dict:
        qualidade = self.resultado.qualidade
        ausentes = qualidade.get("ausentes", {})
        mecanismo = ausentes.get("mecanismo", {})
        linhas = [
            [
                coluna,
                str(item["quantidade"]),
                self._percentual(item["percentual"]),
                self.t.t(f"mecanismo.{mecanismo[coluna]['classificacao']}")
                if coluna in mecanismo
                else "—",
            ]
            for coluna, item in ausentes.get("por_coluna", {}).items()
        ]
        duplicatas = qualidade.get("duplicatas", {})
        blocos: list[dict | None] = [
            paragrafo(
                self.t.t(
                    "relatorio.qualidade.duplicatas",
                    quantidade=duplicatas.get("linhas_duplicadas", 0),
                    percentual=float(duplicatas.get("percentual_linhas_duplicadas", 0.0)),
                )
            )
        ]
        if linhas:
            blocos += [
                tabela(
                    self._rotulo("qualidade.titulo_ausentes"),
                    self._cabecalho(["variavel", "quantidade", "percentual", "mecanismo"]),
                    linhas,
                ),
                paragrafo(self._texto_mcar(ausentes.get("mcar", {}))),
            ]
            if self.com_graficos:
                blocos.append(self._grafico_ausentes(ausentes["por_coluna"]))
        blocos.append(self._achados_da_secao("qualidade"))
        return self._secao("qualidade", blocos)

    def _texto_mcar(self, mcar: dict) -> str:
        if mcar.get("aplicavel"):
            return self.t.t(
                "relatorio.qualidade.mcar",
                estatistica=mcar["estatistica"],
                graus=mcar["graus_liberdade"],
                p_valor=mcar["p_valor"],
            )
        motivo = str(mcar.get("motivo"))
        return self.t.t(
            "relatorio.qualidade.mcar_nao_aplicavel",
            motivo=self.t.textos.get(f"mcar.motivo.{motivo}", motivo),
        )

    def _grafico_ausentes(self, por_coluna: dict) -> dict:
        ordenadas = sorted(por_coluna.items(), key=lambda par: -par[1]["percentual"])
        ordenadas = ordenadas[:LIMITE_BARRAS]
        titulo = self.t.t("graficos.ausentes")
        figura = graficos.barras_horizontais(
            [coluna for coluna, _ in ordenadas],
            [item["percentual"] for _, item in ordenadas],
            titulo,
            self._rotulo("colunas.percentual"),
        )
        return imagem(titulo, figura)

    def univariada(self) -> dict:
        univariada = self.resultado.univariada
        blocos: list[dict | None] = []
        numericas = univariada.get("numericas", {})
        if numericas:
            blocos.append(self._tabela_numericas(numericas))
            if self.com_graficos:
                blocos += self._graficos_numericos(list(numericas)[:LIMITE_GRAFICOS_NUMERICOS])
        if univariada.get("categoricas"):
            blocos.append(self._tabela_categoricas(univariada["categoricas"]))
        datas = {c: i for c, i in univariada.get("datetime", {}).items() if i.get("aplicavel")}
        if datas:
            blocos.append(self._tabela_datas(datas))
        series = univariada.get("estacionariedade", {}).get("series", {})
        if series:
            blocos.append(self._tabela_estacionariedade(series))
        blocos.append(self._achados_da_secao("univariada"))
        return self._secao("univariada", blocos)

    def _graficos_numericos(self, colunas: list[str]) -> list[dict]:
        figuras = []
        for coluna in colunas:
            valores = self.resultado.amostras_numericas.get(coluna)
            if valores is not None and len(valores) > 2:
                titulo = self.t.t("graficos.histograma", coluna=coluna)
                figuras.append(
                    imagem(titulo, graficos.distribuicao_numerica(valores, coluna, self.t))
                )
        return figuras

    def _normalidade(self, normalidade: dict) -> str:
        if not normalidade.get("aplicavel"):
            return "—"
        principal = normalidade["teste_principal"]
        p_valor = normalidade["testes"][principal]["p_valor"]
        veredito = self.t.t("geral.sim" if normalidade["normal"] else "geral.nao")
        return f"{self._nome(principal)} (p {self._p(p_valor)}): {veredito}"

    def _tabela_numericas(self, numericas: dict) -> dict:
        linhas = []
        for coluna, item in numericas.items():
            descricao = item["descricao"]
            transformacao = item["transformacao"]["transformacao"]
            linhas.append(
                [
                    coluna,
                    str(descricao["n"]),
                    self._n(descricao["media"]),
                    self._n(descricao["mediana"]),
                    self._n(descricao["desvio_padrao"]),
                    self._n(descricao["assimetria"]),
                    self._n(descricao["curtose"]),
                    self._normalidade(item["normalidade"]),
                    self._percentual(100 * item["outliers"]["iqr"]["proporcao"]),
                    self.t.textos.get(f"relatorio.transformacoes.{transformacao}", transformacao),
                    item["escala"]["escala"],
                ]
            )
        nomes = [
            "variavel",
            "n",
            "media",
            "mediana",
            "desvio",
            "assimetria",
            "curtose",
            "normalidade",
            "outliers_iqr",
            "transformacao",
            "escala",
        ]
        return tabela(self._rotulo("univariada.titulo_numericas"), self._cabecalho(nomes), linhas)

    def _tabela_categoricas(self, categoricas: dict) -> dict:
        linhas = []
        for coluna, item in categoricas.items():
            dominante = item["dominante"]
            proporcao = self._percentual(100 * dominante["proporcao"])
            linhas.append(
                [
                    coluna,
                    str(item["categorias"]),
                    f"{dominante['categoria']} ({proporcao})",
                    self._n(item["entropia_normalizada"]),
                    str(len(item["raras"])),
                ]
            )
        nomes = ["variavel", "categorias", "dominante", "entropia", "raras"]
        return tabela(self._rotulo("univariada.titulo_categoricas"), self._cabecalho(nomes), linhas)

    def _tabela_datas(self, datas: dict) -> dict:
        linhas = [
            [
                coluna,
                item["inicio"][:10],
                item["fim"][:10],
                str(item["frequencia"] or "—"),
                str(item["lacunas"]["quantidade"]),
            ]
            for coluna, item in datas.items()
        ]
        nomes = ["variavel", "inicio", "fim", "frequencia", "lacunas"]
        return tabela(self._rotulo("univariada.titulo_datas"), self._cabecalho(nomes), linhas)

    def _tabela_estacionariedade(self, series: dict) -> dict:
        linhas = [
            [
                coluna,
                self._n(item["estatistica"]),
                self._p(item["p_valor"]),
                self._n(item["estacionaria"]),
            ]
            for coluna, item in series.items()
        ]
        nomes = ["variavel", "estatistica", "p_valor", "estacionaria"]
        return tabela(self._rotulo("univariada.titulo_adf"), self._cabecalho(nomes), linhas)

    def bivariada(self) -> dict:
        bivariada = self.resultado.bivariada
        blocos: list[dict | None] = []
        correlacoes = bivariada.get("correlacoes", {})
        if correlacoes.get("aplicavel"):
            blocos.append(self._tabela_correlacoes(correlacoes))
            if self.com_graficos:
                matriz = correlacoes["matriz_pearson"]
                titulo = self.t.t("graficos.correlacao")
                figura = graficos.matriz_correlacao(matriz["colunas"], matriz["valores"], titulo)
                blocos.append(imagem(titulo, figura))
        if bivariada.get("categoricas", {}).get("aplicavel"):
            blocos.append(self._tabela_associacoes(bivariada["categoricas"]))
        if bivariada.get("grupos", {}).get("aplicavel"):
            blocos.append(self._tabela_grupos(bivariada["grupos"]))
        multi = bivariada.get("multicolinearidade", {})
        if multi.get("aplicavel"):
            blocos.append(self._tabela_vif(multi))
            blocos.append(
                paragrafo(
                    self.t.t("relatorio.bivariada.numero_condicao", valor=multi["numero_condicao"])
                )
            )
        blocos.append(self._achados_da_secao("bivariada"))
        return self._secao("bivariada", blocos)

    def _celula_correlacao(self, item: dict) -> str:
        p_valor = item.get("p_valor_ajustado", item["p_valor"])
        return f"{self._n(item['coeficiente'])} (p {self._p(p_valor)})"

    def _tabela_correlacoes(self, correlacoes: dict) -> dict:
        pares = sorted(correlacoes["pares"], key=lambda par: -abs(par["spearman"]["coeficiente"]))
        linhas = [
            [
                par["coluna_a"],
                par["coluna_b"],
                str(par["n"]),
                self._celula_correlacao(par["pearson"]),
                self._celula_correlacao(par["spearman"]),
                self._celula_correlacao(par["kendall"]),
            ]
            for par in pares[:LIMITE_PARES]
        ]
        cabecalho = self._cabecalho(["variavel_a", "variavel_b", "n"])
        cabecalho += [self._nome("pearson"), self._nome("spearman"), self._nome("kendall")]
        return tabela(self._rotulo("bivariada.titulo_correlacoes"), cabecalho, linhas)

    def _tabela_associacoes(self, categoricas: dict) -> dict:
        pares = [par for par in categoricas["pares"] if par.get("aplicavel")]
        pares.sort(key=lambda par: -par["cramer_v"])
        linhas = [
            [
                par["coluna_a"],
                par["coluna_b"],
                self._nome(par["teste"]),
                self._n(par["cramer_v"]),
                self._magnitude(par["magnitude"]),
                self._p(par.get("p_valor_ajustado", par["p_valor"])),
            ]
            for par in pares[:LIMITE_PARES]
        ]
        nomes = ["variavel_a", "variavel_b", "teste", "efeito", "magnitude", "p_ajustado"]
        return tabela(self._rotulo("bivariada.titulo_associacoes"), self._cabecalho(nomes), linhas)

    def _tabela_grupos(self, grupos: dict) -> dict:
        itens = [item for item in grupos["comparacoes"] if item.get("aplicavel")]
        itens.sort(key=lambda item: item.get("p_valor_ajustado", item["p_valor"]))
        linhas = [
            [
                item["numerica"],
                item["categorica"],
                self._nome(item["teste"]),
                self._p(item.get("p_valor_ajustado", item["p_valor"])),
                f"{self._nome(item['tipo_efeito'])} = {self._n(item['tamanho_efeito'])}",
                self._magnitude(item.get("magnitude")),
            ]
            for item in itens[:LIMITE_COMPARACOES]
        ]
        nomes = ["numerica", "categorica", "teste", "p_ajustado", "efeito", "magnitude"]
        return tabela(self._rotulo("bivariada.titulo_grupos"), self._cabecalho(nomes), linhas)

    def _tabela_vif(self, multi: dict) -> dict:
        linhas = [
            [coluna, self._n(vif), self._n(coluna in multi["colunas_vif_alto"])]
            for coluna, vif in sorted(multi["vif"].items(), key=lambda par: -par[1])
        ]
        nomes = ["variavel", "vif", "acima_do_limite"]
        return tabela(self._rotulo("bivariada.titulo_vif"), self._cabecalho(nomes), linhas)

    def alvo(self) -> dict:
        alvo = self.resultado.analise_alvo
        blocos: list[dict | None] = []
        if alvo.get("classes"):
            blocos.append(self._tabela_classes(alvo["classes"]))
            if self.com_graficos:
                blocos.append(self._grafico_classes(alvo["classes"]))
        if alvo.get("distribuicao"):
            descricao = alvo["distribuicao"]["descricao"]
            blocos.append(
                paragrafo(
                    self.t.t(
                        "relatorio.alvo.resumo_regressao",
                        media=descricao["media"],
                        mediana=descricao["mediana"],
                        desvio=descricao["desvio_padrao"],
                        assimetria=descricao["assimetria"],
                    )
                )
            )
        ranking = alvo.get("ranking", {})
        if ranking.get("aplicavel"):
            blocos.append(self._tabela_ranking(ranking))
            if self.com_graficos and ranking["ranking"]:
                blocos.append(self._grafico_ranking(ranking["ranking"][:LIMITE_BARRAS]))
        blocos.append(self._achados_da_secao("alvo"))
        return self._secao("alvo", blocos)

    def _grafico_classes(self, classes: dict) -> dict:
        titulo = self.t.t("graficos.classes")
        figura = graficos.barras_horizontais(
            [str(item["classe"]) for item in classes["classes"]],
            [100 * item["proporcao"] for item in classes["classes"]],
            titulo,
            self._rotulo("colunas.percentual"),
        )
        return imagem(titulo, figura)

    def _grafico_ranking(self, itens: list[dict]) -> dict:
        titulo = self.t.t("graficos.ranking")
        figura = graficos.barras_horizontais(
            [item["coluna"] for item in itens],
            [item["forca"] for item in itens],
            titulo,
            self._rotulo("colunas.forca"),
        )
        return imagem(titulo, figura)

    def _tabela_classes(self, classes: dict) -> dict:
        linhas = [
            [
                str(item["classe"]),
                str(item["quantidade"]),
                self._percentual(100 * item["proporcao"]),
            ]
            for item in classes["classes"]
        ]
        nomes = ["classe", "quantidade", "percentual"]
        return tabela(self._rotulo("alvo.titulo_classes"), self._cabecalho(nomes), linhas)

    def _tabela_ranking(self, ranking: dict) -> dict:
        linhas = [
            [
                str(item["posicao"]),
                item["coluna"],
                self.t.t(f"tipos.{item['tipo']}"),
                self._nome(item["teste"]),
                self._p(item.get("p_valor_ajustado", item["p_valor"])),
                self._n(item["significativo"]),
                f"{self._n(item['tamanho_efeito'])} ({self._magnitude(item['magnitude'])})",
                self._n(item.get("informacao_mutua")),
            ]
            for item in ranking["ranking"]
        ]
        nomes = [
            "posicao",
            "variavel",
            "tipo",
            "teste",
            "p_ajustado",
            "significativo",
            "efeito",
            "informacao_mutua",
        ]
        return tabela(self._rotulo("alvo.titulo_ranking"), self._cabecalho(nomes), linhas)

    def codificacao(self) -> dict:
        linhas = []
        for decisao in self.resultado.codificacao.values():
            texto = decisao.renderizar(self.t)
            linhas.append(
                [
                    texto["coluna"],
                    texto["tipo"],
                    self._n(texto["precisa_codificador"]),
                    texto["codificador_recomendado"],
                    texto["justificativa"],
                    " ".join(texto["observacoes"]) or "—",
                ]
            )
        nomes = [
            "variavel",
            "tipo",
            "precisa_codificador",
            "codificador",
            "justificativa",
            "observacoes",
        ]
        familia = resolver_familia(self.resultado.configuracao.familia_modelo)
        return self._secao(
            "codificacao",
            [
                paragrafo(
                    self.t.t(
                        "relatorio.codificacao.introducao",
                        familia=self.t.t(f"relatorio.familias.{familia}"),
                    )
                ),
                tabela(self._rotulo("codificacao.titulo"), self._cabecalho(nomes), linhas),
            ],
        )

    def imputacao(self) -> dict:
        ausentes = self.resultado.qualidade.get("ausentes", {}).get("por_coluna", {})
        linhas = []
        for decisao in self.resultado.imputacao.values():
            if decisao.preventiva:
                continue
            texto = decisao.renderizar(self.t)
            linhas.append(
                [
                    texto["coluna"],
                    self._percentual(ausentes.get(decisao.coluna, {}).get("percentual")),
                    texto["estrategia"],
                    self._n(texto["indicador_ausencia"]),
                    texto["justificativa"],
                    " ".join(texto["observacoes"]) or "—",
                ]
            )
        nomes = ["variavel", "ausentes", "estrategia", "indicador", "justificativa", "observacoes"]
        if linhas:
            bloco = tabela(self._rotulo("imputacao.titulo"), self._cabecalho(nomes), linhas)
        else:
            bloco = paragrafo(self._rotulo("imputacao.sem_ausentes"))
        return self._secao("imputacao", [bloco])

    def codigo(self) -> dict:
        texto = self.resultado.codigo_preprocessamento
        bloco = codigo(texto) if texto else paragrafo(self._rotulo("codigo.indisponivel"))
        return self._secao("codigo", [paragrafo(self._rotulo("codigo.introducao")), bloco])

    def avisos(self) -> dict:
        itens = [self._texto(aviso) for aviso in self.resultado.avisos]
        return {"id": "avisos", "titulo": self._rotulo("avisos.titulo"), "blocos": [lista(itens)]}


def montar_documento(resultado: ResultadoAnalise, com_graficos: bool = True) -> dict:
    return Montador(resultado, com_graficos).montar()
