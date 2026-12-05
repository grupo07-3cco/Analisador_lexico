"""
Analisador Léxico de Sentimento para Redes Sociais
Tema: monitoramento em UTI Neonatal (UTIN) — avaliações de pais e equipe de saúde

Método (baseado em léxico, estilo VADER adaptado ao português do Brasil):
  1. Pré-processamento : minúsculas, remoção de URL/@menções, #hashtag -> palavra,
                         remoção de acentos, abreviações de internet (vc, pq, mto...),
                         alongamentos ("muitooo" -> "muito").
  2. Léxico            : palavras, radicais e expressões com polaridade de -3 a +3,
                         incluindo vocabulário específico do domínio UTIN.
  3. Regras            : negação ("não", "nunca", "sem"...), negadores lexicais
                         ("falta de", "ninguém", "tirou o medo"), intensificadores
                         ("muito", "extremamente"), adversativas ("mas", "porém") e
                         ênfase por "!" e CAIXA ALTA.
  4. Saída             : escore bruto, escore composto [-1, +1], polaridade
                         (positivo / neutro / negativo), intensidade e as palavras
                         que justificaram a classificação.
  5. Avaliação         : se o CSV tiver a coluna "sentimento", compara com o
                         resultado do analisador (acurácia, precisão, recall, F1,
                         matriz de confusão).

Uso:
    python scripts\analisador_lexico.py
    python scripts\analisador_lexico.py --entrada "base\avaliacoes_utin_monitoramento_500_pt (2).csv" --saida output\resultado_analise_lexica.csv
    python scripts\analisador_lexico.py --texto "A equipe foi maravilhosa, muito obrigada!"

Dependências: pandas  (opcional: matplotlib, para gerar o gráfico)
"""

import argparse
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

# ──────────────────────────────────────────────────────────────────────────────
# 1. LÉXICO  (todas as chaves sem acento e em minúsculas)
# ──────────────────────────────────────────────────────────────────────────────

# ---- Palavras positivas -----------------------------------------------------
POSITIVAS = {
    # emoção / gratidão
    3.0: "maravilhoso maravilhosa maravilhosos maravilhosas excelente excelentes "
         "perfeito perfeita incrivel incriveis espetacular sensacional gratidao "
         "amo amamos amei adoro heroi herois anjo anjos orgulho orgulhoso orgulhosa "
         "parabens milagre abencoado abencoada abencoados privilegio privilegiado "
         "salvou salvaram eterna eterno",
    2.5: "agradeco agradecemos agradecido agradecida agradecer agradecimento agradecimentos "
         "amor felicidade feliz felizes alegria realizado realizada realizacao "
         "recomendo recomendaria admiracao admiro vitoria vencemos venceu vencer "
         "comemorar comemoramos comemora celebrar celebramos sorriso",
    2.0: "otimo otima otimos otimas acolhedor acolhedora acolhedores acolher acolhimento "
         "acolhida acolhidos humano humana humanos humanizado humanizada humanizacao "
         "carinho carinhoso carinhosa carinhosos atencioso atenciosa atenciosos "
         "seguranca tranquilidade tranquilo tranquila paz confianca confiar confio "
         "confiante alivio aliviado aliviada esperanca obrigado obrigada "
         "competente competentes competencia dedicacao dedicado dedicada dedicados dedicadas "
         "capacitado capacitada qualificado qualificada zelo paciencia paciente pacientes "
         "transparencia honestidade honesto honesta parceria parceiro parceira parceiros "
         "unida unido unidos unidas uniao agil limpa limpo limpeza satisfeito satisfeita "
         "satisfacao motivado motivada motivacao proposito vocacao sorte voltaria "
         "esclarecido esclarecida esclarecer",
    1.5: "bom boa bons boas melhor melhores bem calma calmo calmos agradavel confortavel "
         "confortaveis seguro segura seguros seguras atencao atento atenta atentos atentas "
         "cuidadoso cuidadosa cuidadosos minucioso minucioso minuciosa disponivel disponiveis "
         "preparado preparada preparados preparadas organizada organizado organizacao "
         "moderno moderna modernos modernas rapido rapida rapidinho rapidos "
         "ajuda ajudam ajudou ajudar ajudamos apoio apoiar apoiam apoiou acalma acalmava acalmou "
         "acalmar incluiu incluiram incluidos incluida inclusao incentivo incentivar incentivou "
         "incentivaram incentivam forca forte fortes guerreiro guerreira guerreiros guerreiras "
         "evolucao evoluiu evoluindo evolui crescer cresceu crescimento recuperacao recuperou "
         "melhora melhorou ganhando ganhou reconhecimento reconhecido reconhecida "
         "valorizado valorizada valorizacao valorizados respeito respeitam respeitoso respeitosa "
         "respeitar presenca eficiente eficaz eficientes organizado ordem harmonia conforto finalmente recompensa "
         "descansar descansei descansa descansamos",
    1.0: "tecnologia tecnologico tecnologica tecnologicos silencio silencioso cuidado cuidados "
         "cuidar cuidam cuidaram cuidou explicam explicou explicaram explica explicar "
         "explicacao explicacoes orientou orientaram orientacao orientados orientada informado "
         "informada informados informacao informacoes informar deus fe descanso abraco colo "
         "sempre vale contato proximo proxima juntos junto ajuda_ sensivel "
         "interacao conversa conversar conversam conversou escutar escutam escutou ouvem "
         "ouviu ouvir acompanhamento acompanha acompanham acompanhado acompanhada "
         "seguiu cobre tranquilizar tranquilizou",
}

# ---- Palavras negativas -----------------------------------------------------
NEGATIVAS = {
    -3.0: "desumano desumana desumanos pessimo pessima horrivel horriveis terrivel "
          "inaceitavel absurdo absurda revoltante revolta revoltado revoltada "
          "desespero desesperador desesperadora descaso negligencia negligente "
          "abandonado abandonada abandono",
    -2.5: "sobrecarga sobrecarregado sobrecarregada sobrecarregados sobrecarregadas "
          "exausto exausta exaustos exaustas exaustao esgotamento esgotado esgotada "
          "esgotados burnout desvalorizado desvalorizada desvalorizacao desvalorizados "
          "precario precaria precarios sucateado sucateada",
    -2.0: "ruim ruins mal mau falha falhas falhou erro erros problema problemas "
          "infelizmente lamento lamentavel triste tristeza angustia angustiante angustiado "
          "inseguranca inseguro insegura inseguros demora demorou demorava demoravam demorado "
          "demorada demorando demorar demoram frieza friozinho grosseiro grosseira grosso "
          "rispido rispida invisivel ignorado ignorada ignoram ignorou estresse estressante "
          "estressado estressada ansiedade ansioso ansiosa cansaco cansativo cansativa "
          "insuficiente insuficientes defasado defasada obsoleto obsoleta quebrado quebrada "
          "quebrados quebradas quebra pane desorganizado desorganizada desorganizacao "
          "falta faltou faltam faltaram faltando falto escassez ausencia ausente "
          "reclamacao reclamar reclamo queixa decepcao decepcionado decepcionada decepcionante "
          "culpa culpado sofrimento sofre sofrem sofri sofremos insatisfeito insatisfeita "
          "insatisfacao ineficiente irritante irritado irritada",
    -1.5: "medo medos assusta assustador assustadora assustados susto cansa cansado cansada "
          "cansados cansadas desgasta desgastante desgaste barulho barulhos barulhento "
          "barulhenta ruido ruidos apita apitam apitando apitou pressa correria correndo "
          "corre ninguem rigido rigida rigidos rigidas proibido proibida proibidos proibe "
          "improviso improvisa improvisado improvisada improvisam confuso confusa confusos "
          "confusas desconfortavel desconfortaveis incomoda incomodo incomodam incomodado "
          "pouco pouca poucos poucas sozinho sozinha sozinhos sozinhas vazio vazia mal_ "
          "frio fria distante distantes distancia preocupante preocupado preocupada preocupados "
          "preocupacao pesado pesada pesados pesadas pressao cobranca cobrado cobrada "
          "burocracia burocratico lento lenta lentos ineficaz desatento desatenta desatentos "
          "impessoal mecanico mecanica robotico robotica maltratado maltratada desrespeito "
          "desrespeitoso descuido tenso tensa tensao escuro apertado apertada apertados "
          "limitado limitada limitados restrito restrita restritos restricao restricoes "
          "baixo baixa baixos baixas salario_baixo desamparado desamparada",
    -1.0: "pena dificil dificuldade dificuldades desabafo desabafar desabafei critica criticas "
          "criticar queixas ruidoso sem_ esperando aguardando aguardavamos aguardar esperamos "
          "espera esperavamos esperei longa longo longas longos intenso intensa intensos "
          "reflete rotina_ invisiveis nada_ cobram sobra sobram exigente exigencia exigencias "
          "peso dificeis chorei choro chorar chorando",
    -0.8: "espero gostaria gostariamos deveria deveriam poderia poderiam precisa_melhorar "
          "melhorias melhore melhorem melhorar mudar mudem mude sugestao sugestoes sugiro "
          "torco torcemos tomara quero queremos peco pedimos pedido precisa precisam merecem merece",
}

# ---- Radicais (prefixos) — verificados após o léxico exato ------------------
RADICAIS = {
    "agradec": 2.5, "acolh": 2.0, "humaniz": 2.0, "dedic": 2.0, "gratid": 3.0,
    "maravilh": 3.0, "carinh": 2.0, "tranquil": 2.0, "confort": 1.5, "cuidados": 1.0,
    "sobrecarreg": -2.5, "exaust": -2.5, "esgot": -2.5, "desvaloriz": -2.5,
    "desuman": -3.0, "demor": -2.0, "decepc": -2.0, "frustr": -2.5, "angusti": -2.0,
    "estress": -2.0, "preocup": -1.5, "inseguran": -2.0, "negligen": -3.0,
    "desrespeit": -2.5, "descas": -3.0, "abandon": -3.0, "sofr": -2.0,
    "improvis": -1.5, "barulh": -1.5, "irrita": -2.0, "aprend": 1.5, "realiz": 2.0,
}

# ---- Expressões (n-gramas) — têm prioridade sobre as palavras isoladas -------
EXPRESSOES = {
    "faz diferenca": 2.0, "fazem diferenca": 2.0, "fez diferenca": 2.0,
    "em boas maos": 2.5, "boas maos": 2.5, "nota 10": 3.0, "nota dez": 3.0,
    "vale a pena": 2.0, "valeu a pena": 2.0, "de coracao": 2.0, "do fundo do coracao": 2.5,
    "passa seguranca": 2.5, "passa confianca": 2.5, "dar seguranca": 2.0, "deu seguranca": 2.5,
    "sem palavras": 1.0, "ganhando peso": 2.0, "tirou o medo": 2.5, "tira o medo": 2.5,
    "me senti acolhida": 2.5, "me senti acolhido": 2.5, "mudou tudo": 1.5,
    "tempo todo": 0.5, "de olho": 1.0, "parte do tratamento": 2.0, "parte da equipe": 1.5,
    "recebeu alta": 2.0, "ganhou alta": 2.0, "dia de alta": 2.0, "cada alta": 1.5,
    "mil vezes": 1.5, "so tenho a agradecer": 3.0, "muito obrigado": 3.0, "muito obrigada": 3.0,
    "com calma": 2.0, "com carinho": 2.5, "com respeito": 1.0, "com cuidado": 1.5,
    "pouco tempo": -1.5, "um pouco": 0.0, "pouca atencao": -2.5, "sem tempo": -2.0,
    "sem reconhecimento": -2.5, "sem apoio": -2.5, "sem explicacao": -2.5,
    "nao ha": -1.0, "falso alarme": -2.5, "alarme falso": -2.5, "mal pago": -3.0,
    "mal pagos": -3.0, "salario baixo": -2.5, "baixo salario": -2.5, "salarios baixos": -2.5,
    "nao e justo": -2.5, "nao foi bom": -2.0, "nao gostei": -2.5, "nao recomendo": -3.0,
    "ninguem explicou": -2.5, "ninguem avisou": -2.5, "ninguem falava": -2.0,
    "ninguem falou": -2.0, "ninguem veio": -2.5, "ninguem apareceu": -2.5,
    "ninguem me": -2.0, "a gente nao": -1.0, "invisiveis": -2.5,
    "choro muito": -1.5, "senti falta": -2.5, "sinto falta": -2.5, "fiquei com medo": -2.0,
    "ficamos distantes": -2.5, "so quando eu perguntava": -2.0, "so quando perguntava": -2.0,
    "muitas vezes com pressa": -2.5, "chamei e demorou": -3.0, "correndo o tempo todo": -2.5,
    "tempo todo correndo": -2.5, "no limite": -2.0, "ao limite": -2.0, "nao aguenta": -2.0,
    "nao aguento": -2.0, "nao da mais": -2.5, "nao da conta": -2.5, "nao damos conta": -2.5,
    "nao dao conta": -2.5, "nao dei conta": -2.5, "quem paga e o paciente": -2.5,
    # expectativa frustrada / promessa não cumprida
    "esperava mais": -2.5, "esperavamos mais": -2.5, "nao como esperava": -2.5,
    "nao como esperavamos": -2.5, "queria mais": -1.5, "queria ter": -1.5, "queria dar mais": -1.5,
    "gostaria de ter": -1.5, "disseram que": -1.5, "nao costumo": -1.5, "dessa vez": -0.5,
    "merecem mais": -1.5, "mais atencao": -1.5, "mais tempo": -1.0, "mais apoio": -1.5,
    "mais respeito": -1.5, "mais valorizacao": -1.5, "mais reconhecimento": -1.5,
    "mais acolhimento": -1.5, "mais humanidade": -1.5, "mais estrutura": -1.5,
    "mais bem acolhidas": -2.5, "mais bem acolhidos": -2.5, "mais bem tratadas": -2.5,
    "mais bem tratados": -2.5, "que outras familias": -1.0, "que outros pais": -1.0,
    "nao acompanham": -2.5, "nao acompanha": -2.5, "preciso mudar": -2.0, "e preciso mudar": -2.0,
    "nao deixa": -1.5, "cumprir tabela": -3.0, "depende da boa vontade": -2.5, "aquem": -2.0,
    "confianca ia embora": -3.0, "me tirou a confianca": -3.0,
    # comunicação e rotina
    "horas sem": -2.5, "sem noticia": -2.5, "sem noticias": -2.5, "ninguem sabia": -2.5,
    "horas esperando": -2.5, "ficavamos horas": -2.0, "regras mudavam": -2.0,
    "falava uma coisa": -2.0, "falavam uma coisa": -2.0, "leva o peso": -2.0,
    "tratados como numeros": -3.0, "so enxergam telas": -2.5,
    # positivas do domínio
    "nunca vi": 0.0, "nunca tinha visto": 0.0, "poderia ser melhor": -1.5,
    "podia ser melhor": -1.5, "poderia melhorar": -1.5, "poderiam melhorar": -1.5,
    "nao existe recompensa maior": 3.0, "saindo com o bebe": 2.0, "bebe no colo": 2.0,
    "vale cada": 2.5, "aprendo todo dia": 2.5, "depois de tanto medo": 0.5,
}

# ---- Regras gramaticais -------------------------------------------------------
# Negadores "gerais": invertem qualquer palavra de sentimento seguinte
NEGADORES = set("nao nunca jamais nem sem nenhum nenhuma tampouco nada tirou tira tirar "
                "perdi perdeu perdemos perder".split())
# Escassez: "pouco barulho" = bom; "pouco acolhimento" = ruim. O valor próprio
# de "pouco" é descartado quando ele inverte a palavra seguinte.
ESCASSEZ = set("pouco pouca poucos poucas".split())
# Negadores "lexicais": invertem apenas palavras POSITIVAS seguintes
#   ex.: "falta de atenção", "ninguém explicou", "tirou o medo" (medo é negativo,
#   por isso aqui tratamos 'tirou' separado em NEGADORES_REDUTORES)
NEGADORES_POSITIVOS = set(
    "falta faltou faltam faltaram faltando ausencia ausente ninguem "
    "carencia escassez".split()
)
# Redutores: invertem apenas palavras NEGATIVAS seguintes ("tirou o medo", "sem barulho")
REDUTORES_NEGATIVOS = set("aliviou alivia aliviar diminuiu diminui reduziu reduz "
                          "acabou eliminou elimina afastou".split())

INTENSIFICADORES = {
    "muito": 1.35, "muita": 1.35, "muitos": 1.3, "muitas": 1.3, "demais": 1.35,
    "extremamente": 1.5, "super": 1.4, "bastante": 1.25, "tao": 1.3, "realmente": 1.2,
    "totalmente": 1.4, "completamente": 1.4, "absolutamente": 1.5, "profundamente": 1.4,
    "enorme": 1.3, "tanto": 1.2, "tanta": 1.2, "sempre": 1.15, "mais": 1.15,
    "bem": 1.1, "mto": 1.35, "mt": 1.3, "demasiado": 1.4, "imensamente": 1.5,
}
ATENUADORES = {"pouco": 0.6, "meio": 0.7, "quase": 0.6, "razoavelmente": 0.7, "relativamente": 0.75}

ADVERSATIVAS = set("mas porem contudo entretanto todavia".split())
PESO_ANTES_ADVERSATIVA = 0.6
PESO_DEPOIS_ADVERSATIVA = 1.4

# ---- Linguagem de redes sociais ----------------------------------------------
ABREVIACOES = {
    "vc": "voce", "vcs": "voces", "pq": "porque", "tb": "tambem", "tbm": "tambem",
    "mto": "muito", "mt": "muito", "msm": "mesmo", "td": "tudo", "tds": "todos",
    "obg": "obrigado", "obgd": "obrigado", "vlw": "valeu", "blz": "beleza", "hj": "hoje",
    "q": "que", "n": "nao", "ñ": "nao", "nd": "nada", "dps": "depois", "tmj": "estamos juntos",
    "pf": "por favor", "pfv": "por favor", "bb": "bebe", "rn": "recem nascido",
    "utin": "utin", "uti": "uti", "oq": "o que", "cmg": "comigo", "ctg": "contigo",
    "qdo": "quando", "qnd": "quando", "naum": "nao", "nao_": "nao", "sdds": "saudade",
}

EMOJIS = {
    "❤": 2.5, "😍": 2.5, "🥰": 2.5, "😘": 2.0, "🙏": 2.0, "😊": 1.5, "😀": 1.5, "😃": 1.5,
    "😁": 1.5, "👏": 2.0, "👍": 1.5, "💙": 2.5, "💖": 2.5, "💕": 2.5, "💗": 2.5, "💪": 1.5,
    "🌟": 1.5, "✨": 1.0, "😇": 2.0, "🤗": 2.0, "😌": 1.5, "🥹": 1.5, "👶": 0.5, "🍼": 0.5,
    "😢": -2.0, "😭": -2.0, "😡": -3.0, "😠": -3.0, "👎": -2.0, "😞": -2.0, "😔": -2.0,
    "😰": -2.0, "😨": -2.0, "😩": -2.0, "😫": -2.0, "💔": -3.0, "🤬": -3.0, "😤": -2.0,
}

ALFA_NORMALIZACAO = 15.0     # constante da normalização composta (mesma ideia do VADER)
LIMIAR_POSITIVO = 0.05
LIMIAR_NEGATIVO = -0.05
PESO_TITULO = 1.5            # o título resume a opinião — recebe peso maior


# ──────────────────────────────────────────────────────────────────────────────
# 2. CONSTRUÇÃO DOS DICIONÁRIOS
# ──────────────────────────────────────────────────────────────────────────────
def _montar_lexico():
    lex = {}
    for tabela in (POSITIVAS, NEGATIVAS):
        for peso, palavras in tabela.items():
            for p in palavras.split():
                if p.endswith("_"):          # marcadores internos (ignorados)
                    continue
                lex[p] = peso
    return lex


LEXICO = _montar_lexico()
RADICAIS_ORDENADOS = sorted(RADICAIS.items(), key=lambda kv: -len(kv[0]))
EXPRESSOES_TOK = {tuple(k.split()): v for k, v in EXPRESSOES.items()}
TAM_MAX_EXPRESSAO = max(len(k) for k in EXPRESSOES_TOK)


# ──────────────────────────────────────────────────────────────────────────────
# 3. PRÉ-PROCESSAMENTO
# ──────────────────────────────────────────────────────────────────────────────
def remover_acentos(txt: str) -> str:
    txt = unicodedata.normalize("NFKD", txt)
    return "".join(c for c in txt if not unicodedata.combining(c))


_RE_URL = re.compile(r"https?://\S+|www\.\S+")
_RE_MENCAO = re.compile(r"@\w+")
_RE_ALONGA = re.compile(r"(.)\1{2,}")
_RE_TOKEN = re.compile(r"[a-z0-9]+|[.!?;,:]|[^\sa-z0-9.!?;,:]")


def tokenizar(texto: str):
    """Retorna (tokens normalizados, nº de '!', proporção de palavras em CAIXA ALTA)."""
    if not isinstance(texto, str):
        return [], 0, 0.0
    t = _RE_URL.sub(" ", texto)
    t = _RE_MENCAO.sub(" ", t)
    t = t.replace("#", " ")

    palavras_originais = re.findall(r"[A-Za-zÀ-ÿ]{3,}", t)
    caixa_alta = sum(1 for p in palavras_originais if p.isupper())
    prop_caixa_alta = caixa_alta / len(palavras_originais) if palavras_originais else 0.0

    t = remover_acentos(t.lower())
    t = _RE_ALONGA.sub(r"\1", t)            # "muitooo" -> "muito", "!!!!" -> "!"
    n_exclam = texto.count("!")
    tokens = []
    for tk in _RE_TOKEN.findall(t):
        tk = ABREVIACOES.get(tk, tk)
        tokens.extend(tk.split())
    return tokens, n_exclam, prop_caixa_alta


# ──────────────────────────────────────────────────────────────────────────────
# 4. NÚCLEO: PONTUAÇÃO DE UM TEXTO
# ──────────────────────────────────────────────────────────────────────────────
FRONTEIRAS = set(". ! ? ;".split())


def _valor_lexical(tok: str):
    if tok in LEXICO:
        return LEXICO[tok]
    if tok in EMOJIS:
        return EMOJIS[tok]
    if len(tok) >= 5:
        for radical, peso in RADICAIS_ORDENADOS:
            if tok.startswith(radical):
                return peso
    return 0.0


def pontuar_texto(texto: str):
    """
    Pontua um texto. Retorna dict com:
      bruto, positivos (lista de termos), negativos (lista de termos)
    """
    tokens, n_exclam, prop_caps = tokenizar(texto)
    if not tokens:
        return {"bruto": 0.0, "positivos": [], "negativos": []}

    # 1) Agrupa expressões (n-gramas) em unidades únicas
    unidades = []          # (texto_da_unidade, valor_ou_None, é_expressao)
    i = 0
    while i < len(tokens):
        achou = False
        for n in range(min(TAM_MAX_EXPRESSAO, len(tokens) - i), 1, -1):
            gram = tuple(tokens[i:i + n])
            if gram in EXPRESSOES_TOK:
                unidades.append((" ".join(gram), EXPRESSOES_TOK[gram], True))
                i += n
                achou = True
                break
        if not achou:
            unidades.append((tokens[i], None, False))
            i += 1

    # 2) Percorre as unidades aplicando as regras, sentença a sentença
    sentencas, atual = [], []
    for u in unidades:
        if u[0] in FRONTEIRAS:
            if atual:
                sentencas.append(atual)
            atual = []
        else:
            atual.append(u)
    if atual:
        sentencas.append(atual)

    total = 0.0
    pos_termos, neg_termos = [], []

    for sent in sentencas:
        itens = []                      # (indice_na_sentenca, valor, termo)
        idx_adversativa = None
        neg_pendente = None             # (tipo, tokens_restantes)
        for j, (palavra, valor_expr, eh_expr) in enumerate(sent):
            if palavra in ADVERSATIVAS:
                idx_adversativa = j
                neg_pendente = None
                continue

            valor = valor_expr if eh_expr else _valor_lexical(palavra)

            # Marca negadores (o próprio negador pode ter valor no léxico)
            tipo_neg = None
            if not eh_expr:
                if palavra in NEGADORES:
                    tipo_neg = "geral"
                elif palavra in ESCASSEZ:
                    tipo_neg = "geral"
                elif palavra in NEGADORES_POSITIVOS:
                    tipo_neg = "pos"
                elif palavra in REDUTORES_NEGATIVOS:
                    tipo_neg = "neg"

            if valor != 0.0:
                # intensificador / atenuador nas 2 palavras anteriores
                if not eh_expr:
                    for k in range(max(0, j - 2), j):
                        p_ant = sent[k][0]
                        if p_ant in INTENSIFICADORES:
                            valor *= INTENSIFICADORES[p_ant]
                            break
                        if p_ant in ATENUADORES and valor > 0:
                            valor *= ATENUADORES[p_ant]
                            break
                    # "cansa demais": intensificador logo depois
                    if j + 1 < len(sent) and sent[j + 1][0] in ("demais", "pra", "mto"):
                        if sent[j + 1][0] == "demais":
                            valor *= INTENSIFICADORES["demais"]

                # negação pendente (consumida pela primeira palavra de sentimento)
                if neg_pendente and not eh_expr:
                    tipo, _, pos_proprio, cancela = neg_pendente
                    if (tipo == "geral") or (tipo == "pos" and valor > 0) or (tipo == "neg" and valor < 0):
                        valor = -0.75 * valor
                        if cancela and pos_proprio is not None:
                            itens[pos_proprio] = None      # descarta o valor de "pouco"
                        neg_pendente = None

                itens.append((j, valor, palavra))

            # atualiza janela de negação
            if tipo_neg:
                pos_proprio = len(itens) - 1 if (valor != 0.0 and itens and itens[-1] and itens[-1][0] == j) else None
                neg_pendente = (tipo_neg, 3, pos_proprio, palavra in ESCASSEZ)
            elif neg_pendente:
                t, r, pp, c = neg_pendente
                neg_pendente = (t, r - 1, pp, c) if r > 1 else None

        # 3) Peso da adversativa: o que vem depois de "mas" pesa mais
        for item in itens:
            if item is None:
                continue
            j, valor, termo = item
            if idx_adversativa is not None:
                valor *= PESO_ANTES_ADVERSATIVA if j < idx_adversativa else PESO_DEPOIS_ADVERSATIVA
            total += valor
            (pos_termos if valor > 0 else neg_termos).append(termo)

    # 4) Ênfase por "!" e CAIXA ALTA (amplifica a polaridade dominante)
    fator = 1.0 + 0.08 * min(n_exclam, 4) + (0.15 if prop_caps >= 0.5 else 0.0)
    total *= fator

    return {"bruto": total, "positivos": pos_termos, "negativos": neg_termos}


def normalizar(bruto: float, alfa: float = ALFA_NORMALIZACAO) -> float:
    """Escore composto em [-1, +1] (mesma normalização do VADER)."""
    return bruto / math.sqrt(bruto * bruto + alfa)


def classificar(composto: float) -> str:
    if composto >= LIMIAR_POSITIVO:
        return "positivo"
    if composto <= LIMIAR_NEGATIVO:
        return "negativo"
    return "neutro"


def intensidade(composto: float) -> str:
    a = abs(composto)
    if a < 0.05:
        return "nenhuma"
    if a < 0.35:
        return "fraca"
    if a < 0.65:
        return "moderada"
    return "forte"


def analisar_comentario(titulo: str = "", conteudo: str = "") -> dict:
    """Analisa um comentário (título + conteúdo). Título tem peso maior."""
    r_tit = pontuar_texto(titulo) if titulo else {"bruto": 0.0, "positivos": [], "negativos": []}
    r_con = pontuar_texto(conteudo) if conteudo else {"bruto": 0.0, "positivos": [], "negativos": []}
    bruto = PESO_TITULO * r_tit["bruto"] + r_con["bruto"]
    comp = normalizar(bruto)
    pos = r_tit["positivos"] + r_con["positivos"]
    neg = r_tit["negativos"] + r_con["negativos"]
    return {
        "escore_bruto": round(bruto, 3),
        "escore_composto": round(comp, 4),
        "sentimento_lexico": classificar(comp),
        "intensidade": intensidade(comp),
        "qtd_termos_positivos": len(pos),
        "qtd_termos_negativos": len(neg),
        "termos_positivos": ", ".join(sorted(set(pos))),
        "termos_negativos": ", ".join(sorted(set(neg))),
    }


# ──────────────────────────────────────────────────────────────────────────────
# 5. PIPELINE SOBRE O CSV
# ──────────────────────────────────────────────────────────────────────────────
def ler_base(caminho: Path) -> pd.DataFrame:
    df = pd.read_csv(caminho, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def detectar_colunas(df: pd.DataFrame):
    col_titulo = next((c for c in ("titulo", "título", "title") if c in df.columns), None)
    col_texto = next((c for c in ("conteudo", "conteúdo", "comentario", "comentário",
                                  "texto", "text", "review") if c in df.columns), None)
    if col_texto is None:
        raise SystemExit("Não encontrei a coluna de texto (esperado: conteudo/comentario/texto).")
    return col_titulo, col_texto


def analisar_base(df: pd.DataFrame) -> pd.DataFrame:
    col_titulo, col_texto = detectar_colunas(df)
    linhas = []
    for _, row in df.iterrows():
        tit = row[col_titulo] if col_titulo else ""
        con = row[col_texto]
        linhas.append(analisar_comentario("" if pd.isna(tit) else str(tit),
                                          "" if pd.isna(con) else str(con)))
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(linhas)], axis=1)


def avaliar(df: pd.DataFrame, col_ref: str = "sentimento", col_pred: str = "sentimento_lexico"):
    """Compara o analisador com a coluna de referência (rótulo humano)."""
    ref = df[col_ref].astype(str).str.lower().str.strip()
    pred = df[col_pred]
    classes = ["positivo", "negativo", "neutro"]

    acuracia = (ref == pred).mean()
    linhas = []
    for c in classes:
        tp = ((ref == c) & (pred == c)).sum()
        fp = ((ref != c) & (pred == c)).sum()
        fn = ((ref == c) & (pred != c)).sum()
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        linhas.append({"classe": c, "precisao": prec, "recall": rec, "f1": f1,
                       "suporte": int((ref == c).sum())})
    metricas = pd.DataFrame(linhas)
    matriz = pd.crosstab(ref, pred, rownames=["real"], colnames=["previsto"]).reindex(
        index=classes, columns=classes, fill_value=0)
    return acuracia, metricas, matriz


def resumo(df: pd.DataFrame) -> str:
    out = []
    out.append("=" * 70)
    out.append("RESUMO DA ANÁLISE LÉXICA DE SENTIMENTO")
    out.append("=" * 70)
    out.append(f"Comentários analisados: {len(df)}")
    dist = df["sentimento_lexico"].value_counts()
    for c in ("positivo", "negativo", "neutro"):
        n = int(dist.get(c, 0))
        out.append(f"  {c:<9}: {n:>4}  ({n / len(df):.1%})")
    out.append(f"Escore composto médio: {df['escore_composto'].mean():+.3f}")

    for col in ("perfil", "categoria"):
        if col in df.columns:
            out.append("")
            out.append(f"Sentimento por {col}:")
            tab = (pd.crosstab(df[col], df["sentimento_lexico"])
                   .reindex(columns=["positivo", "negativo", "neutro"], fill_value=0))
            tab["escore_medio"] = df.groupby(col)["escore_composto"].mean().round(3)
            out.append(tab.sort_values("escore_medio").to_string())

    # palavras mais frequentes por polaridade
    cont_pos, cont_neg = Counter(), Counter()
    for s in df["termos_positivos"].fillna(""):
        cont_pos.update([t.strip() for t in s.split(",") if t.strip()])
    for s in df["termos_negativos"].fillna(""):
        cont_neg.update([t.strip() for t in s.split(",") if t.strip()])
    out.append("")
    out.append("Top 12 termos positivos: " + ", ".join(f"{w}({n})" for w, n in cont_pos.most_common(12)))
    out.append("Top 12 termos negativos: " + ", ".join(f"{w}({n})" for w, n in cont_neg.most_common(12)))

    if "sentimento" in df.columns:
        acc, met, mat = avaliar(df)
        out.append("")
        out.append("-" * 70)
        out.append("VALIDAÇÃO contra a coluna 'sentimento' (rótulo da base)")
        out.append("-" * 70)
        out.append(f"Acurácia: {acc:.1%}")
        out.append(met.round(3).to_string(index=False))
        out.append("")
        out.append("Matriz de confusão (linhas = real, colunas = previsto):")
        out.append(mat.to_string())
    return "\n".join(out)


def gerar_grafico(df: pd.DataFrame, caminho: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib não instalado — gráfico não gerado)")
        return
    cores = {"positivo": "#2e9e5b", "negativo": "#d6453d", "neutro": "#9aa0a6"}
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.5))

    dist = df["sentimento_lexico"].value_counts().reindex(["positivo", "negativo", "neutro"]).fillna(0)
    eixos[0].bar(dist.index, dist.values, color=[cores[c] for c in dist.index])
    eixos[0].set_title("Distribuição do sentimento (léxico)")
    eixos[0].set_ylabel("Comentários")
    for i, v in enumerate(dist.values):
        eixos[0].text(i, v + 2, int(v), ha="center")

    if "categoria" in df.columns:
        med = df.groupby("categoria")["escore_composto"].mean().sort_values()
        eixos[1].barh(med.index, med.values, color=["#d6453d" if v < 0 else "#2e9e5b" for v in med.values])
        eixos[1].axvline(0, color="black", linewidth=0.8)
        eixos[1].set_title("Escore composto médio por categoria")
        eixos[1].tick_params(axis="y", labelsize=7)
    else:
        eixos[1].hist(df["escore_composto"], bins=30, color="#4a78c2")
        eixos[1].set_title("Distribuição do escore composto")

    plt.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# 6. EXECUÇÃO
# ──────────────────────────────────────────────────────────────────────────────
def main():
    raiz_projeto = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Analisador léxico de sentimento — UTIN")
    ap.add_argument("--entrada", default=str(
        raiz_projeto / "base" / "avaliacoes_utin_monitoramento_500_pt (2).csv"
    ),
                    help="CSV de entrada (colunas: titulo, conteudo, [sentimento])")
    ap.add_argument("--saida", default=str(
        raiz_projeto / "output" / "resultado_analise_lexica.csv"
    ), help="CSV de saída")
    ap.add_argument("--grafico", default=str(
        raiz_projeto / "output" / "grafico_sentimento.png"
    ), help="PNG do gráfico")
    ap.add_argument("--sem-grafico", action="store_true", help="não gerar o gráfico")
    ap.add_argument("--texto", help="analisa um único comentário digitado e sai")
    args = ap.parse_args()

    if args.texto:
        r = analisar_comentario("", args.texto)
        for k, v in r.items():
            print(f"{k:>22}: {v}")
        return

    caminho = Path(args.entrada)
    if not caminho.exists():
        sys.exit(f"Arquivo não encontrado: {caminho}")

    df = ler_base(caminho)
    resultado = analisar_base(df)
    caminho_saida = Path(args.saida)
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    resultado.to_csv(caminho_saida, index=False, encoding="utf-8-sig")
    print(resumo(resultado))
    print(f"\nArquivo salvo: {caminho_saida}")
    if not args.sem_grafico:
        caminho_grafico = Path(args.grafico)
        caminho_grafico.parent.mkdir(parents=True, exist_ok=True)
        gerar_grafico(resultado, caminho_grafico)
        print(f"Gráfico salvo: {caminho_grafico}")


if __name__ == "__main__":
    main()
