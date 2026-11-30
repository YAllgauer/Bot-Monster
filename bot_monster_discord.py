import asyncio
import os
import random
import re
import sqlite3
import threading
import time
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import aiohttp
import cv2
import discord
import numpy as np
from aiohttp import web
from discord import app_commands
from discord.ext import tasks

# pip install -r requirements.txt
TOKEN = os.environ["DISCORD_TOKEN"]
# Modelo YOLOv8 treinado em ia_latas/treinar_monster.py (classe única "monster"), exportado para ONNX.
# Roda com o OpenCV, sem PyTorch, para caber nos 512 MB do plano grátis do Render.
MODELO_PATH = os.environ.get(
    "MODELO_PATH", str(Path(__file__).resolve().parent / "modelo" / "monster.onnx")
)
TAMANHO_MODELO = 640
CONFIANCA_MIN = 0.5
MAX_TAMANHO_IMAGEM = 25 * 1024 * 1024  # ignora anexos maiores que 25 MB
_modelo = None
_trava_modelo = threading.Lock()  # a rede do OpenCV não pode ser usada por duas threads ao mesmo tempo
# O Render (Web Service) passa a porta em PORT; o bot responde nela para o health check e o pinger.
PORTA_HTTP = int(os.environ["PORT"]) if os.environ.get("PORT") else None
DB_PATH = os.environ.get("DB_PATH", "monster.db")
# Opcional: ID do canal onde o bot conta e faz os anúncios. Se vazio, usa o último canal em que alguém registrou.
CANAL_ID = int(os.environ["CANAL_ID"]) if os.environ.get("CANAL_ID") else None
TZ = ZoneInfo("America/Sao_Paulo")
# Site do ranking (https://monstro.drakesh.tech): o bot manda um resumo para ele depois de cada registro
# e a cada 5 minutos. Sem as duas variáveis, nada é enviado.
SITE_URL = os.environ.get("SITE_URL", "").rstrip("/")
SITE_TOKEN = os.environ.get("SITE_TOKEN", "")
MAX_POR_MENSAGEM = 20
MARCOS_STREAK = {3, 7, 14, 21, 30}
# Cargos do top 3 do mês (o bot cria se não existirem)
CARGOS_TOP3 = ["Monstruoso", "Monstrinho", "Só monstro"]
# Nomes usados em versões anteriores (se existirem no servidor, são renomeados)
CARGOS_ANTIGOS = ["🥇 Top 1 Monster", "🥈 Top 2 Monster", "🥉 Top 3 Monster"]
CORES_TOP3 = [0xFFD700, 0xC0C0C0, 0xCD7F32]
AVISOU_CARGOS = set()

# Aceita: "+1", "+ 2", "+1 monstro", "+3 monstros", "+2 monster"
PADRAO_MAIS = re.compile(r"^\s*\+\s*(\d+)(?:\s*monst(?:ro|er)s?)?\s*$", re.IGNORECASE)
# Aceita: "abri 1 monstro", "abri 2 monsters" (ou só "abri monster" = 1)
PADRAO_ABRI = re.compile(r"^\s*abri(?:\s+(\d+))?\s*monst(?:ro|er)s?\s*$", re.IGNORECASE)
# Números negativos: "-1", "+-1", "abri -2 monstros"
PADRAO_NEG = re.compile(r"^\s*(?:abri\s*)?\+?\s*-\s*\d+(?:\s*monst(?:ro|er)s?)?\s*$", re.IGNORECASE)

MESES = [
    "janeiro", "fevereiro", "março", "abril", "maio", "junho",
    "julho", "agosto", "setembro", "outubro", "novembro", "dezembro",
]

FRASES_GERAIS = [
    "Combustível de campeão! ⚡",
    "Mais uma lata para a coleção. 🥤",
    "O sono que se cuide: {nome} está em modo turbo. 🚀",
    "Dizem que dá asas, mas pra {nome} dá é foguete. 🚀",
    "Hoje o cansaço não tem vez. 😎",
    "{nome} chegou com tudo hoje! 💪",
]
FRASES_MEDIO = [
    "{nome}, já são {n} hoje. O coração pediu um tempo. 🫀",
    "Calma, {nome}! {n} no mesmo dia já é maratona. 🏃",
    "{n} monstros hoje? Respeito, {nome}. 🫡",
]
FRASES_ALTO = [
    "{nome}, não vai tomar seu monstro hoje... já foram {n}! 😵",
    "{nome}, {n} monstros em um dia? Bebe uma água também! 💧",
    "{nome} agora vibra em outra frequência: {n} latas hoje. 📳",
]
FRASES_NEGATIVO = [
    "🚫 {nome}, você não pode dever monstros! Nada foi registrado.",
    "🚫 Fiado não, {nome}! Monstro negativo não existe. Se errou um registro, use /desfazer.",
    "🚫 {nome}, tentando devolver monstro? Aqui não tem troca! Se errou, use /desfazer.",
]
FRASES_EXAGERO = [
    "😵 {nome}, não vai tomar seu monstro hoje... {qtd} de uma vez é demais! O máximo por mensagem é {max}.",
    "🛑 Calma, {nome}! O máximo por mensagem é {max}.",
]
FRASES_SEM_MONSTER = [
    "❌ {nome}, não encontrei nenhum Monster nessa foto. Nada foi registrado.",
    "❌ Cadê o monstro, {nome}? Não achei nenhuma lata na imagem. Tenta uma foto com a lata mais visível!",
    "❌ {nome}, minha IA olhou, olhou... e não viu Monster nenhum. Nada foi registrado.",
]


def carregar_modelo():
    global _modelo
    with _trava_modelo:
        if _modelo is None:
            _modelo = cv2.dnn.readNetFromONNX(MODELO_PATH)
    return _modelo


def letterbox(imagem, tamanho=TAMANHO_MODELO):
    """Redimensiona mantendo a proporção e completa com cinza (igual ao treino do YOLO)."""
    h, w = imagem.shape[:2]
    escala = min(tamanho / h, tamanho / w)
    novo_w, novo_h = round(w * escala), round(h * escala)
    redimensionada = cv2.resize(imagem, (novo_w, novo_h), interpolation=cv2.INTER_LINEAR)
    topo = (tamanho - novo_h) // 2
    esquerda = (tamanho - novo_w) // 2
    return cv2.copyMakeBorder(
        redimensionada, topo, tamanho - novo_h - topo, esquerda, tamanho - novo_w - esquerda,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )


def confianca_monster(dados_imagem: bytes) -> float:
    """Maior confiança de 'monster' que o modelo encontrou na imagem (0 a 1)."""
    imagem = cv2.imdecode(np.frombuffer(dados_imagem, np.uint8), cv2.IMREAD_COLOR)
    if imagem is None:
        raise ValueError("não foi possível ler a imagem")
    blob = cv2.dnn.blobFromImage(letterbox(imagem), 1 / 255.0, swapRB=True)
    modelo = carregar_modelo()
    with _trava_modelo:
        modelo.setInput(blob)
        saida = modelo.forward()  # formato (1, 5, 8400): x, y, largura, altura, confiança
    return float(saida[0, 4, :].max())


def tem_monster(dados_imagem: bytes) -> bool:
    """Roda o modelo na imagem e diz se encontrou uma lata de Monster."""
    return confianca_monster(dados_imagem) >= CONFIANCA_MIN


def anexos_de_imagem(message: discord.Message):
    return [
        a for a in message.attachments
        if (a.content_type or "").startswith("image/") and a.size <= MAX_TAMANHO_IMAGEM
    ]


async def analisar_imagens(anexos) -> list:
    """Confiança de 'monster' (0 a 1) de cada imagem; None se a imagem não pôde ser lida."""
    confiancas = []
    for anexo in anexos:
        try:
            dados = await anexo.read()
            confiancas.append(await asyncio.to_thread(confianca_monster, dados))
        except Exception as erro:  # imagem corrompida, falha de download etc.
            print(f"Erro ao analisar imagem {anexo.filename}: {erro}")
            confiancas.append(None)
    return confiancas


def texto_confianca(confiancas) -> str:
    """Linha com a probabilidade de Monster que a IA deu para cada foto."""
    partes = []
    for i, c in enumerate(confiancas, 1):
        prefixo = f"foto {i}: " if len(confiancas) > 1 else ""
        if c is None:
            partes.append(f"{prefixo}não consegui ler")
        else:
            partes.append(f"{prefixo}{c:.0%} {'✅' if c >= CONFIANCA_MIN else '❌'}")
    return f"🔍 Probabilidade de Monster: {' | '.join(partes)}"


def plural(n):
    return f"{n} monstro" if n == 1 else f"{n} monstros"


# Nome atual da pessoa (tabela usuarios); se não houver, usa o nome gravado no registro.
NOME_ATUAL = (
    "COALESCE((SELECT u.nome FROM usuarios u "
    "WHERE u.guild_id = r.chat_id AND u.user_id = r.user_id), MAX(r.nome))"
)
NOMES_CACHE = {}


def conectar():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS registros (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id INTEGER,
            user_id INTEGER,
            nome TEXT,
            qtd INTEGER,
            criado_em TEXT
        )"""
    )
    # meses cujo campeão já foi anunciado
    conn.execute(
        "CREATE TABLE IF NOT EXISTS anuncios (guild_id INTEGER, mes TEXT, PRIMARY KEY (guild_id, mes))"
    )
    # nome atual de cada pessoa no servidor (atualiza quando ela troca o apelido)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS usuarios (guild_id INTEGER, user_id INTEGER, nome TEXT, "
        "PRIMARY KEY (guild_id, user_id))"
    )
    # quem está com cada cargo de top 3 no momento
    conn.execute(
        "CREATE TABLE IF NOT EXISTS cargos_atuais (guild_id INTEGER, user_id INTEGER, role_id INTEGER, "
        "PRIMARY KEY (guild_id, user_id))"
    )
    # último canal usado em cada servidor (para os anúncios)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS canais (guild_id INTEGER PRIMARY KEY, canal_id INTEGER)"
    )
    return conn


def atualizar_nome(guild_id, user_id, nome):
    """Guarda o apelido atual da pessoa; só escreve no banco quando o nome mudou."""
    chave = (guild_id, user_id)
    if NOMES_CACHE.get(chave) == nome:
        return
    with conectar() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO usuarios (guild_id, user_id, nome) VALUES (?,?,?)",
            (guild_id, user_id, nome),
        )
    NOMES_CACHE[chave] = nome


def mes_atual():
    return datetime.now(TZ).strftime("%Y-%m")


def mes_formatado(mes):
    ano, m = mes.split("-")
    return f"{MESES[int(m) - 1]} de {ano}"


def total_mes_usuario(conn, guild_id, user_id):
    return conn.execute(
        "SELECT COALESCE(SUM(qtd),0) FROM registros "
        "WHERE chat_id=? AND user_id=? AND substr(criado_em,1,7)=?",
        (guild_id, user_id, mes_atual()),
    ).fetchone()[0]


def total_dia_usuario(conn, guild_id, user_id):
    hoje = datetime.now(TZ).strftime("%Y-%m-%d")
    return conn.execute(
        "SELECT COALESCE(SUM(qtd),0) FROM registros "
        "WHERE chat_id=? AND user_id=? AND substr(criado_em,1,10)=?",
        (guild_id, user_id, hoje),
    ).fetchone()[0]


def recorde_dia(conn, guild_id):
    """Maior quantidade de monstros abertos por uma pessoa em um único dia: (nome, qtd, data) ou None."""
    return conn.execute(
        f"SELECT {NOME_ATUAL}, SUM(r.qtd) AS s, substr(r.criado_em,1,10) AS d FROM registros r "
        "WHERE r.chat_id=? GROUP BY r.user_id, d ORDER BY s DESC LIMIT 1",
        (guild_id,),
    ).fetchone()


def sequencias(conn, guild_id, user_id):
    """Retorna (sequência atual, maior sequência) de dias seguidos com registro."""
    datas = [
        date.fromisoformat(r[0])
        for r in conn.execute(
            "SELECT DISTINCT substr(criado_em,1,10) FROM registros "
            "WHERE chat_id=? AND user_id=? ORDER BY 1",
            (guild_id, user_id),
        )
    ]
    if not datas:
        return 0, 0
    corrente = maior = 1
    for anterior, proxima in zip(datas, datas[1:]):
        corrente = corrente + 1 if (proxima - anterior).days == 1 else 1
        maior = max(maior, corrente)
    hoje = datetime.now(TZ).date()
    atual = corrente if (hoje - datas[-1]).days <= 1 else 0
    return atual, maior


def dias(n):
    return f"{n} dia" if n == 1 else f"{n} dias"


def sequencias_ativas(conn, guild_id):
    """Lista (nome, dias) de quem tem sequência ativa, da maior para a menor."""
    usuarios = conn.execute(
        f"SELECT r.user_id, {NOME_ATUAL} FROM registros r WHERE r.chat_id=? GROUP BY r.user_id",
        (guild_id,),
    ).fetchall()
    ativas = []
    for user_id, nome in usuarios:
        atual, _ = sequencias(conn, guild_id, user_id)
        if atual > 0:
            ativas.append((nome, atual))
    ativas.sort(key=lambda x: -x[1])
    return ativas


def posicoes(conn, guild_id):
    """Ranking do mês como lista ordenada de (user_id, nome)."""
    return conn.execute(
        f"SELECT r.user_id, {NOME_ATUAL} FROM registros r "
        "WHERE r.chat_id=? AND substr(r.criado_em,1,7)=? "
        "GROUP BY r.user_id ORDER BY SUM(r.qtd) DESC, MAX(r.criado_em) ASC",
        (guild_id, mes_atual()),
    ).fetchall()


def mensagem_ultrapassagem(nome, user_id, antes, depois):
    """Texto quando alguém sobe para o pódio ultrapassando outra pessoa; senão None."""
    if not antes:
        return None
    ids_antes = [u for u, _ in antes]
    ids_depois = [u for u, _ in depois]
    if user_id not in ids_depois:
        return None
    pos_depois = ids_depois.index(user_id)
    pos_antes = ids_antes.index(user_id) if user_id in ids_antes else len(ids_antes)
    if pos_depois >= pos_antes or pos_depois > 2:
        return None
    passado = antes[pos_depois][1]  # quem ocupava a posição que a pessoa passou a ocupar
    if pos_depois == 0:
        return f"👑 **{nome}** assumiu o 1º lugar, ultrapassando **{passado}**!"
    if pos_depois == 1:
        return f"🥈 **{nome}** subiu para o 2º lugar, ultrapassando **{passado}**!"
    return f"🥉 **{nome}** subiu para o 3º lugar, ultrapassando **{passado}**!"


def montar_ranking(conn, guild_id, mes=None, com_fogo=True, titulo="🏆 Ranking do mês:"):
    mes = mes or mes_atual()
    linhas = conn.execute(
        f"SELECT r.user_id, {NOME_ATUAL}, SUM(r.qtd) AS t FROM registros r "
        "WHERE r.chat_id=? AND substr(r.criado_em,1,7)=? "
        "GROUP BY r.user_id ORDER BY t DESC, MAX(r.criado_em) ASC",
        (guild_id, mes),
    ).fetchall()
    if not linhas:
        return None
    medalhas = ["🥇", "🥈", "🥉"]
    texto = f"{titulo}\n"
    for i, (user_id, nome, t) in enumerate(linhas):
        pos = medalhas[i] if i < 3 else f"{i + 1}."
        texto += f"{pos} {nome}: {plural(t)}"
        if com_fogo:
            atual, _ = sequencias(conn, guild_id, user_id)
            if atual >= 2:
                texto += f" 🔥{atual}"
        texto += "\n"
    return texto


def escolher_frase(nome, dia_total):
    if dia_total >= 5:
        lista = FRASES_ALTO
    elif dia_total >= 3:
        lista = FRASES_MEDIO
    else:
        lista = FRASES_GERAIS
    return random.choice(lista).format(nome=nome, n=dia_total)


def texto_campeao(conn, guild_id, mes):
    linhas = conn.execute(
        "SELECT user_id, nome, SUM(qtd) AS t FROM registros "
        "WHERE chat_id=? AND substr(criado_em,1,7)=? "
        "GROUP BY user_id ORDER BY t DESC",
        (guild_id, mes),
    ).fetchall()
    if not linhas:
        return None
    topo = linhas[0][2]
    campeoes = [f"<@{uid}>" for uid, _, t in linhas if t == topo]
    if len(campeoes) == 1:
        msg = (
            f"🎉🏆 **FIM DE MÊS!** O grande campeão de {mes_formatado(mes)} é "
            f"{campeoes[0]} com {plural(topo)}! Parabéns, lenda! 🥤👑"
        )
    else:
        msg = (
            f"🎉🏆 **FIM DE MÊS!** Empate no topo em {mes_formatado(mes)}! "
            f"{', '.join(campeoes)} com {plural(topo)} cada. Parabéns a todos! 🥤👑"
        )
    ranking = montar_ranking(conn, guild_id, mes, com_fogo=False, titulo="📋 Ranking final:")
    return f"{msg}\n\n{ranking}"


async def obter_cargos(guild):
    """Acha (ou cria) os 3 cargos do top 3."""
    cargos = []
    for nome, antigo, cor in zip(CARGOS_TOP3, CARGOS_ANTIGOS, CORES_TOP3):
        cargo = discord.utils.get(guild.roles, name=nome)
        if cargo is None:
            cargo = discord.utils.get(guild.roles, name=antigo)
            if cargo is not None:
                await cargo.edit(name=nome, reason="Novo nome do cargo do ranking de monstros")
        if cargo is None:
            cargo = await guild.create_role(
                name=nome,
                colour=discord.Colour(cor),
                hoist=True,
                reason="Cargo do ranking de monstros",
            )
        cargos.append(cargo)
    return cargos


async def buscar_membro(guild, user_id):
    membro = guild.get_member(user_id)
    if membro is None:
        try:
            membro = await guild.fetch_member(user_id)
        except discord.NotFound:
            return None
    return membro


async def avisar_cargos(guild, canal):
    """Avisa (uma vez por execução) que faltam permissões para gerenciar os cargos."""
    print("Sem permissão para gerenciar os cargos do top 3.")
    if canal is None or guild.id in AVISOU_CARGOS:
        return
    AVISOU_CARGOS.add(guild.id)
    try:
        await canal.send(
            "⚠️ Não consegui atribuir os cargos de top 3. Dê a permissão **Gerenciar cargos** "
            "ao cargo do bot e deixe o cargo do bot **acima** dos cargos de top 3 e dos cargos de quem "
            "está no ranking."
        )
    except discord.HTTPException:
        pass


async def sincronizar_cargos(guild, canal=None):
    """Dá os cargos 🥇🥈🥉 para o top 3 do mês e tira de quem saiu."""
    with conectar() as conn:
        top = conn.execute(
            "SELECT r.user_id, SUM(r.qtd) AS t FROM registros r "
            "WHERE r.chat_id=? AND substr(r.criado_em,1,7)=? "
            "GROUP BY r.user_id ORDER BY t DESC, MAX(r.criado_em) ASC LIMIT 3",
            (guild.id, mes_atual()),
        ).fetchall()
        atuais = dict(
            conn.execute(
                "SELECT user_id, role_id FROM cargos_atuais WHERE guild_id=?", (guild.id,)
            ).fetchall()
        )
    desejado = {user_id: pos for pos, (user_id, _) in enumerate(top)}

    try:
        cargos = await obter_cargos(guild)
    except discord.Forbidden:
        await avisar_cargos(guild, canal)
        return
    except discord.HTTPException as erro:
        print(f"Erro ao criar cargos: {erro}")
        return

    falhou = False

    # 1) tira o cargo de quem saiu do top 3 ou mudou de posição
    for user_id, role_id in list(atuais.items()):
        pos = desejado.get(user_id)
        if pos is not None and cargos[pos].id == role_id:
            continue
        try:
            membro = await buscar_membro(guild, user_id)
            if membro is not None:
                await membro.remove_roles(
                    discord.Object(id=role_id), reason="Saiu do top 3 de monstros"
                )
        except discord.Forbidden:
            falhou = True
            continue
        except discord.HTTPException as erro:
            print(f"Erro ao remover cargo: {erro}")
            continue
        with conectar() as conn:
            conn.execute(
                "DELETE FROM cargos_atuais WHERE guild_id=? AND user_id=?",
                (guild.id, user_id),
            )
        del atuais[user_id]

    # 2) dá o cargo para quem entrou no top 3
    for user_id, pos in desejado.items():
        if user_id in atuais:
            continue
        try:
            membro = await buscar_membro(guild, user_id)
            if membro is None:
                continue
            await membro.add_roles(cargos[pos], reason="Top 3 de monstros do mês")
        except discord.Forbidden:
            falhou = True
            continue
        except discord.HTTPException as erro:
            print(f"Erro ao dar cargo: {erro}")
            continue
        with conectar() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO cargos_atuais (guild_id, user_id, role_id) VALUES (?,?,?)",
                (guild.id, user_id, cargos[pos].id),
            )

    if falhou:
        await avisar_cargos(guild, canal)


# ---------- Painel: mensagem fixada no canal com o ranking, atualizada sozinha ----------
# O painel é achado pela própria mensagem (fixada, começando com o marcador), não pelo banco,
# porque no plano grátis do Render o banco é apagado a cada reinício.
MARCADOR_PAINEL = "📌 **Ranking ao vivo"
PAINEIS = {}  # guild_id -> discord.Message do painel
TEXTO_PAINEL = {}  # guild_id -> último texto publicado (sem o horário), para só editar quando mudar
_trava_painel = asyncio.Lock()
LIMITE_DISCORD = 2000


def canal_do_servidor(guild_id):
    """Canal das latas: CANAL_ID, ou o último canal em que alguém registrou."""
    canal_id = CANAL_ID
    if not canal_id:
        with conectar() as conn:
            row = conn.execute("SELECT canal_id FROM canais WHERE guild_id=?", (guild_id,)).fetchone()
        canal_id = row[0] if row else None
    canal = bot.get_channel(canal_id) if canal_id else None
    if canal is None or getattr(canal, "guild", None) is None or canal.guild.id != guild_id:
        return None
    return canal


def texto_painel(guild_id):
    """Conteúdo do painel, sem a linha do horário."""
    titulo = f"{MARCADOR_PAINEL} - {mes_formatado(mes_atual())}**"
    with conectar() as conn:
        ranking = montar_ranking(conn, guild_id, titulo=titulo)
        total = conn.execute(
            "SELECT COALESCE(SUM(qtd),0) FROM registros WHERE chat_id=? AND substr(criado_em,1,7)=?",
            (guild_id, mes_atual()),
        ).fetchone()[0]
    if not ranking:
        return f"{titulo}\nNinguém registrou nada este mês ainda. Manda a foto da sua lata! 🥤"
    texto = f"{ranking}\n🥤 Total do servidor: {plural(total)}"
    if len(texto) > LIMITE_DISCORD - 60:
        texto = texto[: LIMITE_DISCORD - 80].rsplit("\n", 1)[0] + "\n…"
    return texto


async def encontrar_painel(canal):
    """Procura o painel do bot nas mensagens fixadas e, se não achar, no histórico recente."""
    def eh_painel(msg):
        return msg.author.id == bot.user.id and msg.content.startswith(MARCADOR_PAINEL)

    try:
        async for msg in canal.pins(limit=50):
            if eh_painel(msg):
                return msg
    except discord.HTTPException:
        pass
    try:
        async for msg in canal.history(limit=200):
            if eh_painel(msg):
                return msg
    except discord.HTTPException:
        pass
    return None


async def atualizar_painel(guild_id):
    """Cria ou edita o painel do ranking no canal das latas."""
    async with _trava_painel:
        canal = canal_do_servidor(guild_id)
        if canal is None:
            return
        texto = texto_painel(guild_id)
        painel = PAINEIS.get(guild_id)
        if painel is not None and painel.channel.id != canal.id:
            painel = None  # canal das latas mudou
        if painel is not None and TEXTO_PAINEL.get(guild_id) == texto:
            return  # nada mudou
        if painel is None:
            painel = await encontrar_painel(canal)

        conteudo = f"{texto}\n\n-# Atualizado <t:{int(datetime.now(TZ).timestamp())}:R>"
        try:
            if painel is not None:
                try:
                    painel = await painel.edit(content=conteudo)
                except discord.NotFound:
                    painel = None  # alguém apagou: cria de novo
            if painel is None:
                painel = await canal.send(conteudo)
                try:
                    await painel.pin(reason="Painel do ranking de monstros")
                except discord.HTTPException:
                    print("Sem permissão para fixar o painel (precisa de 'Fixar mensagens').")
        except discord.HTTPException as erro:
            print(f"Erro ao atualizar o painel: {erro}")
            return
        PAINEIS[guild_id] = painel
        TEXTO_PAINEL[guild_id] = texto


# ---------- Site do ranking ----------
def montar_snapshot():
    """Resumo por pessoa e por dia de todos os servidores (formato versao 1 do site)."""
    usuarios = {}
    dias = {}
    with conectar() as conn:
        for guild_id, user_id, nome in conn.execute("SELECT guild_id, user_id, nome FROM usuarios"):
            usuarios.setdefault(guild_id, {})[str(user_id)] = nome
        for guild_id, user_id, nome, dia, qtd, ultimo in conn.execute(
            "SELECT chat_id, user_id, MAX(nome), substr(criado_em,1,10) AS d, SUM(qtd), MAX(criado_em) "
            "FROM registros GROUP BY chat_id, user_id, d"
        ):
            dias.setdefault(guild_id, []).append([str(user_id), dia, qtd, ultimo])
            usuarios.setdefault(guild_id, {}).setdefault(str(user_id), nome)
    return {
        "versao": 1,
        "gerado_em": datetime.now(TZ).isoformat(timespec="seconds"),
        "servidores": [
            {"guild_id": str(g), "usuarios": usuarios.get(g, {}), "dias": d} for g, d in dias.items()
        ],
    }


async def enviar_snapshot():
    if not (SITE_URL and SITE_TOKEN):
        return
    try:
        corpo = await asyncio.to_thread(montar_snapshot)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20)) as sessao:
            async with sessao.post(
                f"{SITE_URL}/api/snapshot", json=corpo,
                headers={"Authorization": f"Bearer {SITE_TOKEN}"},
            ) as resp:
                if resp.status != 200:
                    print(f"Site do ranking respondeu {resp.status}: {(await resp.text())[:200]}")
    except Exception as erro:  # o site fora do ar não pode atrapalhar o bot
        print(f"Não deu para mandar o resumo ao site: {erro}")


_envio_site = None


def agendar_snapshot():
    """Manda o resumo daqui a 3 s; registros seguidos nesse intervalo vão num envio só."""
    global _envio_site
    if not (SITE_URL and SITE_TOKEN) or (_envio_site and not _envio_site.done()):
        return

    async def depois():
        await asyncio.sleep(3)
        await enviar_snapshot()

    _envio_site = asyncio.create_task(depois())


@tasks.loop(minutes=5)
async def manter_site():
    """Reenvia de tempos em tempos (apelidos novos, virada do dia, site reiniciado)."""
    await enviar_snapshot()


@manter_site.before_loop
async def antes_do_site():
    await bot.wait_until_ready()


@tasks.loop(minutes=10)
async def manter_paineis():
    """Atualiza os painéis de tempos em tempos (virada do mês, sequências, apelidos)."""
    for guild in bot.guilds:
        await atualizar_painel(guild.id)


@manter_paineis.before_loop
async def antes_dos_paineis():
    await bot.wait_until_ready()


class MonsterBot(discord.Client):
    def __init__(self):
        intents = discord.Intents.default()
        intents.message_content = True  # precisa ativar também no Developer Portal
        super().__init__(intents=intents)
        self.tree = app_commands.CommandTree(self)
        self.ultima_conexao_ok = time.monotonic()  # última vez que a conexão com o Discord estava viva
        self.bloqueado_ate = 0.0  # enquanto > agora, está esperando o Discord liberar o IP (429)

    async def setup_hook(self):
        await self.tree.sync()

    def conexao_viva(self) -> bool:
        """True se o gateway do Discord está aberto e respondendo aos heartbeats.
        (is_ready() sozinho não serve: continua True mesmo depois que a conexão cai.)"""
        ws = self.ws
        if not self.is_ready() or self.is_closed() or ws is None or not ws.open:
            return False
        batimento = getattr(ws, "_keep_alive", None)
        if batimento is None or not batimento.interval:
            return False
        return time.perf_counter() - batimento._last_ack < batimento.interval * 3

    async def iniciar_servidor_http(self):
        """Servidor mínimo para o Render: health check e pinger (ex.: UptimeRobot) em / e /health.
        Responde 503 se o bot ficar mais de 3 min sem conexão com o Discord; aí o Render reinicia
        o serviço sozinho e o UptimeRobot avisa por e-mail."""
        async def status(_request):
            agora = time.monotonic()
            if self.bloqueado_ate > agora:
                # Esperando de propósito: responder 200 para o Render não reiniciar e tentar cedo demais
                return web.Response(
                    text=f"Bot Monster: Discord bloqueou o IP (429), nova tentativa em "
                    f"{(self.bloqueado_ate - agora) / 60:.0f} min"
                )
            if self.conexao_viva():
                self.ultima_conexao_ok = agora
                return web.Response(text="Bot Monster: conectado")
            sem_conexao = agora - self.ultima_conexao_ok
            if sem_conexao > 180:
                print(f"Health check: sem conexão com o Discord há {sem_conexao:.0f}s")
                return web.Response(
                    status=503, text=f"Bot Monster: sem conexão com o Discord há {sem_conexao:.0f}s"
                )
            estado = "reconectando" if self.is_ready() else "iniciando"
            return web.Response(text=f"Bot Monster: {estado} ({sem_conexao:.0f}s)")

        app = web.Application()
        app.router.add_get("/", status)
        app.router.add_get("/health", status)
        self.http_runner = web.AppRunner(app, access_log=None)
        await self.http_runner.setup()
        await web.TCPSite(self.http_runner, "0.0.0.0", PORTA_HTTP).start()
        print(f"Servidor HTTP ouvindo na porta {PORTA_HTTP}")


bot = MonsterBot()


@tasks.loop(minutes=10)
async def checar_fim_de_mes():
    """Anuncia o campeão de cada mês que já terminou e ainda não foi anunciado."""
    envios = []
    with conectar() as conn:
        pendentes = conn.execute(
            "SELECT DISTINCT r.chat_id, substr(r.criado_em,1,7) AS mes FROM registros r "
            "WHERE substr(r.criado_em,1,7) < ? AND NOT EXISTS ("
            "  SELECT 1 FROM anuncios a "
            "  WHERE a.guild_id = r.chat_id AND a.mes = substr(r.criado_em,1,7)"
            ") ORDER BY mes",
            (mes_atual(),),
        ).fetchall()
        for guild_id, mes in pendentes:
            canal_id = CANAL_ID
            if not canal_id:
                row = conn.execute(
                    "SELECT canal_id FROM canais WHERE guild_id=?", (guild_id,)
                ).fetchone()
                canal_id = row[0] if row else None
            canal = bot.get_channel(canal_id) if canal_id else None
            texto = texto_campeao(conn, guild_id, mes)
            if canal and texto:
                envios.append((canal, texto, guild_id, mes))

    for canal, texto, guild_id, mes in envios:
        try:
            await canal.send(texto)
        except discord.HTTPException:
            continue
        with conectar() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO anuncios (guild_id, mes) VALUES (?,?)", (guild_id, mes)
            )


@checar_fim_de_mes.before_loop
async def antes_do_loop():
    await bot.wait_until_ready()


@bot.event
async def on_disconnect():
    print("Conexão com o Discord caiu; o discord.py vai tentar reconectar.")


@bot.event
async def on_resumed():
    print("Conexão com o Discord retomada.")


@bot.event
async def on_ready():
    print(f"Bot conectado como {bot.user}")
    # Carrega o modelo já na inicialização para a primeira foto não demorar
    await asyncio.to_thread(carregar_modelo)
    print(f"Modelo de detecção carregado: {MODELO_PATH}")
    if not checar_fim_de_mes.is_running():
        checar_fim_de_mes.start()
    if not manter_paineis.is_running():
        manter_paineis.start()  # a primeira volta já cria/atualiza o painel
    if SITE_URL and SITE_TOKEN and not manter_site.is_running():
        manter_site.start()
        print(f"Mandando o ranking para {SITE_URL}")


@bot.event
async def on_message(message: discord.Message):
    # Apaga o aviso "MONSTRO fixou uma mensagem" que o Discord cria ao fixar o painel
    if message.type == discord.MessageType.pins_add and bot.user and message.author.id == bot.user.id:
        try:
            await message.delete()
        except discord.HTTPException:
            pass
        return
    if message.author.bot or message.guild is None:
        return
    # Mantém o apelido atualizado sempre que a pessoa manda qualquer mensagem
    atualizar_nome(message.guild.id, message.author.id, message.author.display_name)
    if CANAL_ID and message.channel.id != CANAL_ID:
        return

    # Vale para texto e para foto com legenda. Se a legenda for um comando ("+2", "abri monstro"),
    # o texto manda; senão, as imagens passam pela IA e cada uma com Monster conta +1.
    texto = message.content or ""
    nome = message.author.display_name

    # Número negativo: não pode dever monstros
    if PADRAO_NEG.match(texto):
        await message.reply(random.choice(FRASES_NEGATIVO).format(nome=nome))
        return

    m = PADRAO_MAIS.match(texto) or PADRAO_ABRI.match(texto)
    if m:
        qtd = int(m.group(1)) if m.group(1) else 1
    else:
        imagens = anexos_de_imagem(message)
        if not imagens:
            return
        async with message.channel.typing():
            confiancas = await analisar_imagens(imagens)
        qtd = sum(1 for c in confiancas if c is not None and c >= CONFIANCA_MIN)
        linha_ia = texto_confianca(confiancas)
        if qtd == 0:
            await message.reply(
                random.choice(FRASES_SEM_MONSTER).format(nome=nome) + "\n" + linha_ia
            )
            return
        await registrar(message, qtd, linha_ia)
        return

    if qtd == 0:
        await message.reply(f"Zero monstros não vale, {nome}! 😅")
        return
    if qtd > MAX_POR_MENSAGEM:
        await message.reply(
            random.choice(FRASES_EXAGERO).format(nome=nome, qtd=qtd, max=MAX_POR_MENSAGEM)
        )
        return

    await registrar(message, qtd)


async def registrar(message: discord.Message, qtd: int, linha_ia: str = None):
    """Grava qtd monstros para o autor da mensagem e responde com o ranking.
    linha_ia: probabilidade dada pela IA, quando o registro veio de foto."""
    nome = message.author.display_name
    guild_id = message.guild.id
    user_id = message.author.id
    agora = datetime.now(TZ).isoformat(timespec="seconds")

    with conectar() as conn:
        dia_antes = total_dia_usuario(conn, guild_id, user_id)
        rec = recorde_dia(conn, guild_id)
        recorde_antes = rec[1] if rec else 0
        ranking_antes = posicoes(conn, guild_id)

        conn.execute(
            "INSERT INTO registros (chat_id, user_id, nome, qtd, criado_em) VALUES (?,?,?,?,?)",
            (guild_id, user_id, nome, qtd, agora),
        )
        conn.execute(
            "INSERT OR REPLACE INTO canais (guild_id, canal_id) VALUES (?,?)",
            (guild_id, message.channel.id),
        )
        total = total_mes_usuario(conn, guild_id, user_id)
        atual, _ = sequencias(conn, guild_id, user_id)
        ranking_depois = posicoes(conn, guild_id)

    dia_depois = dia_antes + qtd
    linhas = [
        f"✅ {nome}: +{plural(qtd)} (hoje: {plural(dia_depois)} | total do mês: {plural(total)})",
        escolher_frase(nome, dia_depois),
    ]
    ultrapassagem = mensagem_ultrapassagem(nome, user_id, ranking_antes, ranking_depois)
    if ultrapassagem:
        linhas.append(ultrapassagem)
    if recorde_antes > 0 and dia_depois > recorde_antes:
        linhas.append(
            f"🏅 **NOVO RECORDE!** {nome} abriu {plural(dia_depois)} em um dia "
            f"(recorde anterior: {recorde_antes})."
        )
    if dia_antes == 0 and atual in MARCOS_STREAK:
        linhas.append(f"🔥 {nome} está numa sequência de {atual} dias seguidos!")

    if linha_ia:
        linhas.insert(1, linha_ia)
    await message.reply("\n".join(linhas))  # o ranking completo fica no painel fixado
    await sincronizar_cargos(message.guild, message.channel)
    await atualizar_painel(guild_id)
    agendar_snapshot()


@bot.tree.command(name="ranking", description="Ranking de monstros do mês")
async def ranking(interaction: discord.Interaction):
    atualizar_nome(interaction.guild_id, interaction.user.id, interaction.user.display_name)
    with conectar() as conn:
        texto = montar_ranking(conn, interaction.guild_id)
    await interaction.response.send_message(texto or "Ninguém registrou nada este mês ainda.")


@bot.tree.command(name="total", description="Total de monstros do servidor no mês")
async def total(interaction: discord.Interaction):
    atualizar_nome(interaction.guild_id, interaction.user.id, interaction.user.display_name)
    with conectar() as conn:
        t = conn.execute(
            "SELECT COALESCE(SUM(qtd),0) FROM registros "
            "WHERE chat_id=? AND substr(criado_em,1,7)=?",
            (interaction.guild_id, mes_atual()),
        ).fetchone()[0]
    await interaction.response.send_message(f"🥤 Total do servidor no mês: {plural(t)}")


@bot.tree.command(name="meus", description="Quantos monstros você abriu no mês")
async def meus(interaction: discord.Interaction):
    atualizar_nome(interaction.guild_id, interaction.user.id, interaction.user.display_name)
    with conectar() as conn:
        t = total_mes_usuario(conn, interaction.guild_id, interaction.user.id)
        atual, maior = sequencias(conn, interaction.guild_id, interaction.user.id)
    texto = f"{interaction.user.display_name}, você abriu {plural(t)} este mês."
    if maior > 0:
        texto += f"\n🔥 Sequência atual: {atual} dia(s) | Maior sequência: {maior} dia(s)"
    await interaction.response.send_message(texto)


@bot.tree.command(name="streak", description="Mostra a sua sequência atual de dias e a do servidor")
async def streak(interaction: discord.Interaction):
    nome = interaction.user.display_name
    atualizar_nome(interaction.guild_id, interaction.user.id, nome)
    with conectar() as conn:
        atual, maior = sequencias(conn, interaction.guild_id, interaction.user.id)
        hoje_total = total_dia_usuario(conn, interaction.guild_id, interaction.user.id)
        ativas = sequencias_ativas(conn, interaction.guild_id)

    if atual > 0:
        texto = f"🔥 {nome}, sua sequência atual é de {dias(atual)} (maior: {dias(maior)})."
        if hoje_total == 0:
            texto += "\n⚠️ Você ainda não registrou hoje! Abra um monstro até a meia-noite para manter a sequência."
    else:
        texto = f"{nome}, você não tem sequência ativa. Registre um monstro hoje para começar! 🥤"
        if maior > 0:
            texto += f" (Sua maior foi de {dias(maior)}.)"

    if ativas:
        texto += "\n\n**Sequências ativas no servidor:**\n"
        texto += "\n".join(f"🔥 {n}: {dias(a)}" for n, a in ativas)
    await interaction.response.send_message(texto)


@bot.tree.command(name="recordes", description="Recordes do servidor")
async def recordes(interaction: discord.Interaction):
    atualizar_nome(interaction.guild_id, interaction.user.id, interaction.user.display_name)
    with conectar() as conn:
        rec = recorde_dia(conn, interaction.guild_id)
        usuarios = conn.execute(
            f"SELECT r.user_id, {NOME_ATUAL} FROM registros r WHERE r.chat_id=? GROUP BY r.user_id",
            (interaction.guild_id,),
        ).fetchall()
        melhor = None
        for user_id, nome in usuarios:
            _, maior = sequencias(conn, interaction.guild_id, user_id)
            if melhor is None or maior > melhor[1]:
                melhor = (nome, maior)

    if not rec:
        await interaction.response.send_message("Ainda não há recordes. Bora abrir uns monstros! 🥤")
        return

    nome, qtd, dia = rec
    dia_fmt = datetime.strptime(dia, "%Y-%m-%d").strftime("%d/%m/%Y")
    texto = (
        "🏅 **Recordes**\n"
        f"🥤 Mais monstros em um dia: {nome} com {plural(qtd)} ({dia_fmt})\n"
        f"🔥 Maior sequência: {melhor[0]} com {melhor[1]} dia(s) seguidos"
    )
    await interaction.response.send_message(texto)


@bot.tree.command(name="desfazer", description="Remove o seu último registro")
async def desfazer(interaction: discord.Interaction):
    atualizar_nome(interaction.guild_id, interaction.user.id, interaction.user.display_name)
    with conectar() as conn:
        row = conn.execute(
            "SELECT id, qtd FROM registros WHERE chat_id=? AND user_id=? ORDER BY id DESC LIMIT 1",
            (interaction.guild_id, interaction.user.id),
        ).fetchone()
        if not row:
            await interaction.response.send_message("Você não tem registros para desfazer.")
            return
        conn.execute("DELETE FROM registros WHERE id=?", (row[0],))
        novo_total = total_mes_usuario(conn, interaction.guild_id, interaction.user.id)
    await interaction.response.send_message(
        f"↩️ Removido o último registro (-{plural(row[1])}). Seu total do mês: {plural(novo_total)}"
    )
    if interaction.guild:
        await sincronizar_cargos(interaction.guild, interaction.channel)
        await atualizar_painel(interaction.guild_id)
    agendar_snapshot()


# Quando o Discord bloqueia o IP (429 global, comum no IP compartilhado do Render grátis),
# tentar de novo na hora só prolonga o bloqueio. Então espera antes de sair e deixar o Render religar.
ESPERA_BLOQUEIO = int(os.environ.get("ESPERA_BLOQUEIO", 15 * 60))


async def main():
    # O servidor HTTP sobe antes do login, para o health check responder mesmo se o login falhar
    if PORTA_HTTP:
        await bot.iniciar_servidor_http()
    try:
        async with bot:
            await bot.start(TOKEN)
    except discord.HTTPException as erro:
        if erro.status != 429:
            raise
        bot.bloqueado_ate = time.monotonic() + ESPERA_BLOQUEIO
        print(
            f"Discord bloqueou o IP temporariamente (429). Esperando {ESPERA_BLOQUEIO // 60} min "
            "antes de tentar de novo."
        )
        await asyncio.sleep(ESPERA_BLOQUEIO)
        raise SystemExit(1)  # o Render reinicia o processo e ele tenta entrar de novo


if __name__ == "__main__":
    discord.utils.setup_logging()  # mesmos logs que o bot.run() mostrava
    asyncio.run(main())
