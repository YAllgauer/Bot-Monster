# CLAUDE.md — Bot Monster

Contexto para o Claude trabalhar neste repositório. Responda sempre em **português**.

Bot do Discord que conta latas de Monster: texto (`+1`, `abri 2 monsters`) ou **foto**. Uma IA YOLOv8 de
1 classe, rodando em ONNX pelo OpenCV, sem PyTorch, confere se há lata (confiança ≥ 0,5). Ranking mensal
numa mensagem fixada que o bot atualiza sozinho. Detalhes no [README.md](README.md).

**Painel web:** `https://monstro.drakesh.tech` (repo `Drakesh-do-disc/monstro-front`, do Henrique). O site não lê o
banco: o bot manda o resumo em `POST /api/snapshot` (variáveis `SITE_URL` e `SITE_TOKEN`, só em `/etc/bot-monster.env`).
O formato do resumo é combinado com o `server.js` do site: mudou um lado, confira o outro.
O Henrique também mexe neste repositório. **Dê `git pull` antes de mudar.**

**O servidor (VPS, Caddy, Passbolt, segurança, regras gerais) está no repositório `Drakesh-do-disc/drakeshsrv`**
(pasta `Documents\drakesh\drakeshsrv`, ver o `CLAUDE.md` de lá). As regras de lá valem aqui também,
principalmente as cinco abaixo.

## Regras principais
- **O token do bot nunca passa pelo chat nem vai para o git.** Ele existe só em `/etc/bot-monster.env`
  no servidor. Para trocar: `ssh -t root@drakeshsrv bot-monster-trocar-token` (a pessoa cola no terminal).
  **O SSH só funciona pela VPN (Tailscale)**: o app precisa estar ligado no PC.
- **Uma instância só:** o bot roda no servidor. Não rode no PC ao mesmo tempo (cada lata contaria em dobro).
- **Atualização manual:** `git push` e depois, no servidor, `bot atualizar` (ou `bot-monster-atualizar`).
  O ranking (`/var/lib/bot-monster/monster.db`) não é afetado.
- **"git push" do Yan = commit + push.** Autor: `YAllgauer <YAllgauer@users.noreply.github.com>`, sem
  linha `Co-Authored-By` nem outra atribuição ao Claude.
  Nunca faça commit de segredos ou do `monster.db`.
  **Remotes:** `origin` = `Drakesh-do-disc/Bot-Monster` (o principal; o push dispara o aviso no canal de alertas) e
  `pessoal` = `YAllgauer/Bot-Monster` (cópia). Envie para os dois: `git push origin main` e `git push pessoal main`.
- **Mudou algo em `servidor/arquivos/`? Aplique também no servidor**, e vice-versa: é um espelho dos
  arquivos de lá.

## Onde fica cada coisa
| Aqui | No servidor |
|---|---|
| `bot_monster_discord.py`, `Dockerfile`, `compose.yml` | clone de `Drakesh-do-disc/Bot-Monster` em `/opt/bot-monster/app` (usuário `monster`, deploy key só leitura cadastrada no repositório da organização desde 29/11); container `bot-monster` |
| `modelo/monster.onnx` (usado) e `monster.pt` (retreino) | dentro da imagem |
| `servidor/arquivos/` | `bot`, `bot-monster-atualizar`, `bot-monster-backup`, `bot-monster-ctl`, `bot-monster-trocar-token`, sudoers `bot-monster`, timer de backup (4h) |
| `ia_latas/` | — (treino na GPU do Colab: `treinar_colab.ipynb`; no PC: `treinar_monster.py`, `testar_monster.py`) |
| `render.yaml` | — (hospedagem antiga, não usada) |

**Canal das latas:** `CANAL_ID=1572409337970827287`. O painel fixado é achado pelo marcador
`📌 **Ranking ao vivo`.

## Conferir o bot
```
ssh root@drakeshsrv 'docker ps --filter name=bot-monster; docker logs bot-monster --tail 30'
```
O monitoramento do servidor (`https://grafana.drakesh.tech`) também vigia o bot:
- **ContainerParado:** avisa no canal privado do Discord se o container `bot-monster` parar;
- **BackupAtrasado:** avisa se o backup do ranking (todo dia às 4h) atrasar;
- **Grafana:** mostra o consumo de CPU e de memória do bot.
