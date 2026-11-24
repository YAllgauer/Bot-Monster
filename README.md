# Bot Monster 🥤

Bot do Discord que conta as latas de Monster de cada pessoa do servidor, com ranking mensal, sequências de dias, recordes e cargos para o top 3.

Dá para registrar de dois jeitos:
- **Texto:** `+1`, `+2 monstros`, `abri monstro`, `abri 3 monsters`
- **Foto:** mande a foto da lata (sem legenda). Uma IA (YOLOv8) confere se tem uma Monster na imagem; cada foto com lata conta +1 e a resposta mostra a probabilidade. Se não achar, o bot avisa e não registra nada.

O ranking do mês fica numa **mensagem fixada** no canal, que o bot atualiza sozinho.

Comandos: `/ranking`, `/total`, `/meus`, `/streak`, `/recordes`, `/desfazer`.

## Estrutura

| Arquivo | Para que serve |
|---|---|
| `bot_monster_discord.py` | O bot |
| `modelo/monster.onnx` | Modelo de detecção usado pelo bot (roda com OpenCV, sem PyTorch) |
| `modelo/monster.pt` | O mesmo modelo no formato do ultralytics (para testes/retreino) |
| `Dockerfile`, `compose.yml` | Container do bot (como ele roda no servidor) |
| `servidor/` | Instalação e scripts do servidor (ver abaixo) |
| `ia_latas/` | Dataset e scripts para treinar o modelo de novo |
| `render.yaml` | Configuração antiga do Render (não usada mais) |

## Variáveis de ambiente

| Variável | Obrigatória | Descrição |
|---|---|---|
| `DISCORD_TOKEN` | sim | Token do bot (Discord Developer Portal) |
| `CANAL_ID` | recomendada | ID do canal das latas. Sem ela, o bot analisa fotos de **todos** os canais |
| `DB_PATH` | não | Caminho do banco SQLite (padrão `monster.db`; no Docker é `/dados/monster.db`) |
| `MODELO_PATH` | não | Caminho do modelo ONNX (padrão `modelo/monster.onnx`) |
| `PORT` | não | Liga um servidor HTTP de health check nessa porta (só era usado no Render) |

## Servidor (hospedagem atual)

O bot roda num VPS Ubuntu 24.04, num container Docker.

### Onde fica cada coisa

| Caminho | O que é |
|---|---|
| `/opt/bot-monster/app` | Clone deste repositório |
| `/etc/bot-monster.env` | `DISCORD_TOKEN` e `CANAL_ID` (fora do Git, só o root lê) |
| `/var/lib/bot-monster/monster.db` | Banco do ranking, montado no container em `/dados` |
| `/var/backups/bot-monster/` | Backup diário do banco, às 4h (guarda 30 dias) |

### Para os integrantes

Cada integrante entra com o próprio usuário: `ssh usuario@IP-DO-SERVIDOR`.

| Comando | O que faz |
|---|---|
| `bot status` | Mostra se o bot está rodando |
| `bot logs [N]` | Últimas N linhas do log (padrão 50) |
| `bot logs-ao-vivo` | Acompanha o log em tempo real (Ctrl+C para sair) |
| `bot reiniciar` | Reinicia o bot |
| `bot atualizar` | Baixa a versão nova do GitHub e publica |

A atualização é **manual**: depois do `git push`, alguém roda `bot atualizar`. O ranking não é afetado.

### Para quem administra (root)

| Comando | O que faz |
|---|---|
| `bot-monster-trocar-token` | Troca o token do bot (pede o token sem mostrar na tela) |
| `bot-monster-novo-integrante <usuario> [admin]` | Cria um integrante com senha aleatória (troca obrigatória no 1º login). Com `admin`, ganha sudo |
| `bot-monster-atualizar --forcar` | Reconstrói o container mesmo sem novidade no GitHub |

Segurança já configurada: firewall (só SSH), root só com chave SSH, fail2ban, atualizações de segurança automáticas com reinício às 5h quando necessário, integrantes limitados ao comando `bot`.

### Montar um servidor novo

O `servidor/instalar.sh` deixa um Ubuntu 24.04 recém-criado igual ao atual. Antes, o root precisa entrar com chave SSH.

```powershell
scp -r servidor root@NOVO-IP:/root/servidor
ssh root@NOVO-IP bash /root/servidor/instalar.sh
```

No fim ele mostra os próximos passos: liberar a chave do servidor no GitHub (*Settings → Deploy keys*), `bot-monster-trocar-token`, `bot-monster-atualizar` e criar os integrantes. Ele pode ser rodado de novo sem problema.

## Rodar no PC

```powershell
pip install -r requirements.txt
$env:DISCORD_TOKEN = "seu-token"
$env:CANAL_ID = "id-do-canal"   # opcional
python bot_monster_discord.py
```

**Não rode no PC com o bot do servidor ligado**: os dois respondem e cada lata conta em dobro.

## Render (antigo)

O bot rodou no plano grátis do Render antes do servidor próprio (`render.yaml`, health check em `/health`). Foi abandonado porque o IP compartilhado era bloqueado pelo Discord (429) e o banco era apagado a cada reinício.

## Treinar o modelo de novo

Precisa do ultralytics (`pip install ultralytics onnx`), que **não** é usado pelo bot.

```powershell
cd ia_latas
python treinar_monster.py
python testar_monster.py foto.jpg
yolo export model=runs/detect/monster_unico/weights/best.pt format=onnx imgsz=640
```

Depois copie o `best.onnx` gerado para `modelo/monster.onnx` (e o `best.pt` para `modelo/monster.pt`).

Dataset: [monster_energy (Roboflow Universe)](https://universe.roboflow.com/necobot/monster_energy-xd1jn/dataset/1), licença CC BY 4.0.
