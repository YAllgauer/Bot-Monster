# Bot Monster 🥤

Bot do Discord que conta as latas de Monster de cada pessoa do servidor, com ranking mensal, sequências de dias, recordes e cargos para o top 3.

Dá para registrar de dois jeitos:
- **Texto:** `+1`, `+2 monstros`, `abri monstro`, `abri 3 monsters`
- **Foto:** mande a foto da lata (sem legenda). Uma IA (YOLOv8) confere se tem uma Monster na imagem; cada foto com lata conta +1. Se não achar, o bot avisa e não registra nada.

Comandos: `/ranking`, `/total`, `/meus`, `/streak`, `/recordes`, `/desfazer`.

## Estrutura

| Arquivo | Para que serve |
|---|---|
| `bot_monster_discord.py` | O bot |
| `modelo/monster.onnx` | Modelo de detecção usado pelo bot (roda com OpenCV, sem PyTorch) |
| `modelo/monster.pt` | O mesmo modelo no formato do ultralytics (para testes/retreino) |
| `ia_latas/` | Dataset e scripts para treinar o modelo de novo |
| `render.yaml` | Configuração do Render |

## Variáveis de ambiente

| Variável | Obrigatória | Descrição |
|---|---|---|
| `DISCORD_TOKEN` | sim | Token do bot (Discord Developer Portal) |
| `CANAL_ID` | recomendada | ID do canal das latas. Sem ela, o bot analisa fotos de **todos** os canais |
| `DB_PATH` | não | Caminho do banco SQLite (padrão `monster.db`) |
| `MODELO_PATH` | não | Caminho do modelo ONNX (padrão `modelo/monster.onnx`) |
| `PORT` | não | Porta do servidor HTTP de health check (o Render define sozinho) |

## Servidor próprio (Docker)

O bot roda num container Docker (`Dockerfile` + `compose.yml`). No servidor:

| Caminho | O que é |
|---|---|
| `/opt/bot-monster/app` | Clone deste repositório |
| `/etc/bot-monster.env` | `DISCORD_TOKEN` e `CANAL_ID` (fora do Git, só o root lê) |
| `/var/lib/bot-monster/monster.db` | Banco do ranking, montado no container em `/dados` |
| `/var/backups/bot-monster/` | Backup diário do banco (30 dias) |

A atualização é **manual**: depois do `git push`, rode `bot atualizar` no servidor. Ele baixa a versão nova, reconstrói o container e reinicia o bot; o ranking não é afetado.

Comandos (qualquer integrante do grupo `bot-gerenciar`): `bot status`, `bot logs [N]`, `bot logs-ao-vivo`, `bot reiniciar`, `bot atualizar`.

## Deploy no Render (plano grátis)

1. No [Render](https://dashboard.render.com), clique em **New → Blueprint** e escolha este repositório. Ele lê o `render.yaml` e cria o Web Service `bot-monster`.
2. Preencha `DISCORD_TOKEN` e `CANAL_ID` quando ele pedir e confirme.
3. Espere o build terminar. Nos logs deve aparecer `Bot conectado como ...` e `Modelo de detecção carregado`.
4. **Desligue o bot que estiver rodando no seu PC**, senão os dois respondem a cada mensagem e contam em dobro.
5. **Mantenha o bot acordado:** o plano grátis desliga o serviço depois de 15 min sem acessos HTTP (e aí o bot sai do Discord). Crie um monitor grátis no [UptimeRobot](https://uptimerobot.com) do tipo HTTP(s), apontando para `https://<seu-servico>.onrender.com/health`, a cada 5 minutos.

### ⚠️ Limitação do plano grátis: o ranking não é permanente

No plano grátis o disco é apagado sempre que o serviço reinicia ou recebe um deploy novo (cada push no GitHub faz um deploy). Ou seja, **o `monster.db` volta a ficar vazio e o ranking zera**. Para guardar o ranking de verdade, as opções são o plano pago com disco persistente ou um banco externo (Postgres).

## Rodar no PC

```powershell
pip install -r requirements.txt
$env:DISCORD_TOKEN = "seu-token"
$env:CANAL_ID = "id-do-canal"   # opcional
python bot_monster_discord.py
```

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
