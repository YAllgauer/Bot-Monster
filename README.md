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
| `servidor/` | Instalação do bot no servidor e scripts dele (`bot`, atualização, backup, token) |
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
| `SITE_URL` | não | Site que recebe o ranking (`https://monstro.drakesh.tech`). Com `SITE_TOKEN`, o bot manda o resumo em `POST /api/snapshot` a cada registro e a cada 5 minutos |
| `SITE_TOKEN` | não | Senha do envio ao site (a mesma do `SNAPSHOT_TOKEN` do `monstro-front`). **Segredo:** só em `/etc/bot-monster.env` |

## Servidor (hospedagem atual)

O bot roda num VPS Ubuntu 24.04, num container Docker.

### Onde fica cada coisa

| Caminho | O que é |
|---|---|
| `/opt/bot-monster/app` | Clone deste repositório |
| `/etc/bot-monster.env` | `DISCORD_TOKEN` e `CANAL_ID` (fora do Git, só o root lê) |
| `/var/lib/bot-monster/monster.db` | Banco do ranking, montado no container em `/dados` |
| `/var/backups/bot-monster/` | Backup diário do banco, às 4h (guarda 30 dias), **cifrado com age** (`monster-AAAA-MM-DD.db.age`). Para abrir, com a chave privada (fica no Passbolt, nunca no servidor): `age -d -i chave.txt monster-AAAA-MM-DD.db.age > monster.db` |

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
| `bot-monster-atualizar --forcar` | Reconstrói o container mesmo sem novidade no GitHub |
| `usermod -aG bot-gerenciar <usuario>` | Libera o comando `bot` para um integrante |

Usuários SSH, firewall, Caddy, backups no PC e o resto do servidor ficam no repositório **Drakesh-do-disc/drakeshsrv**
(pasta `Documents/drakesh/drakeshsrv`). Este repositório tem só o que é do bot.

### Instalar o bot num servidor

Num servidor que já tem a base do drakeshsrv (Docker, firewall, SSH):

```powershell
scp -r servidor root@IP:/root/bot-monster-servidor
ssh root@IP bash /root/bot-monster-servidor/instalar.sh
```

No fim ele mostra os próximos passos: liberar a chave do servidor no GitHub (*Settings → Deploy keys*), `bot-monster-trocar-token` e `bot-monster-atualizar`. Ele pode ser rodado de novo sem problema.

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

### Na GPU do Google Colab (recomendado)

Abra [`ia_latas/treinar_colab.ipynb`](ia_latas/treinar_colab.ipynb) no [Colab](https://colab.research.google.com)
(Arquivo → Fazer upload de notebook), escolha o ambiente **GPU (T4)** e rode tudo. Ele:
1. recebe os dois `.zip` do Roboflow (formato YOLOv8), pelo Google Drive ou por upload, e junta num só: o novo
   (1 classe `monster`) e o antigo (15 sabores viram `monster`; a classe `none` vira exemplo negativo);
2. treina o `yolov8n` (até 150 épocas, para sozinho se não melhorar em 30);
3. mostra a nota no conjunto de teste e quantas fotos de teste a regra do bot (confiança ≥ 0,5) acerta;
4. exporta o ONNX (640, opset 12) e confere com o OpenCV que a saída é `(1, 5, 8400)`, igual ao bot;
5. baixa `monster.onnx`, `monster.pt` e `resultados.zip`.

Ponha `monster.onnx` e `monster.pt` em `modelo/`, dê `git push` e rode `bot atualizar` no servidor.

Dataset atual (29/11): **790 imagens**. São 725 do Roboflow do Henrique (`My First Project v2`, com 121 fotos de
outras latas e energéticos marcadas como Null) e 65 do antigo. Divisão 536/170/84, com 211 fotos sem Monster
(exemplos negativos). O notebook manda 20% das fotos sem Monster do treino para a validação e 10% para o teste
(`REDISTRIBUIR_NEGATIVAS`), porque o Roboflow tinha posto todas as novas no treino. O `.zip` (~100 MB) **não vai para o
git**: o GitHub recusa arquivos acima de 100 MB.

### No PC (CPU, dataset antigo)

Precisa do ultralytics (`pip install ultralytics onnx`), que **não** é usado pelo bot.

```powershell
cd ia_latas
python treinar_monster.py
python testar_monster.py foto.jpg
yolo export model=runs/detect/monster_unico/weights/best.pt format=onnx imgsz=640
```

Depois copie o `best.onnx` gerado para `modelo/monster.onnx` (e o `best.pt` para `modelo/monster.pt`).

Dataset antigo: [monster_energy (Roboflow Universe)](https://universe.roboflow.com/necobot/monster_energy-xd1jn/dataset/1), licença CC BY 4.0.
