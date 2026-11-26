#!/bin/bash
# Instala o Bot Monster num servidor que já tem a base (repositório drakesh-servidor: Docker,
# firewall, SSH, atualizações). Rodando como root. Pode ser rodado de novo sem problema.
#
# Do PC:   scp -r servidor root@IP:/root/bot-monster-servidor
#          ssh root@IP bash /root/bot-monster-servidor/instalar.sh
set -euo pipefail

AQUI="$(cd "$(dirname "$0")" && pwd)"
ARQ="$AQUI/arquivos"
etapa() { echo; echo "==> $*"; }

[ "$(id -u)" = 0 ] || { echo "Rode como root."; exit 1; }
command -v docker >/dev/null || { echo "Docker não encontrado. Rode antes o instalar.sh do repositório drakeshsrv."; exit 1; }
command -v sqlite3 >/dev/null || apt-get install -y -qq sqlite3 >/dev/null

etapa "Scripts do bot"
install -m 755 "$ARQ/usr/local/bin/bot"                    /usr/local/bin/bot
install -m 755 "$ARQ/usr/local/bin/bot-monster-atualizar"  /usr/local/bin/bot-monster-atualizar
install -m 755 "$ARQ/usr/local/bin/bot-monster-backup"     /usr/local/bin/bot-monster-backup
install -m 755 "$ARQ/usr/local/sbin/bot-monster-ctl"       /usr/local/sbin/bot-monster-ctl
install -m 700 "$ARQ/usr/local/sbin/bot-monster-trocar-token" /usr/local/sbin/bot-monster-trocar-token
install -m 644 "$ARQ/etc/systemd/system/bot-monster-backup.service" /etc/systemd/system/
install -m 644 "$ARQ/etc/systemd/system/bot-monster-backup.timer"   /etc/systemd/system/
systemctl daemon-reload
systemctl enable -q --now bot-monster-backup.timer

etapa "Usuário do bot, pastas e chave de acesso ao GitHub"
id monster >/dev/null 2>&1 || useradd --system --create-home --home-dir /opt/bot-monster \
  --shell /usr/sbin/nologin monster
install -d -o monster -g monster -m 700 /opt/bot-monster/.ssh
install -d -o 10001 -g 10001 -m 750 /var/lib/bot-monster     # banco (dono = usuário do container)
install -d -m 750 /var/backups/bot-monster
CHAVE=/opt/bot-monster/.ssh/id_ed25519
[ -f "$CHAVE" ] || sudo -u monster ssh-keygen -t ed25519 -f "$CHAVE" -N "" -q -C "deploy-bot-monster@$(hostname)"
ssh-keyscan -t ed25519 github.com 2>/dev/null > /tmp/gh_known && \
  install -o monster -g monster -m 600 /tmp/gh_known /opt/bot-monster/.ssh/known_hosts && rm -f /tmp/gh_known

etapa "Configuração do bot (/etc/bot-monster.env)"
if [ ! -f /etc/bot-monster.env ]; then
  ( umask 077; printf 'CANAL_ID=1572409337970827287\n' > /etc/bot-monster.env )
  echo "Criado sem token. Depois rode: bot-monster-trocar-token"
else
  echo "Já existe, mantido como está."
fi

etapa "Permissões dos integrantes (comando bot)"
getent group bot-gerenciar >/dev/null || groupadd bot-gerenciar
visudo -cf "$ARQ/etc/sudoers.d/bot-monster" >/dev/null
install -m 440 "$ARQ/etc/sudoers.d/bot-monster" /etc/sudoers.d/bot-monster

etapa "Pronto! Próximos passos"
cat <<EOF
1. No GitHub (Settings > Deploy keys > Add deploy key, sem acesso de escrita), cole:
   $(cat "$CHAVE.pub")
2. Token do bot:            bot-monster-trocar-token
3. Ligar o bot:             bot-monster-atualizar
4. Dar o comando "bot" a um integrante: usermod -aG bot-gerenciar <usuario>
5. Para recuperar o ranking, copie um backup para /var/lib/bot-monster/monster.db
   (com o bot parado) e rode: chown 10001:10001 /var/lib/bot-monster/monster.db
EOF
