#!/bin/bash
# Monta um servidor do Bot Monster do zero (Ubuntu 24.04, rodando como root).
# Pode ser rodado de novo sem problema: só ajusta o que estiver diferente.
#
# Do PC:   scp -r servidor root@IP:/root/servidor
#          ssh root@IP bash /root/servidor/instalar.sh
set -euo pipefail

AQUI="$(cd "$(dirname "$0")" && pwd)"
ARQ="$AQUI/arquivos"
etapa() { echo; echo "==> $*"; }

[ "$(id -u)" = 0 ] || { echo "Rode como root."; exit 1; }
. /etc/os-release
[ "$ID" = ubuntu ] || echo "Aviso: feito para Ubuntu 24.04 (este é $PRETTY_NAME)."

etapa "Fuso horário de Brasília"
timedatectl set-timezone America/Sao_Paulo

etapa "Atualizando o sistema e instalando pacotes"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get -y -qq -o Dpkg::Options::=--force-confold full-upgrade >/dev/null
apt-get install -y -qq git sqlite3 python3 docker.io docker-compose-v2 docker-buildx \
  ufw fail2ban unattended-upgrades >/dev/null
systemctl enable -q --now docker fail2ban unattended-upgrades

etapa "Scripts e configurações"
install -m 755 "$ARQ/usr/local/bin/bot"                    /usr/local/bin/bot
install -m 755 "$ARQ/usr/local/bin/bot-monster-atualizar"  /usr/local/bin/bot-monster-atualizar
install -m 755 "$ARQ/usr/local/bin/bot-monster-backup"     /usr/local/bin/bot-monster-backup
install -m 755 "$ARQ/usr/local/sbin/bot-monster-ctl"       /usr/local/sbin/bot-monster-ctl
install -m 700 "$ARQ/usr/local/sbin/bot-monster-trocar-token"    /usr/local/sbin/bot-monster-trocar-token
install -m 700 "$ARQ/usr/local/sbin/bot-monster-novo-integrante" /usr/local/sbin/bot-monster-novo-integrante
install -m 644 "$ARQ/etc/systemd/system/bot-monster-backup.service" /etc/systemd/system/
install -m 644 "$ARQ/etc/systemd/system/bot-monster-backup.timer"   /etc/systemd/system/
install -m 644 "$ARQ/etc/apt/apt.conf.d/52bot-monster-reboot"       /etc/apt/apt.conf.d/
systemctl daemon-reload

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

etapa "SSH: root só com chave"
if [ -s /root/.ssh/authorized_keys ]; then
  install -m 644 "$ARQ/etc/ssh/sshd_config.d/01-bot-monster.conf" /etc/ssh/sshd_config.d/
  sshd -t && systemctl reload ssh
  echo "Feito."
else
  echo "PULADO: o root ainda não tem chave SSH (/root/.ssh/authorized_keys)."
  echo "Bloquear a senha do root agora trancaria você para fora. Adicione a chave e rode de novo."
fi

etapa "Firewall (só SSH)"
ufw allow OpenSSH >/dev/null
ufw --force enable >/dev/null
ufw status | head -1

etapa "Pronto! Próximos passos"
cat <<EOF
1. No GitHub (Settings > Deploy keys > Add deploy key, sem acesso de escrita), cole:
   $(cat "$CHAVE.pub")
2. Token do bot:            bot-monster-trocar-token
3. Ligar o bot:             bot-monster-atualizar
4. Criar integrantes:       bot-monster-novo-integrante <usuario> [admin]
5. Para recuperar o ranking, copie um backup para /var/lib/bot-monster/monster.db
   (com o bot parado) e rode: chown 10001:10001 /var/lib/bot-monster/monster.db
EOF
