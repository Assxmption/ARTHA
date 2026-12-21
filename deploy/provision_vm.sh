#!/usr/bin/env bash
# Provision the ARTHA VM (Azure for Students B1s, Ubuntu 24.04, indiasouthcentral).
# Idempotent: safe to re-run after editing anything in deploy/.
#
#   scp -r deploy/ azureuser@<vm-ip>:~/artha-deploy
#   ssh azureuser@<vm-ip> 'sudo SSH_ALLOW_CIDR=203.0.113.7/32 bash ~/artha-deploy/provision_vm.sh'
#
# Env knobs:
#   SSH_ALLOW_CIDR  restrict port 22 to this CIDR (default: open; the Azure NSG
#                   should restrict it too)
#   DEPLOY_USER     account that GitHub Actions SSHes in as (default: $SUDO_USER)
#   PG_CLIENT_MAJOR postgresql-client major for backups (default 17; must be
#                   >= the Supabase server's major version)
#   SWAP_SIZE_GB    swapfile size (default 2)
#   DEPLOY_PUBKEY   the GitHub deploy key's public key ("ssh-ed25519 AAAA..."):
#                   installed for DEPLOY_USER locked to /opt/artha/bin/ssh-gate,
#                   so it can only run named deploy commands (never a shell)
set -Eeuo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_USER="${DEPLOY_USER:-${SUDO_USER:-azureuser}}"
PG_CLIENT_MAJOR="${PG_CLIENT_MAJOR:-17}"
SWAP_SIZE_GB="${SWAP_SIZE_GB:-2}"
SSH_ALLOW_CIDR="${SSH_ALLOW_CIDR:-}"
ARTHA_DIR=/opt/artha

log() { printf '\n==> %s\n' "$*"; }
die() { printf 'provision: %s\n' "$*" >&2; exit 1; }
trap 'die "failed at line $LINENO: $BASH_COMMAND"' ERR

[[ $EUID -eq 0 ]] || die "run as root (sudo)"
id "$DEPLOY_USER" >/dev/null 2>&1 || die "user $DEPLOY_USER does not exist"
for f in docker-compose.prod.yml Caddyfile backup.sh artha-backup.service artha-backup.timer remote_deploy.sh ssh_gate.sh; do
  [[ -f "$SRC_DIR/$f" ]] || die "missing $SRC_DIR/$f (copy the whole deploy/ directory)"
done
# shellcheck source=/dev/null
. /etc/os-release
[[ "${ID:-}" == ubuntu && "${VERSION_ID:-}" == 24.04 ]] \
  || echo "warning: tested on Ubuntu 24.04, this is ${PRETTY_NAME:-unknown}" >&2

export DEBIAN_FRONTEND=noninteractive

# Copy src to dest with mode/owner, only when content differs; prints "changed".
install_if_changed() { # src dest mode owner
  if [[ -f "$2" ]] && cmp -s "$1" "$2"; then
    chmod "$3" "$2"; chown "$4" "$2"; return 0
  fi
  install -m "$3" -o "${4%%:*}" -g "${4##*:}" "$1" "$2"
  echo "changed"
}

# ── Swap ──────────────────────────────────────────────────────────────────────
log "swap: ${SWAP_SIZE_GB} GB /swapfile, vm.swappiness=10"
if [[ ! -f /swapfile ]]; then
  fallocate -l "${SWAP_SIZE_GB}G" /swapfile
  chmod 600 /swapfile
  mkswap /swapfile >/dev/null
fi
grep -qx /swapfile <<<"$(swapon --show=NAME --noheadings)" || swapon /swapfile
grep -qE '^/swapfile\s' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
printf 'vm.swappiness=10\nvm.vfs_cache_pressure=50\n' > /etc/sysctl.d/99-artha.conf
sysctl -q --system

# ── Base packages ─────────────────────────────────────────────────────────────
log "base packages"
apt-get update -q
apt-get install -yq --no-install-recommends \
  ca-certificates curl gnupg ufw fail2ban unattended-upgrades python3 jq

# ── Docker Engine + compose plugin (Docker's apt repo) ────────────────────────
log "docker engine"
install -d -m 0755 /etc/apt/keyrings
if [[ ! -s /etc/apt/keyrings/docker.asc ]]; then
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  chmod a+r /etc/apt/keyrings/docker.asc
fi
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
  > /etc/apt/sources.list.d/docker.list

# ── PostgreSQL client from PGDG (pg_dump must be >= the server's major) ───────
if [[ ! -s /etc/apt/keyrings/postgresql.asc ]]; then
  curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc -o /etc/apt/keyrings/postgresql.asc
  chmod a+r /etc/apt/keyrings/postgresql.asc
fi
echo "deb [signed-by=/etc/apt/keyrings/postgresql.asc] https://apt.postgresql.org/pub/repos/apt ${VERSION_CODENAME}-pgdg main" \
  > /etc/apt/sources.list.d/pgdg.list

apt-get update -q
apt-get install -yq --no-install-recommends \
  docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin \
  "postgresql-client-${PG_CLIENT_MAJOR}"

tmp="$(mktemp)"
cat > "$tmp" <<'JSON'
{
  "log-driver": "json-file",
  "log-opts": { "max-size": "10m", "max-file": "3" },
  "live-restore": true
}
JSON
if [[ "$(install_if_changed "$tmp" /etc/docker/daemon.json 0644 root:root)" == changed ]]; then
  systemctl restart docker
fi
rm -f "$tmp"
systemctl enable --now docker containerd >/dev/null
usermod -aG docker "$DEPLOY_USER"

# ── Firewall ──────────────────────────────────────────────────────────────────
# Note: Docker publishes 80/443 through its own iptables chains, so they are
# reachable whatever ufw says; the app container publishes nothing.
log "ufw"
ufw default deny incoming >/dev/null
ufw default allow outgoing >/dev/null
if [[ -n "$SSH_ALLOW_CIDR" ]]; then
  ufw allow from "$SSH_ALLOW_CIDR" to any port 22 proto tcp comment 'ssh' >/dev/null
  # Drop any earlier open-to-all SSH rule.
  ufw --force delete allow 22/tcp >/dev/null 2>&1 || true
  ufw --force delete allow OpenSSH >/dev/null 2>&1 || true
else
  ufw allow 22/tcp comment 'ssh' >/dev/null
fi
ufw allow 80/tcp comment 'http (ACME + redirect)' >/dev/null
ufw allow 443/tcp comment 'https' >/dev/null
ufw allow 443/udp comment 'http/3' >/dev/null
ufw --force enable >/dev/null
ufw status verbose

# ── fail2ban ──────────────────────────────────────────────────────────────────
log "fail2ban"
tmp="$(mktemp)"
cat > "$tmp" <<'INI'
[sshd]
enabled  = true
backend  = systemd
maxretry = 5
findtime = 10m
bantime  = 1h
INI
if [[ "$(install_if_changed "$tmp" /etc/fail2ban/jail.d/artha.local 0644 root:root)" == changed ]]; then
  systemctl restart fail2ban
fi
rm -f "$tmp"
systemctl enable --now fail2ban >/dev/null

# ── Unattended security upgrades (no automatic reboot) ────────────────────────
log "unattended-upgrades"
cat > /etc/apt/apt.conf.d/20auto-upgrades <<'CONF'
APT::Periodic::Update-Package-Lists "1";
APT::Periodic::Unattended-Upgrade "1";
APT::Periodic::AutocleanInterval "7";
CONF
systemctl enable --now unattended-upgrades >/dev/null

# ── /opt/artha ────────────────────────────────────────────────────────────────
log "$ARTHA_DIR"
install -d -m 0750 -o "$DEPLOY_USER" -g "$DEPLOY_USER" "$ARTHA_DIR"
install_if_changed "$SRC_DIR/docker-compose.prod.yml" "$ARTHA_DIR/docker-compose.prod.yml" 0644 "$DEPLOY_USER:$DEPLOY_USER" >/dev/null
install_if_changed "$SRC_DIR/Caddyfile" "$ARTHA_DIR/Caddyfile" 0644 "$DEPLOY_USER:$DEPLOY_USER" >/dev/null
# Image tag for compose interpolation; deploy.yml rewrites it on every deploy.
[[ -f "$ARTHA_DIR/tag.env" ]] || install -m 0644 -o "$DEPLOY_USER" -g "$DEPLOY_USER" /dev/stdin "$ARTHA_DIR/tag.env" <<<'ARTHA_TAG=latest'

if [[ ! -f "$ARTHA_DIR/.env" ]]; then
  # Owned by the deploy user: the compose CLI (not the daemon) reads env_file.
  install -m 0600 -o "$DEPLOY_USER" -g "$DEPLOY_USER" /dev/stdin "$ARTHA_DIR/.env" <<'ENV'
# ARTHA production settings. Fill in every empty value, then:
#   artha up -d
# Never commit this file. Values set here override the image's defaults, so
# do not leave APP_ENV / AUTH_REQUIRED empty.

# ── Fixed by this deployment's topology (not secrets) ──
APP_ENV=production
AUTH_REQUIRED=true
ARTHA_DB_SCHEMA=artha
# One proxy (Caddy) in front of the app.
TRUSTED_PROXY_HOPS=1

# ── Site ──
# Bare domain, e.g. artha.example.dev (Caddy gets the certificate for it).
ARTHA_DOMAIN=
# https://<ARTHA_DOMAIN>
ALLOWED_ORIGINS=
ADMIN_EMAILS=

# ── Database: Supabase Session pooler (IPv4, port 5432, NOT 6543) ──
# postgresql://postgres.<project-ref>:<password>@aws-0-<region>.pooler.supabase.com:5432/postgres?sslmode=require
DATABASE_URL=

# ── Supabase Auth ──
SUPABASE_URL=
SUPABASE_ANON_KEY=
SUPABASE_JWT_SECRET=

# ── Zerodha Kite (leave KITE_API_KEY empty to run without Kite) ──
KITE_API_KEY=
KITE_API_SECRET=
# https://<ARTHA_DOMAIN>/api/kite/callback
KITE_REDIRECT_URL=
# Fernet key: python3 -c "import base64,os;print(base64.urlsafe_b64encode(os.urandom(32)).decode())"
KITE_SESSION_KEY=

# ── LLM providers ──
GEMINI_API_KEY=
GROQ_API_KEY=
ENV
  echo "created $ARTHA_DIR/.env (template, mode 0600): fill it in"
fi

# `artha <compose args>`: compose with the right files, e.g. `artha logs -f app`.
install -m 0755 /dev/stdin /usr/local/bin/artha <<'SH'
#!/bin/sh
exec docker compose --env-file /opt/artha/tag.env -f /opt/artha/docker-compose.prod.yml "$@"
SH

# ── Nightly encrypted backups ─────────────────────────────────────────────────
log "backups"
# age from the official release, pinned by sha256 (the digest GitHub lists for
# the asset). Ubuntu 24.04 ships age 1.1.1, which cannot encrypt to the
# post-quantum (age1pq1...) keys that age-keygen >= 1.4 generates by default.
AGE_VERSION=1.4.0
AGE_SHA256=63d2f666efd5456eff86c956449ecb322f2b6eb6c5a5af4714ebb318650867cd
if [[ "$(/usr/local/bin/age --version 2>/dev/null)" != "v$AGE_VERSION" ]]; then
  tmp="$(mktemp -d)"
  curl -fsSL -o "$tmp/age.tgz" \
    "https://github.com/FiloSottile/age/releases/download/v$AGE_VERSION/age-v$AGE_VERSION-linux-amd64.tar.gz"
  echo "$AGE_SHA256  $tmp/age.tgz" | sha256sum -c --quiet
  tar -xzf "$tmp/age.tgz" -C "$tmp"
  install -m 0755 -o root -g root "$tmp/age/age" /usr/local/bin/age
  rm -rf "$tmp"
fi
install -d -m 0700 /etc/artha /var/backups/artha
install_if_changed "$SRC_DIR/backup.sh" /usr/local/sbin/artha-backup 0750 root:root >/dev/null
units_changed=""
for u in artha-backup.service artha-backup.timer; do
  if [[ "$(install_if_changed "$SRC_DIR/$u" "/etc/systemd/system/$u" 0644 root:root)" == changed ]]; then
    units_changed=1
  fi
done
if [[ ! -f /etc/artha/backup.env ]]; then
  install -m 0600 -o root -g root /dev/stdin /etc/artha/backup.env <<'ENV'
# Read by /usr/local/sbin/artha-backup (root only). See docs/DEPLOYMENT.md.
# Storage account in indiasouthcentral holding the private container below.
AZ_STORAGE_ACCOUNT=
AZ_CONTAINER=artha-backups
# Container SAS with racwdl permissions (no leading '?'), e.g. from:
#   az storage container generate-sas --account-name <acct> --name artha-backups \
#     --permissions racwdl --expiry 2027-12-31 --https-only --auth-mode key -o tsv
AZ_SAS_TOKEN=
# One or more age public keys (age1...), one per line. Keep the matching
# identity OFF this VM.
AGE_RECIPIENTS_FILE=/etc/artha/backup-recipients.txt
ENV
fi
[[ -f /etc/artha/backup-recipients.txt ]] || install -m 0600 -o root -g root /dev/null /etc/artha/backup-recipients.txt
if [[ -n "$units_changed" ]]; then systemctl daemon-reload; fi
systemctl enable --now artha-backup.timer >/dev/null

log "ssh: hardening + deploy gate"
install -d -m 0755 -o root -g root "$ARTHA_DIR/bin"
install -m 0755 -o root -g root "$SRC_DIR/remote_deploy.sh" "$ARTHA_DIR/bin/artha-deploy"
install -m 0755 -o root -g root "$SRC_DIR/ssh_gate.sh" "$ARTHA_DIR/bin/ssh-gate"
cat > /etc/ssh/sshd_config.d/10-artha.conf <<'SSHD'
# ARTHA: keys only; no root; few attempts per connection.
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin no
PubkeyAuthentication yes
MaxAuthTries 3
LoginGraceTime 20
ClientAliveInterval 300
ClientAliveCountMax 2
X11Forwarding no
SSHD
sshd -t && systemctl reload ssh
DEPLOY_PUBKEY="${DEPLOY_PUBKEY:-}"
if [[ -n "$DEPLOY_PUBKEY" ]]; then
  ak="$(getent passwd "$DEPLOY_USER" | cut -d: -f6)/.ssh/authorized_keys"
  material="$(awk '{print $2}' <<< "$DEPLOY_PUBKEY")"
  [[ -n "$material" ]] || die "DEPLOY_PUBKEY is not an OpenSSH public key"
  install -d -m 0700 -o "$DEPLOY_USER" -g "$DEPLOY_USER" "$(dirname "$ak")"
  touch "$ak"
  # Drop any existing line for this key (restricted or not), then add the locked one.
  grep -vF "$material" "$ak" > "$ak.tmp" || true
  printf 'command="%s/bin/ssh-gate",restrict %s\n' "$ARTHA_DIR" "$DEPLOY_PUBKEY" >> "$ak.tmp"
  install -m 0600 -o "$DEPLOY_USER" -g "$DEPLOY_USER" "$ak.tmp" "$ak"
  rm -f "$ak.tmp"
  echo "deploy key locked to $ARTHA_DIR/bin/ssh-gate for $DEPLOY_USER"
fi

log "done"
cat <<EOF
Next:
  1. Fill in $ARTHA_DIR/.env, /etc/artha/backup.env and /etc/artha/backup-recipients.txt
  2. Log out and back in (docker group), then: artha pull && artha up -d
  3. Test the backup: sudo systemctl start artha-backup && journalctl -u artha-backup -n 50
EOF
