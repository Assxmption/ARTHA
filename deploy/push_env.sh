#!/usr/bin/env bash
# Fill the production /opt/artha/.env on the VM from YOUR machine, without any
# secret being printed or pasted anywhere.
#
#   bash deploy/push_env.sh                    # VM defaults below
#   VM=artha@1.2.3.4 SSH_KEY=~/.ssh/key bash deploy/push_env.sh
#
# * Copies these keys from your local .env (and frontend/.env for the Supabase
#   URL/anon key) if set there: SUPABASE_URL, SUPABASE_ANON_KEY,
#   SUPABASE_JWT_SECRET, KITE_API_KEY, KITE_API_SECRET, GEMINI_API_KEY,
#   GROQ_API_KEY, ADMIN_EMAILS.
# * Asks for the .dev domain and (hidden input) the Supabase Session pooler
#   connection string (port 5432), then derives ALLOWED_ORIGINS and
#   KITE_REDIRECT_URL from the domain.
# * Only replaces the listed keys on the VM; everything else in the file
#   (APP_ENV, KITE_SESSION_KEY, ...) is left as it is.
set -euo pipefail
cd "$(dirname "$0")/.."

VM="${VM:-artha@172.128.33.241}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519_new}"

val() {  # first non-empty value of KEY in the given env files
  local key="$1"; shift
  local f v
  for f in "$@"; do
    [[ -f "$f" ]] || continue
    v="$(grep -E "^${key}=" "$f" | tail -1 | cut -d= -f2- | sed -e 's/^"//' -e 's/"$//' -e "s/^'//" -e "s/'$//")"
    [[ -n "$v" ]] && { printf '%s' "$v"; return; }
  done
}

declare -A KV=()
KV[SUPABASE_URL]="$(val SUPABASE_URL .env)"; [[ -n "${KV[SUPABASE_URL]}" ]] || KV[SUPABASE_URL]="$(val VITE_SUPABASE_URL frontend/.env)"
KV[SUPABASE_ANON_KEY]="$(val SUPABASE_ANON_KEY .env)"; [[ -n "${KV[SUPABASE_ANON_KEY]}" ]] || KV[SUPABASE_ANON_KEY]="$(val VITE_SUPABASE_ANON_KEY frontend/.env)"
for k in SUPABASE_JWT_SECRET KITE_API_KEY KITE_API_SECRET GEMINI_API_KEY GROQ_API_KEY ADMIN_EMAILS; do
  KV[$k]="$(val "$k" .env)"
done

read -r -p "Your .dev domain (e.g. artha-yourname.dev): " DOMAIN
DOMAIN="${DOMAIN#https://}"; DOMAIN="${DOMAIN%%/*}"
[[ "$DOMAIN" =~ ^[a-z0-9.-]+\.[a-z]{2,}$ ]] || { echo "That doesn't look like a domain." >&2; exit 1; }
read -r -s -p "Supabase Session pooler connection string (hidden, port 5432): " DB; echo
[[ "$DB" == postgres*://*:5432/* ]] || { echo "Expected a postgresql://...:5432/... session-pooler string." >&2; exit 1; }
[[ "$DB" == *sslmode=* ]] || DB="${DB}$([[ "$DB" == *\?* ]] && echo '&' || echo '?')sslmode=require"
if [[ -z "${KV[ADMIN_EMAILS]}" ]]; then
  read -r -p "Operator (admin) email(s), comma-separated: " ADMIN; KV[ADMIN_EMAILS]="$ADMIN"
fi

KV[ARTHA_DOMAIN]="$DOMAIN"
KV[ALLOWED_ORIGINS]="https://$DOMAIN"
KV[KITE_REDIRECT_URL]="https://$DOMAIN/api/kite/callback"
KV[DATABASE_URL]="$DB"

echo "Will set on $VM:"
for k in "${!KV[@]}"; do printf '  %-20s %s\n' "$k" "$([[ -n "${KV[$k]}" ]] && echo set || echo '(empty, left as is)')"; done | sort

# Ship KEY<TAB>VALUE lines over stdin; the remote side rewrites only those keys.
for k in "${!KV[@]}"; do [[ -n "${KV[$k]}" ]] && printf '%s\t%s\n' "$k" "${KV[$k]}"; done | \
  ssh -i "$SSH_KEY" "$VM" 'python3 -c "
import sys, pathlib
p = pathlib.Path(\"/opt/artha/.env\")
lines = p.read_text().splitlines()
new = dict(l.split(\"\t\", 1) for l in sys.stdin.read().splitlines() if \"\t\" in l)
seen = set()
for i, l in enumerate(lines):
    k = l.split(\"=\", 1)[0]
    if k in new and not l.lstrip().startswith(\"#\"):
        lines[i] = k + \"=\" + new[k]; seen.add(k)
lines += [k + \"=\" + v for k, v in new.items() if k not in seen]
p.write_text(chr(10).join(lines) + chr(10))
p.chmod(0o600)
empty = [l.split(\"=\")[0] for l in lines if l and not l.startswith(\"#\") and l.endswith(\"=\")]
print(\"Updated /opt/artha/.env.\", (\"Still empty: \" + \", \".join(empty)) if empty else \"Nothing left empty.\")
"'
unset DB KV
