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
    # "|| true": a key missing from the file is normal, not an error (set -e).
    v="$( { grep -E "^${key}=" "$f" || true; } | tail -1 | cut -d= -f2- | sed -e 's/^"//' -e 's/"$//' -e "s/^'//" -e "s/'$//")"
    [[ -n "$v" ]] && { printf '%s' "$v"; return 0; }
  done
  return 0   # not found: print nothing (and don't trip set -e)
}

# KEY<TAB>VALUE lines, built in memory (macOS bash 3.2: no associative arrays).
PAYLOAD=""
add() { [[ -n "$2" ]] && PAYLOAD+="$1"$'\t'"$2"$'\n'; return 0; }
SUPA_URL="$(val SUPABASE_URL .env)"; [[ -n "$SUPA_URL" ]] || SUPA_URL="$(val VITE_SUPABASE_URL frontend/.env)"
SUPA_ANON="$(val SUPABASE_ANON_KEY .env)"; [[ -n "$SUPA_ANON" ]] || SUPA_ANON="$(val VITE_SUPABASE_ANON_KEY frontend/.env)"
add SUPABASE_URL "$SUPA_URL"
add SUPABASE_ANON_KEY "$SUPA_ANON"
for k in SUPABASE_JWT_SECRET KITE_API_KEY KITE_API_SECRET GEMINI_API_KEY GROQ_API_KEY; do
  add "$k" "$(val "$k" .env)"
done
ADMIN="$(val ADMIN_EMAILS .env)"

read -r -p "Your .dev domain (e.g. artha-yourname.dev): " DOMAIN
DOMAIN="${DOMAIN#https://}"; DOMAIN="${DOMAIN%%/*}"
[[ "$DOMAIN" =~ ^[a-z0-9.-]+\.[a-z]{2,}$ ]] || { echo "That doesn't look like a domain." >&2; exit 1; }
echo "Supabase Session pooler connection string:"
echo "  Copy it (with your real password) to the clipboard, then just press Enter here."
echo "  (Or paste it at the hidden prompt; some terminals paste twice, the clipboard avoids that.)"
read -r -s -p "  [Enter = use clipboard] " DB; echo
FROM_CLIPBOARD=0
if [[ -z "$DB" ]] && command -v pbpaste >/dev/null; then
  DB="$(pbpaste)"; FROM_CLIPBOARD=1
fi
# Trim whitespace, line breaks and surrounding quotes a paste can bring along.
DB="$(printf '%s' "$DB" | tr -d '\r\n' | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' -e 's/^["'\'']//' -e 's/["'\'']$//')"
# A doubled paste (the same string twice): keep one copy.
half=$(( ${#DB} / 2 ))
if (( ${#DB} % 2 == 0 && half > 0 )) && [[ "${DB:0:half}" == "${DB:half}" ]]; then DB="${DB:0:half}"; fi
# Percent-encode the password: an '@', ':' or '/' in it would otherwise break the URL.
if [[ "$DB" == postgres*://*@* ]]; then
  DB="$(DB="$DB" python3 -c '
import os, urllib.parse as u
v = os.environ["DB"]
scheme, rest = v.split("://", 1)
cred, host = rest.rsplit("@", 1)          # the host part never contains "@"
user, _, pw = cred.partition(":")
print(f"{scheme}://{user}:{u.quote(u.unquote(pw), safe=str())}@{host}")')"
fi
# Explain a rejection without ever printing the password.
safe="$(printf '%s' "$DB" | sed -E 's#(://[^:/@]+):[^@]*@#\1:***@#')"
if [[ -z "$DB" ]]; then
  echo "Nothing was pasted. Copy it from Supabase -> Connect -> Session pooler." >&2; exit 1
elif [[ "$DB" != postgres*://* ]]; then
  echo "It doesn't start with postgresql:// (it starts: ${safe:0:16}...)." >&2; exit 1
elif [[ "$DB" == *:6543/* ]]; then
  echo "That's the Transaction pooler (port 6543). Use the Session pooler (port 5432) on the same page." >&2; exit 1
elif [[ "$(printf '%s' "$DB" | grep -o 'postgres[a-z]*://' | wc -l | tr -d ' ')" -gt 1 ]]; then
  echo "That's more than one connection string run together (pasted twice?). Paste it once." >&2; exit 1
elif [[ "$DB" == *"["*"]"* ]]; then
  echo "It still has a [PLACEHOLDER] in it (e.g. [YOUR-PASSWORD]); replace it with your database password." >&2; exit 1
elif [[ "$DB" == *"@db."*".supabase.co"* ]]; then
  echo "That's the direct connection (IPv6-only on the free plan). Use the Session pooler: its host ends in pooler.supabase.com." >&2; exit 1
elif [[ "$DB" != *@*:5432/* ]]; then
  echo "Expected ...@<host>:5432/<database>; got: $safe" >&2; exit 1
fi
[[ "$DB" == *sslmode=* ]] || DB="${DB}$([[ "$DB" == *\?* ]] && echo '&' || echo '?')sslmode=require"
echo "  Using: $safe"
if (( FROM_CLIPBOARD )); then pbcopy < /dev/null; echo "  (clipboard cleared)"; fi
if [[ -z "$ADMIN" ]]; then
  read -r -p "Operator (admin) email(s), comma-separated: " ADMIN
fi
add ADMIN_EMAILS "$ADMIN"
add ARTHA_DOMAIN "$DOMAIN"
add ALLOWED_ORIGINS "https://$DOMAIN"
add KITE_REDIRECT_URL "https://$DOMAIN/api/kite/callback"
add DATABASE_URL "$DB"

echo "Will set on $VM:"
printf '%s' "$PAYLOAD" | cut -f1 | sort | sed 's/^/  /'

# Ship the lines over stdin; the remote side rewrites only those keys.
printf '%s' "$PAYLOAD" | \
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
empty = [l.split(\"=\")[0] for l in lines if l and not l.startswith(\"#\") and l.split(\"=\", 1)[1:] == [\"\"]]
print(\"Updated /opt/artha/.env.\", (\"Still empty: \" + \", \".join(empty)) if empty else \"Nothing left empty.\")
"'
unset DB PAYLOAD
