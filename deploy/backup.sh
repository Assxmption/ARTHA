#!/usr/bin/env bash
# ARTHA nightly backup: pg_dump (custom format) -> age encryption -> Azure Blob.
# Installed as /usr/local/sbin/artha-backup and run by artha-backup.timer.
#
# What is dumped:
#   artha.dump       --schema=artha          (Fact Store, paper ledger, Kite state, ...)
#   watchlists.dump  --table=public.watchlists
# Two separate dumps on purpose: given both -n and -t, pg_dump dumps ONLY the
# -t tables and silently skips the whole schema (verified on pg_dump 17).
#
# Archive layout (tar, then age-encrypted): artha.dump, watchlists.dump,
# counts.tsv (table, rows before dump, rows after dump), meta.txt.
# deploy/restore_drill.md restores it and checks before <= restored <= after.
#
# Remote layout in container $AZ_CONTAINER:
#   daily/artha-YYYY-MM-DD.tar.age   newest $KEEP_DAILY kept   (dates in IST)
#   monthly/artha-YYYY-MM.tar.age    first good backup of each month, newest $KEEP_MONTHLY kept
# Locally: $LOCAL_DIR/artha-YYYY-MM-DD.tar.age, newest $KEEP_LOCAL kept.
#
# Config: /etc/artha/backup.env (root, 0600) and DATABASE_URL from
# /opt/artha/.env. Neither file is sourced (no code execution from config).
# Exits non-zero on any failure; all output goes to the journal.
set -Eeuo pipefail
umask 077

CONFIG="${ARTHA_BACKUP_CONFIG:-/etc/artha/backup.env}"
APP_ENV_FILE="${ARTHA_ENV_FILE:-/opt/artha/.env}"
LOCAL_DIR="${ARTHA_BACKUP_DIR:-/var/backups/artha}"
KEEP_LOCAL="${KEEP_LOCAL:-7}"
KEEP_DAILY="${KEEP_DAILY:-30}"
KEEP_MONTHLY="${KEEP_MONTHLY:-12}"
AZ_API_VERSION=2023-11-03

log() { printf 'artha-backup: %s\n' "$*"; }
die() { printf 'artha-backup: ERROR: %s\n' "$*" >&2; exit 1; }
trap 'printf "artha-backup: ERROR: line %s: %s (exit %s)\n" "$LINENO" "$BASH_COMMAND" "$?" >&2' ERR

# Last KEY=value line of an env file, surrounding quotes stripped.
read_kv() { # file key
  local v
  v="$(sed -n "s/^[[:space:]]*$2=//p" "$1" | tail -n 1)"
  v="${v%$'\r'}"
  if [[ "$v" == \"*\" || "$v" == \'*\' ]]; then v="${v:1:${#v}-2}"; fi
  printf '%s' "$v"
}

for bin in pg_dump pg_restore psql age curl python3 openssl tar flock; do
  command -v "$bin" >/dev/null || die "missing $bin (run deploy/provision_vm.sh)"
done
[[ -r "$CONFIG" ]] || die "cannot read $CONFIG"
[[ -r "$APP_ENV_FILE" ]] || die "cannot read $APP_ENV_FILE"

AZ_STORAGE_ACCOUNT="$(read_kv "$CONFIG" AZ_STORAGE_ACCOUNT)"
AZ_CONTAINER="$(read_kv "$CONFIG" AZ_CONTAINER)"; AZ_CONTAINER="${AZ_CONTAINER:-artha-backups}"
AZ_SAS_TOKEN="$(read_kv "$CONFIG" AZ_SAS_TOKEN)"; AZ_SAS_TOKEN="${AZ_SAS_TOKEN#\?}"
AGE_RECIPIENTS_FILE="$(read_kv "$CONFIG" AGE_RECIPIENTS_FILE)"
AGE_RECIPIENTS_FILE="${AGE_RECIPIENTS_FILE:-/etc/artha/backup-recipients.txt}"
DATABASE_URL="$(read_kv "$APP_ENV_FILE" DATABASE_URL)"

[[ -n "$AZ_STORAGE_ACCOUNT" ]] || die "AZ_STORAGE_ACCOUNT is empty in $CONFIG"
[[ -n "$AZ_SAS_TOKEN" ]] || die "AZ_SAS_TOKEN is empty in $CONFIG"
grep -q '^age1' "$AGE_RECIPIENTS_FILE" 2>/dev/null || die "no age1... public key in $AGE_RECIPIENTS_FILE"
[[ "$DATABASE_URL" == postgres* ]] || die "DATABASE_URL in $APP_ENV_FILE is not a Postgres URL"

# DATABASE_URL -> libpq environment, so the password never appears in argv
# (/proc/<pid>/cmdline is world-readable; environ is not).
eval "$(python3 - "$DATABASE_URL" <<'PY'
import shlex, sys
from urllib.parse import urlsplit, parse_qs, unquote
u = urlsplit(sys.argv[1])
if u.scheme.split("+")[0] not in ("postgres", "postgresql"):
    sys.exit("not a postgres URL")
q = parse_qs(u.query)
env = {
    "PGHOST": u.hostname or "",
    "PGPORT": str(u.port or 5432),
    "PGUSER": unquote(u.username or ""),
    "PGPASSWORD": unquote(u.password or ""),
    "PGDATABASE": unquote(u.path.lstrip("/")) or "postgres",
    "PGSSLMODE": q.get("sslmode", ["require"])[0],
    "PGCONNECT_TIMEOUT": "20",
    "PGAPPNAME": "artha-backup",
}
for k, v in env.items():
    print(f"export {k}={shlex.quote(v)}")
PY
)"
unset DATABASE_URL

install -d -m 0700 "$LOCAL_DIR"
exec 9>"$LOCAL_DIR/.lock"
flock -n 9 || die "another backup is running"

DAY="$(TZ=Asia/Kolkata date +%F)"
MONTH="${DAY:0:7}"
NAME="artha-${DAY}.tar.age"
WORK="$(mktemp -d "$LOCAL_DIR/.work.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

count_rows() { # out_file
  psql -XAtq -v ON_ERROR_STOP=1 -F $'\t' <<'SQL' | LC_ALL=C sort > "$1"
SELECT format('SELECT %L, count(*) FROM %I.%I',
              schemaname || '.' || tablename, schemaname, tablename)
FROM pg_tables
WHERE schemaname = 'artha' OR (schemaname = 'public' AND tablename = 'watchlists')
ORDER BY 1
\gexec
SQL
}

SECONDS=0
log "dumping (server $(psql -XAtq -c 'SHOW server_version'), $(pg_dump --version))"
count_rows "$WORK/before.tsv"
[[ -s "$WORK/before.tsv" ]] || die "no tables found in schema artha / public.watchlists"
pg_dump --format=custom --compress=6 --no-owner --no-privileges --schema=artha \
  --file="$WORK/artha.dump"
pg_dump --format=custom --compress=6 --no-owner --no-privileges --table=public.watchlists \
  --file="$WORK/watchlists.dump"
count_rows "$WORK/after.tsv"
LC_ALL=C join -t $'\t' "$WORK/before.tsv" "$WORK/after.tsv" > "$WORK/counts.tsv"

# A dump that pg_restore cannot list is corrupt: fail before uploading it.
for d in artha watchlists; do
  pg_restore --list "$WORK/$d.dump" > /dev/null || die "$d.dump is unreadable"
done
{
  echo "created_utc=$(date -u +%FT%TZ)"
  echo "host=$(hostname)"
  echo "server_version=$(psql -XAtq -c 'SHOW server_version')"
  echo "pg_dump=$(pg_dump --version)"
  echo "tables=$(wc -l < "$WORK/counts.tsv")"
} > "$WORK/meta.txt"

tar -C "$WORK" -cf - artha.dump watchlists.dump counts.tsv meta.txt \
  | age --encrypt -R "$AGE_RECIPIENTS_FILE" -o "$WORK/$NAME"
mv -f "$WORK/$NAME" "$LOCAL_DIR/$NAME"
SIZE="$(stat -c %s "$LOCAL_DIR/$NAME")"
log "encrypted $NAME ($SIZE bytes, $(wc -l < "$WORK/counts.tsv") tables) in ${SECONDS}s"

# ── Azure Blob (REST + SAS; no az CLI on a 1 GB VM) ───────────────────────────
# AZ_BLOB_ENDPOINT: override only for Azurite or a local test double.
AZ_BLOB_ENDPOINT="${AZ_BLOB_ENDPOINT:-https://${AZ_STORAGE_ACCOUNT}.blob.core.windows.net}"
BASE="${AZ_BLOB_ENDPOINT%/}/${AZ_CONTAINER}"

az_put() { # local_file blob_name
  local md5
  md5="$(openssl dgst -md5 -binary "$1" | openssl base64 -A)"
  curl -sS --fail-with-body --retry 4 --retry-all-errors --max-time 600 \
    -X PUT -T "$1" \
    -H "x-ms-version: $AZ_API_VERSION" -H "x-ms-blob-type: BlockBlob" \
    -H "Content-MD5: $md5" -H "Content-Type: application/octet-stream" \
    "$BASE/$2?$AZ_SAS_TOKEN" -o /dev/null
}

az_list() { # prefix -> blob names, sorted
  local xml
  xml="$(curl -sS --fail-with-body --retry 4 --retry-all-errors --max-time 60 \
    -H "x-ms-version: $AZ_API_VERSION" \
    "$BASE?restype=container&comp=list&prefix=$1&maxresults=5000&$AZ_SAS_TOKEN")"
  if grep -q '<NextMarker>[^<]' <<<"$xml"; then
    die "listing $1 is paginated (>5000 blobs); refusing to prune"
  fi
  grep -o '<Name>[^<]*</Name>' <<<"$xml" | sed 's#</*Name>##g' | LC_ALL=C sort || true
}

az_delete() { # blob_name
  curl -sS --fail-with-body --retry 4 --retry-all-errors --max-time 60 \
    -X DELETE -H "x-ms-version: $AZ_API_VERSION" -H "x-ms-delete-snapshots: include" \
    "$BASE/$1?$AZ_SAS_TOKEN" -o /dev/null
}

prune_remote() { # prefix keep
  local listing n
  local -a names=()
  listing="$(az_list "$1")"   # a failed listing aborts here, before any delete
  if [[ -n "$listing" ]]; then mapfile -t names <<<"$listing"; fi
  n=${#names[@]}
  if (( n > $2 )); then
    for blob in "${names[@]:0:n-$2}"; do
      log "pruning remote $blob"
      az_delete "$blob"
    done
  fi
}

az_put "$LOCAL_DIR/$NAME" "daily/$NAME"
log "uploaded daily/$NAME"

MONTHLY="monthly/artha-${MONTH}.tar.age"
monthly_listing="$(az_list "monthly/")"
if ! grep -qxF "$MONTHLY" <<<"$monthly_listing"; then
  az_put "$LOCAL_DIR/$NAME" "$MONTHLY"
  log "uploaded $MONTHLY"
fi

prune_remote "daily/" "$KEEP_DAILY"
prune_remote "monthly/" "$KEEP_MONTHLY"

# ── Local retention ───────────────────────────────────────────────────────────
mapfile -t locals < <(find "$LOCAL_DIR" -maxdepth 1 -type f -name 'artha-*.tar.age' -printf '%f\n' | LC_ALL=C sort)
if (( ${#locals[@]} > KEEP_LOCAL )); then
  for f in "${locals[@]:0:${#locals[@]}-KEEP_LOCAL}"; do
    rm -f -- "${LOCAL_DIR:?}/$f"
  done
fi

log "OK $NAME in ${SECONDS}s"
