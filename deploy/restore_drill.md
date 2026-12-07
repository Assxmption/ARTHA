# Monthly restore drill

A backup that has never been restored is a hope, not a backup. Once a month
(first weekend is a good habit), restore last night's **off-site** copy into a
throwaway local Postgres and check the row counts. About 10 minutes.

You need: Docker, `age`, the Azure CLI (`az login`, with the *Storage Blob Data
Reader* role on the storage account), and the age **identity**
(private key) matching the public key in `/etc/artha/backup-recipients.txt` on
the VM. The identity must never live on the VM; keep it in your password manager
and on your laptop at `~/.config/artha/backup-age-key.txt` (mode 0600).
Without the Blob Data Reader role, download with the account key instead:
`export AZURE_STORAGE_KEY="$(az storage account keys list -g artha-rg -n "$ACCT" --query '[0].value' -o tsv)"`
and drop `--auth-mode login` from step 1.

## What a backup contains

`artha-YYYY-MM-DD.tar.age` (dates in IST) is an age-encrypted tar of:

| File | Contents |
|---|---|
| `artha.dump` | `pg_dump --format=custom --schema=artha` (Fact Store, paper ledger, archives, Kite state, demo quota, migrations table) |
| `watchlists.dump` | `pg_dump --format=custom --table=public.watchlists` |
| `counts.tsv` | `table  rows_before_dump  rows_after_dump` for every dumped table |
| `meta.txt` | timestamp, server version, pg_dump version |

The two dumps are separate because `pg_dump -n artha -t public.watchlists`
dumps only the `-t` table and silently skips the schema.

Blob layout in container `artha-backups` (storage account in **indiasouthcentral**):
`daily/` keeps 30, `monthly/` keeps 12 (first good backup of each month). The VM
keeps the last 7 in `/var/backups/artha`.

## Drill

```bash
set -euo pipefail
ACCT=<storage-account>                 # from /etc/artha/backup.env on the VM
DAY=$(TZ=Asia/Kolkata date -v-1d +%F 2>/dev/null || TZ=Asia/Kolkata date -d yesterday +%F)
F=artha-$DAY.tar.age
DRILL=$(mktemp -d)                     # holds DECRYPTED data: deleted at the end

# 1. Fetch the off-site copy (proves the upload, not just the local file).
az storage blob download --auth-mode login --account-name "$ACCT" \
  --container-name artha-backups --name "daily/$F" --file "$DRILL/$F" -o none

# 2. Decrypt and unpack.
age --decrypt -i ~/.config/artha/backup-age-key.txt "$DRILL/$F" | tar -x -C "$DRILL"
cat "$DRILL/meta.txt"

# 3. Throwaway Postgres. The VM's pg_dump is 17, and pg_restore must be at
#    least as new as the pg_dump that wrote the archive: use postgres:17
#    (postgres:16 cannot read these archives).
docker run -d --rm --name artha-drill -e POSTGRES_PASSWORD=drill postgres:17
until docker exec artha-drill pg_isready -U postgres -q; do sleep 1; done
docker cp "$DRILL/artha.dump" artha-drill:/tmp/artha.dump
docker cp "$DRILL/watchlists.dump" artha-drill:/tmp/watchlists.dump

# 4. Restore. watchlists: tables + data only; its foreign key to auth.users and
#    its RLS policies need Supabase's auth schema, which a plain Postgres lacks.
time docker exec artha-drill pg_restore -U postgres -d postgres \
  --no-owner --no-privileges --exit-on-error /tmp/artha.dump
docker exec artha-drill pg_restore -U postgres -d postgres \
  --no-owner --no-privileges --exit-on-error \
  --section=pre-data --section=data /tmp/watchlists.dump

# 5. Row counts: every table must satisfy rows_before <= restored <= rows_after.
docker exec -i artha-drill psql -U postgres -XAtq -v ON_ERROR_STOP=1 -F $'\t' <<'SQL' \
  | LC_ALL=C sort > "$DRILL/restored.tsv"
SELECT format('SELECT %L, count(*) FROM %I.%I',
              schemaname || '.' || tablename, schemaname, tablename)
FROM pg_tables
WHERE schemaname = 'artha' OR (schemaname = 'public' AND tablename = 'watchlists')
ORDER BY 1
\gexec
SQL
LC_ALL=C join -t $'\t' -a 1 -e MISSING -o 0,1.2,1.3,2.2 \
  "$DRILL/counts.tsv" "$DRILL/restored.tsv" \
| awk -F'\t' '
    BEGIN { printf "%-40s %10s %10s %10s  %s\n", "table", "before", "after", "restored", "status"; bad = 0 }
    {
      ok = ($4 != "MISSING" && $4 + 0 >= $2 + 0 && $4 + 0 <= $3 + 0)
      if (!ok) bad++
      printf "%-40s %10s %10s %10s  %s\n", $1, $2, $3, $4, ok ? "ok" : "FAIL"
    }
    END { print (bad ? bad " table(s) FAILED" : "all tables ok"); exit bad > 0 }'

# 6. Clean up decrypted data.
docker rm -f artha-drill >/dev/null
rm -rf "$DRILL"
```

## Reading the result

- `all tables ok`: the drill passed. Note the date, the file and the restore
  time somewhere you keep ops notes.
- `restored < before` on a table: rows were deleted between the two counts
  (retention jobs do this) or the dump is incomplete. Re-run against the next
  night's backup; if it repeats on a table nothing deletes from, treat the
  backups as broken.
- `MISSING`: the table was in the live database but not in the restore. The
  backup is broken. Fix it before anything else.
- `pg_restore` errors: read the first one. An unknown extension or role means
  the schema started depending on something outside `artha`; add it to the
  drill (and, if needed, to `backup.sh`).

Also check, monthly: `journalctl -u artha-backup --since -32d | grep -c OK`
is about 30, and the `monthly/` prefix has this month's file.

## Restoring production (the real thing)

Same steps 1–2, then restore into Supabase over the **Session pooler**
connection (`DATABASE_URL`), with the app stopped so nothing writes meanwhile:

```bash
ssh <vm> artha stop app
pg_restore --dbname "$DATABASE_URL" --no-owner --no-privileges \
  --clean --if-exists --exit-on-error "$DRILL/artha.dump"
# Only if watchlists rows were lost (data only; the table and its RLS stay):
pg_restore --dbname "$DATABASE_URL" --data-only --table=watchlists "$DRILL/watchlists.dump"
ssh <vm> artha start app
```

`--clean` drops and recreates every object in the `artha` schema: be sure the
backup is the one you want. Use a pg_restore of version 17 or newer.

## Drill log

| Date | File | Restore | Result |
|---|---|---|---|
| 2026-12-06 | `daily/artha-2026-12-06.tar.age` (544,507 bytes, 25 tables) | < 1 s | all tables ok (facts 7,431; archive_orders 231) |
