# Deploying ARTHA

ARTHA ships as one Docker image: the FastAPI backend serves the built React app
from the same origin, so there is no separate frontend host, no CORS between
them, and one set of security headers.

## Who pays for AI (your keys vs. visitors' keys)

AI-written reports and fundamentals narratives call Groq/Gemini. Two mechanisms
work together (app/llm/keys.py):

| `LLM_OWNER_KEYS` | Effect | Use it for |
|---|---|---|
| `demo` (production default) | Your keys, capped per visitor (`DEMO_JOBS_PER_VISITOR`) and per day (`DEMO_JOBS_PER_DAY`) | The showcase |
| `off` | Your keys are never used for visitors | Going fully public |
| `unlimited` | Your keys for everyone | Local development only |

Visitors can always add **their own** free Groq or Gemini key in
*Settings → AI model keys*. It stays in their browser (session-only unless they
tick "remember"), is sent only with requests that run a model, is never stored
or logged by the server, and never falls back to your quota.

Fundamentals narratives are cached per symbol per day and shared by all
visitors, so page views don't re-spend quota.

**Showcase → public:** set `LLM_OWNER_KEYS=off`, or delete `GROQ_API_KEY` /
`GEMINI_API_KEY` from the host. No code change or redeploy of code needed.

## Required settings

| Variable | Value |
|---|---|
| `APP_ENV` | `production` (the image sets it) |
| `AUTH_REQUIRED` | `true` (the image sets it; production refuses to start otherwise) |
| `SUPABASE_JWT_SECRET` | Supabase → Project settings → API → JWT secret (legacy HS256) |
| `SUPABASE_URL`, `VITE_SUPABASE_URL`, `VITE_SUPABASE_ANON_KEY` | Your Supabase project (the `VITE_*` two are public and must be available at **build** time) |
| `ADMIN_EMAILS` | Your sign-in email. Only admins can connect/disconnect Kite, run the paper engine, or rebuild caches |
| `ALLOWED_ORIGINS` | Your public URL, e.g. `https://artha.onrender.com` |
| `TRUSTED_PROXY_HOPS` | `1` on Render / Hugging Face / Railway; `2` with Cloudflare in front |
| `KITE_REDIRECT_URL` | `https://<your-host>/api/kite/callback` (and the same URL in the Kite developer console) |

## Before going live: checklist

1. **Rotate every key that was ever on a machine running an older build.**
   Builds before 2026-11-25 had a path-traversal bug that served any file
   (including `.env` and the Kite token) to anyone who could reach the server.
   The local dev server listened on 127.0.0.1 only, so exposure needed local
   access — but if any older build was ever reachable from a network, treat
   Groq, Gemini, OpenAI/Serper, the Kite API secret, and the Supabase JWT secret
   as compromised and rotate them.
2. Row-level security on `watchlists` (users see only their own lists) was
   verified on the live project on 2026-11-25. `supabase/rls_watchlists.sql`
   records the policies; run it only for a new Supabase project.
3. In Supabase → Authentication: require email confirmation; set the minimum
   password length to 12; enable "Secure password change". If this is a
   personal showcase, consider disabling public sign-ups.
4. Set the variables above. Keep secrets in the host's secret store, never in git.
5. After deploy, check: `/api/health` is 200, `/docs` and `/openapi.json` are 404,
   and *Settings → Data & system status* shows "API auth enforced".

## Email & one-time codes (Supabase Auth)

The sign-in page supports password sign-in, **email-code sign-in**, sign-up
verification by code, and **password reset by code**. Settings → Account changes
the password, confirming with an emailed code when Supabase asks for it.

Supabase's built-in mailer sends only ~2 emails per hour per project, so
verification and reset emails get dropped. Use custom SMTP:

1. **Pick an SMTP provider.** For a small user base without your own domain,
   [Brevo](https://developers.brevo.com/docs/supabase-smtp-integration) works
   well: free SMTP, ~300 emails/day, and you can send from a verified personal
   address. ([Resend](https://resend.com) is also easy but needs your own domain
   to email other people.) Verify current free limits on the provider's site.
2. **Supabase → Authentication → Emails → SMTP Settings → Enable custom SMTP.**
   Enter the provider's host, port (587), username and SMTP key, plus a sender
   name ("ARTHA") and the verified sender address. Enter these yourself in the
   dashboard; they are never stored in this repo.
3. **Authentication → Rate limits:** raise "emails per hour" to suit (custom SMTP
   starts at 30/hour).
4. **Authentication → Emails → Templates:** make each template include the code
   `{{ .Token }}` (the link alone does not let users type a code):

   | Template | Suggested body line |
   |---|---|
   | Confirm sign up | `Your ARTHA verification code is <b>{{ .Token }}</b>. Or <a href="{{ .ConfirmationURL }}">confirm here</a>.` |
   | Magic link or OTP | `Your ARTHA sign-in code is <b>{{ .Token }}</b>. It expires soon; never share it.` |
   | Reset password | `Your ARTHA password reset code is <b>{{ .Token }}</b>. Or <a href="{{ .ConfirmationURL }}">reset here</a>.` |
   | Reauthentication | `Your ARTHA confirmation code is <b>{{ .Token }}</b>.` |

5. **Authentication → Sign In / Providers → Email:**
   - Minimum password length **12** (the app already requires 12 + letters, numbers, a symbol).
   - **Secure password change: on** (password changes on older sessions need an emailed code).
   - Email OTP expiration: 600–900 seconds is plenty (default 3600).
   - Email OTP length: the app assumes **8** (this project's setting). If you change it, set
     `VITE_AUTH_OTP_LENGTH` in `frontend/.env` / the build args to match.
6. **"No account with this email" messages:** run `supabase/auth_email_check.sql`
   (already applied on the live project, 2026-11-25). It adds a rate-limited
   check (10/hour per visitor, 300/hour total) so Forgot password and email-code
   sign-in can say when no account uses an address; without it the app falls back
   to neutral wording.
7. **URL Configuration:** set Site URL to your deployed URL and add
   `https://<your-host>/reset-password` to the redirect allow-list, so emailed
   links work too.

## Production: Azure VM + Supabase Postgres

```
browser ──HTTPS──▶ Caddy (TLS, :443) ──▶ app container (uvicorn, 1 worker,
                                          paper + signal schedulers in-process)
                                              │
                                              ▼  Session pooler :5432, TLS
                                         Supabase Postgres, schema `artha`
VM: artha-backup.timer, 03:00 IST ──pg_dump | age──▶ Azure Blob `artha-backups`
GitHub: push to main ──▶ CI ──▶ image on GHCR ──SSH──▶ VM pull + up ──▶ readiness gate / rollback
```

Files: `deploy/` (compose file, Caddyfile, provisioning, backups, restore
drill), `.github/workflows/ci.yml` and `deploy.yml`.

### 1. Azure resources

`deploy/azure_create.sh` creates them (not in this branch). It makes a
**B1s** VM (1 GB RAM, Ubuntu 24.04) with a static public IP, an NSG allowing 22
(your IP only), 80 and 443, and a storage account with a private container
`artha-backups`. The region is **`indiasouthcentral`**: this subscription's
policy forbids `centralindia`. Keep the storage account in the same region.

### 2. Provision the VM

```bash
scp -r deploy/ azureuser@<vm-ip>:~/artha-deploy
ssh azureuser@<vm-ip> 'sudo SSH_ALLOW_CIDR=<your-ip>/32 bash ~/artha-deploy/provision_vm.sh'
```

`provision_vm.sh` is idempotent: re-run it after changing anything in `deploy/`.
It sets up a 2 GB swapfile (`vm.swappiness=10`), Docker Engine and the compose
plugin from Docker's apt repo, `postgresql-client-17` (for backups), ufw, fail2ban
and unattended security upgrades (no automatic reboots). It installs
`/opt/artha/{docker-compose.prod.yml,Caddyfile,tag.env}`, a `.env` template
(mode 0600) and the `artha` wrapper (`artha ps`, `artha logs -f app`,
`artha up -d`). It also installs the backup timer. Log out and back in once so
the docker group applies.

Memory budget on 1 GB: the app is capped at 720 MB of RAM (1.6 GB including
swap) and Caddy at 128 MB. FinBERT does not fit. Heavy backtests spill into
swap rather than being OOM-killed.

### 3. DNS at Namecheap

Domain List → *Manage* → **Advanced DNS**:

1. Delete the parking records (the default `CNAME www → parkingpage…` and the
   URL Redirect record).
2. Add an **A Record**: Host `@` (or a subdomain such as `artha`), Value
   `<vm-ip>`, TTL Automatic.
3. Wait for `dig +short <domain>` to return the VM's IP.

`.dev` is on the browsers' HSTS preload list: browsers only ever use HTTPS, so
the site is unreachable until Caddy has its certificate. Caddy gets it
automatically from Let's Encrypt, which needs ports 80 and 443 open and the A
record already pointing at the VM. Watch it with `artha logs -f caddy`.

### 4. Database connection string (Supabase Session pooler)

Supabase dashboard → **Connect** → **Session pooler**:

```
postgresql://postgres.<project-ref>:<db-password>@aws-0-<region>.pooler.supabase.com:5432/postgres?sslmode=require
```

- **Port 5432 (session mode), never 6543.** The transaction pooler hands each
  statement to a different server connection. That breaks the session advisory
  locks that elect the single owner of the paper and signal schedulers
  (`app/quant/leader.py`).
- Not the direct `db.<ref>.supabase.co` host: on the free plan it is IPv6-only,
  and the VM has IPv4 only.
- The app keeps its tables in schema `artha` (`ARTHA_DB_SCHEMA=artha`), next to
  Supabase's own `public.watchlists` and `auth` tables.

### 5. Fill in `/opt/artha/.env`

The template lists every variable; leave none of the required ones empty.

| Variable | Value |
|---|---|
| `APP_ENV`, `AUTH_REQUIRED`, `ARTHA_DB_SCHEMA`, `TRUSTED_PROXY_HOPS` | Pre-filled: `production`, `true`, `artha`, `1` (Caddy is the one proxy) |
| `ARTHA_DOMAIN` | Bare domain, e.g. `artha.example.dev` (Caddy's site address) |
| `ALLOWED_ORIGINS` | `https://<domain>`. Keep it **first** if you list several: visitors' Kite callback URL is built from the first entry |
| `ADMIN_EMAILS` | Your sign-in email |
| `DATABASE_URL` | The session-pooler string from step 4 |
| `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_JWT_SECRET` | Supabase → Project settings → API |
| `KITE_API_KEY`, `KITE_API_SECRET` | Your Kite Connect app (leave `KITE_API_KEY` empty to run without Kite) |
| `KITE_REDIRECT_URL` | `https://<domain>/api/kite/callback` |
| `KITE_SESSION_KEY` | Fernet key: `python3 -c "import base64,os;print(base64.urlsafe_b64encode(os.urandom(32)).decode())"`. Required when Kite is configured. Losing it only means logging in to Kite again |
| `GEMINI_API_KEY`, `GROQ_API_KEY` | LLM keys (see *Who pays for AI* above) |

The production start-up guard refuses to start if any required value is
missing; `artha logs app` says which one.

### 6. Kite developer console redirect URLs

- **Your (operator) app:** set the redirect URL to
  `https://<domain>/api/kite/callback`, matching `KITE_REDIRECT_URL` exactly.
- **Visitors' own Kite apps:** a visitor who connects their own Kite Connect app
  (Settings → *Your own Kite*) must set the redirect URL in **their** console to
  `https://<domain>/api/kite/user/callback`. The Settings page shows them this URL.

### 7. GitHub settings

| Kind | Name | Value |
|---|---|---|
| Secret | `DEPLOY_HOST` | VM public IP |
| Secret | `DEPLOY_USER` | `azureuser` (the user `provision_vm.sh` added to the docker group) |
| Secret | `DEPLOY_SSH_KEY` | Private key of a deploy-only key pair; add its public half to `~/.ssh/authorized_keys` on the VM |
| Secret | `DEPLOY_KNOWN_HOSTS` | Recommended: output of `ssh-keyscan <vm-ip>`, checked against the VM's fingerprint. Without it each run trusts the key it sees |
| Variable | `ARTHA_DOMAIN` | The domain |
| Variable | `VITE_SUPABASE_URL`, `VITE_SUPABASE_ANON_KEY` | Public values the frontend build inlines; without them sign-in does not work |

If you lock SSH to your IP (`SSH_ALLOW_CIDR`, NSG), GitHub's runners cannot reach
port 22. Then either allow SSH from anywhere, with key-only auth and fail2ban, or
deploy by hand (below). Consider making branch protection on `main` require the
CI checks.

### 8. Deploy

`deploy.yml` runs on every push to `main`, and from *Actions → Deploy → Run
workflow* for any branch, tag or SHA (the way to roll back by hand). It:

1. runs the full CI (`ci.yml`: SQLite tests, Postgres 16 tests, frontend build);
2. builds `linux/amd64` with `GIT_COMMIT=<sha>` and pushes
   `ghcr.io/assxmption/artha:<sha>` and `:latest`;
3. over SSH, logs the VM in to GHCR with the job's short-lived token, tags the
   running image locally as `:previous`, pulls the new tag, writes it to
   `/opt/artha/tag.env` and recreates the stack;
4. polls `https://<domain>/api/health/ready` every 10 s for up to 3 minutes. If
   the domain does not resolve to the VM yet, it asks the app from inside the
   VM instead (plain `http://<ip>` would only get Caddy's redirect to HTTPS);
5. if the app never returns 200, prints the app's last log lines, recreates the
   stack on `:previous` and fails the run. A first deploy has nothing to roll
   back to: it just fails.

Every deploy and rollback is appended to `/opt/artha/deploy.log`.

**First deploy.** Push to `main` or run the workflow manually. Readiness needs
a reachable database, a paper-engine cycle and a signal-engine result, so the
first start can take a couple of minutes. To deploy without GitHub, run this on
the VM:

```bash
echo ARTHA_TAG=<sha-or-latest> > /opt/artha/tag.env
artha pull && artha up -d && artha ps
```

The GHCR package is private by default, so a manual pull needs `docker login
ghcr.io` with a PAT that has `read:packages`. Alternatively, make the package
public under *Package settings*.

**Known issue:** `/api/health/ready` fails the signal engine when its result
is older than 36 h. Over a weekend or a market holiday the last result dates
from the previous session's close, so readiness reports 503 even though
nothing is wrong. Until that check follows the NSE calendar, a weekend deploy
can be rolled back for this reason alone. Deploy on a trading day, or run the
workflow manually with `health_path` set to `/api/health`.

### 9. Uptime monitoring

Built in: `.github/workflows/uptime.yml` runs `deploy/uptime_check.sh` every 15
minutes against `https://$ARTHA_DOMAIN/api/health/ready` (repository variable).
Three failed tries 40 s apart, or a TLS certificate within 14 days of expiry,
open one GitHub issue labelled `uptime` and fail that run, so GitHub emails you
(keep *Settings → Notifications → Actions* and *Watching* on for this repo).
While the incident lasts it comments at most every 6 hours; it comments and
closes the issue on recovery. Try it by hand: Actions → uptime → *Run workflow*,
or `DRY_RUN=1 DOMAIN=<domain> bash deploy/uptime_check.sh`.

Limits: GitHub runs scheduled workflows only from the default branch, sometimes
several minutes late, and pauses them after 60 days without repository
activity. For tighter alerting (every 1 to 5 minutes, SMS or push), add an
external monitor as well:

Create a free HTTP(S) monitor on [UptimeRobot](https://uptimerobot.com) or
[Better Stack](https://betterstack.com/uptime) for
`https://<domain>/api/health/ready`, every 5 minutes, alerting on any non-200
by email or push. The endpoint is exempt from rate limiting and returns
`{"ready": false, "checks": {...}}` with 503 when the database is unreachable
or an engine has stalled; the `checks` object says which. (See the known issue
above about weekends.)

### 10. Backups and the restore drill

Supabase's free plan has no backups, so the VM makes its own:
`artha-backup.timer` runs `/usr/local/sbin/artha-backup` at 03:00 IST. It dumps
schema `artha` and `public.watchlists` (two custom-format dumps), encrypts them
with [age](https://age-encryption.org) and uploads to Blob container
`artha-backups`. Retention: 30 daily and 12 monthly copies remotely, 7 locally
in `/var/backups/artha`. A failure exits non-zero and shows in
`systemctl status artha-backup` and `journalctl -u artha-backup`.

One-time setup:

```bash
# On your laptop: the identity (private key) never goes on the VM.
age-keygen -o ~/.config/artha/backup-age-key.txt   # prints the public key (age1...)
# Store a copy of the identity in your password manager.
# age >= 1.4 makes a post-quantum key (age1pq1..., ~2 KB) by default; the VM runs
# the pinned age 1.4.0 from provision_vm.sh because Ubuntu's 1.1.1 can't use it.

# A container SAS for the VM (read/add/create/write/delete/list):
az storage container generate-sas --account-name <acct> --name artha-backups \
  --permissions racwdl --expiry <date-within-a-year> --https-only --auth-mode key -o tsv
```

On the VM, as root: put the `age1...` public key in
`/etc/artha/backup-recipients.txt`, and the storage account name and SAS in
`/etc/artha/backup.env`. Then test:

```bash
sudo systemctl start artha-backup && journalctl -u artha-backup -n 30 --no-pager
```

Set a reminder to renew the SAS before it expires. The backup fails loudly once
it does.

Once a month, restore the latest off-site copy into a throwaway local
`postgres:17` and compare row counts: [`deploy/restore_drill.md`](../deploy/restore_drill.md).
It also covers restoring production.

## Choosing a free host (checked 2026-11-25 — verify current terms)

| Host | Free resources | Fit for ARTHA |
|---|---|---|
| [Render](https://render.com/docs/free) | 512 MB RAM, 0.1 CPU; sleeps after 15 min idle (≈1 min cold start); ephemeral disk | Works for a demo (`render.yaml` included). The paper engine stops while asleep and its ledger resets on restart. AI reports load crewai and may hit 512 MB. |
| [Hugging Face Spaces](https://huggingface.co/docs/hub/en/spaces-overview) (Docker) | Docs: 2 vCPU, 16 GB RAM, 50 GB non-persistent disk; sleeps after 48 h idle | Best resources if your account still gets free CPU Basic — community reports from mid-2026 say free access was restricted. Set `app_port: 8000` in the Space README. |
| Oracle Cloud Always Free (VM) | Small always-on VM | The only $0 option where the paper engine runs 24/7; more setup (`docker compose up -d` behind Caddy/nginx for HTTPS). |

**State on free hosts:** the paper-trading ledger (`data_cache/paper/ledger.db`)
and the Kite session live on local disk. On hosts with ephemeral disks they are
lost on every restart or sleep. Use a persistent volume, or move the ledger to
Postgres (not yet supported) before relying on long-running paper results. The
fact store already supports Postgres via `DATABASE_URL`.

## Dependencies

`requirements.lock` is hash-pinned and the image installs it with
`--require-hashes`. After changing `requirements.txt`:

```bash
uv pip compile requirements.txt --universal --python-version 3.12 --generate-hashes -o requirements.lock
uvx pip-audit -r requirements.lock --no-deps --disable-pip
```

### SSH exposure and the deploy key

Port 22 is open to the internet (GitHub-hosted runners deploy over SSH), with:
- **keys only**: `/etc/ssh/sshd_config.d/10-artha.conf` turns off passwords and root login and allows 3 attempts per connection;
- **fail2ban and automatic security updates**;
- **a locked deploy key**: the GitHub key's `authorized_keys` line is
  `command="/opt/artha/bin/ssh-gate",restrict …`, so it can only run `ping`, `login`, `logout`, `logs`, `snapshot`, `up TAG`, `rollback`, `check PATH` and `prune`. It gets no shell, no PTY and no port forwarding. Every use is logged (`journalctl -t artha-ssh-gate`).

Install or rotate the deploy key with:

```bash
sudo DEPLOY_PUBKEY="$(cat artha_deploy.pub)" bash ~/artha-deploy/provision_vm.sh
```

To lock SSH back to one IP, set `SSH_SOURCE=<ip>/32` for `deploy/azure_create.sh` and `SSH_ALLOW_CIDR` for `provision_vm.sh`. GitHub-hosted deploys then stop working.

### Without a registered domain

`<ip-with-dashes>.sslip.io` (e.g. `172-128-33-241.sslip.io`) resolves to the VM's IP with no sign-up, and Caddy gets a Let's Encrypt certificate for it. Use it as `ARTHA_DOMAIN`, in the Kite redirect URLs and in Supabase's allowed redirect URLs until you have a real domain. Switching later means re-running `deploy/push_env.sh` and updating those redirect URLs.
