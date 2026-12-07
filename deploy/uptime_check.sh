#!/usr/bin/env bash
# Health check for the live site, run every 15 minutes by
# .github/workflows/uptime.yml. One GitHub issue per incident:
#
#   unhealthy, no open incident  -> open an issue labelled "uptime" and fail the
#                                   run (GitHub emails you about both)
#   unhealthy, incident open     -> comment at most every 6 hours, run passes
#   healthy,   incident open     -> comment "recovered" and close the issue
#   healthy,   no incident       -> nothing
#
# "Unhealthy" = /api/health/ready is not HTTP 200 with "ready": true on three
# tries 40 s apart (a deploy's restart stays under that), or the TLS
# certificate expires within 14 days.
#
#   DOMAIN=example.com bash deploy/uptime_check.sh          # needs gh + GH_TOKEN
#   DRY_RUN=1 DOMAIN=example.com bash deploy/uptime_check.sh  # check only, no issues
set -euo pipefail

DOMAIN="${DOMAIN:?set DOMAIN}"
URL="https://$DOMAIN/api/health/ready"
TRIES="${TRIES:-3}"
WAIT="${WAIT:-40}"
CERT_MIN_DAYS="${CERT_MIN_DAYS:-14}"
REMIND_HOURS="${REMIND_HOURS:-6}"
LABEL=uptime
now_utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }

# ── 1. Readiness ─────────────────────────────────────────────────────────────
problem=""
body=""
for i in $(seq 1 "$TRIES"); do
  code="$(curl -sS -o /tmp/ready.json -w '%{http_code}' --max-time 20 "$URL" 2>/tmp/curl.err || true)"
  body="$(head -c 3000 /tmp/ready.json 2>/dev/null || true)"
  ready="$(python3 -c 'import json,sys; print(bool(json.load(open("/tmp/ready.json")).get("ready")))' 2>/dev/null || echo False)"
  if [[ "$code" == 200 && "$ready" == True ]]; then problem=""; break; fi
  if [[ "$code" == 000 ]]; then
    problem="site unreachable: $(tr -d '\n' </tmp/curl.err | head -c 200)"
  else
    failing="$(python3 - <<'PY' 2>/dev/null || echo "unparseable response"
import json
checks = json.load(open("/tmp/ready.json")).get("checks", {})
out = []
for name, c in checks.items():
    if isinstance(c, dict) and c.get("ok") is False:
        err = c.get("error") or checks.get(f"{name}_error")
        out.append(f"{name} ({err})" if err else name)
print(", ".join(out) or "none listed")
PY
)"
    problem="readiness HTTP $code, ready=$ready; failing checks: $failing"
  fi
  echo "try $i/$TRIES: $problem"
  (( i < TRIES )) && sleep "$WAIT"
done

# ── 2. TLS certificate ───────────────────────────────────────────────────────
if [[ -z "$problem" ]]; then
  end="$(echo | openssl s_client -connect "$DOMAIN:443" -servername "$DOMAIN" 2>/dev/null \
         | openssl x509 -noout -enddate 2>/dev/null | cut -d= -f2 || true)"
  if [[ -n "$end" ]]; then
    days="$(python3 -c '
import sys, datetime as d
end = d.datetime.strptime(sys.argv[1], "%b %d %H:%M:%S %Y %Z").replace(tzinfo=d.timezone.utc)
print((end - d.datetime.now(d.timezone.utc)).days)' "$end")"
    echo "certificate expires $end ($days days)"
    (( days < CERT_MIN_DAYS )) && problem="TLS certificate expires in $days days ($end); Caddy should have renewed it"
  else
    problem="could not read the TLS certificate"
  fi
fi

if [[ -z "$problem" ]]; then echo "healthy: $URL"; else echo "UNHEALTHY: $problem"; fi
if [[ "${DRY_RUN:-}" == 1 ]]; then [[ -z "$problem" ]]; exit; fi

# ── 3. Incident issue ────────────────────────────────────────────────────────
gh label create "$LABEL" --color B60205 --description "Live site health incidents" --force >/dev/null
issue="$(gh issue list --label "$LABEL" --state open --limit 1 --json number -q '.[0].number // empty')"
run_url="${GITHUB_SERVER_URL:-https://github.com}/${GITHUB_REPOSITORY:-}/actions/runs/${GITHUB_RUN_ID:-}"

if [[ -n "$problem" ]]; then
  details=$'```json\n'"$body"$'\n```'
  if [[ -z "$issue" ]]; then
    gh issue create --label "$LABEL" --title "Live site unhealthy: ${problem:0:80}" --body \
"**$(now_utc)**: $problem

Checked: $URL ($TRIES tries, ${WAIT}s apart). Run: $run_url

Last readiness response:
$details

This issue closes itself when the site is healthy again. Server logs: \`ssh artha@<vm> artha logs --since 1h app\`." >/dev/null
    echo "opened an incident issue"
    exit 1
  fi
  last="$(gh issue view "$issue" --json comments,createdAt \
          -q '([.createdAt] + [.comments[].createdAt]) | max')"
  age_h="$(python3 -c '
import sys, datetime as d
t = d.datetime.fromisoformat(sys.argv[1].replace("Z", "+00:00"))
print(int((d.datetime.now(d.timezone.utc) - t).total_seconds() // 3600))' "$last")"
  if (( age_h >= REMIND_HOURS )); then
    gh issue comment "$issue" --body "**$(now_utc)**: still unhealthy: $problem
Run: $run_url
$details" >/dev/null
    echo "still unhealthy; reminded on #$issue"
  else
    echo "still unhealthy; #$issue already open"
  fi
  exit 0
fi

if [[ -n "$issue" ]]; then
  gh issue comment "$issue" --body "**$(now_utc)**: recovered. $URL reports ready. Run: $run_url" >/dev/null
  gh issue close "$issue" >/dev/null
  echo "recovered; closed #$issue"
fi
